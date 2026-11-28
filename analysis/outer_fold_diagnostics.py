"""Calculate diagnostics and conditional intervals for the expanded-grid outer folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, matthews_corrcoef, precision_recall_curve

from expanded_feature_selection import METHODS, PLAN, file_sha256, load_json, load_reference, protocol, verified_reference
from expanded_feature_selection import OUTPUT as EXPANDED
from household_bootstrap import N_BOOTSTRAPS, SEED, WeightedMeasures, intervals, load_probability_file
from proxy_sensitivity import PRIVATE, WORK, write_json


OUTPUT = WORK / "outer_fold_diagnostics"
SELECTED = "Nested_selection"
METRICS = (
    "f1", "roc_auc", "precision", "recall", "balanced_accuracy", "mcc",
    "average_precision", "pr_auc", "brier",
)


def scores_at_threshold(y, probabilities, threshold):
    positive = probabilities >= threshold
    tp = np.count_nonzero(positive & (y == 1))
    predicted_positive = np.count_nonzero(positive)
    actual_positive = np.count_nonzero(y)
    return {
        "f1": 2 * tp / (predicted_positive + actual_positive),
        "precision": tp / predicted_positive if predicted_positive else 0.0,
        "recall": tp / actual_positive,
        "false_positive": int(predicted_positive - tp),
        "false_negative": int(actual_positive - tp),
    }


def restore_fold(core, x, y, train, val, fold, features):
    reference = verified_reference(core, fold, y, val, features)
    stored = EXPANDED / f"fold_{fold}.json"
    record = load_json(stored)
    if record["protocol_sha256"] != file_sha256(PLAN):
        raise ValueError(f"Invalid expanded-grid checkpoint for fold {fold}.")
    saved = load_probability_file(PRIVATE / "all" / f"fold_{fold}.npz", val, y[val])
    data = {name: (row, saved[name]) for name, row in reference.items() if not row["method"]}
    for row in record["finalists"]:
        method = row["method_label"]
        if method not in METHODS:
            continue
        pipeline = f"CatBoost_{method}"
        seed = core.SEED + 1000 * fold + 950
        chosen = row["features"]
        model = core.fitted_model(pipeline, row["params"], chosen, x.iloc[train].reset_index(drop=True), y[train], seed)
        prediction = core.predict(model, pipeline, chosen, x.iloc[val])
        data[pipeline] = row, prediction

    for pipeline, (row, probability) in data.items():
        if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError(f"Invalid probabilities for fold {fold}, {pipeline}.")
        check = core.outer_metrics(y[val], probability, row["threshold"])
        np.testing.assert_allclose(list(check.values()), [row[key] for key in check], rtol=0, atol=1e-12)
    winner = min(data, key=lambda p: (-data[p][0]["inner_f1"], data[p][0]["size"], p, data[p][0]["candidate_index"]))
    previous_winner = next(key for key, row in reference.items() if row["selected_by_inner_cv"])
    if winner != previous_winner:
        raise ValueError(f"Updated selection differs from the reference in fold {fold}.")
    data[SELECTED] = data[winner]
    return data, winner


def evaluate():
    core = load_reference()
    if load_json(PLAN) != protocol(core):
        raise ValueError("The verified expanded-grid protocol or inputs have changed.")
    x, y, groups, features = core.load_data()
    folds = core.grouped_splits(x, y, groups, core.OUTER_FOLDS, core.SEED)
    all_metrics, calibration, thresholds, decisions = [], [], [], []
    bootstrap = {}
    rng = np.random.default_rng(SEED)
    for fold, (train, val) in enumerate(folds, 1):
        data, winner = restore_fold(core, x, y, train, val, fold, features)
        target = y[val]
        household = np.unique(groups[val], return_inverse=True)[1]
        n_households = int(household.max()) + 1
        weights = np.array([
            np.bincount(rng.integers(n_households, size=n_households), minlength=n_households)[household]
            for _ in range(N_BOOTSTRAPS)
        ], dtype=np.int16)
        for pipeline, (row, probability) in data.items():
            threshold = row["threshold"]
            metrics = core.outer_metrics(target, probability, threshold)
            metrics["average_precision"] = metrics.pop("pr_auc")
            precision, recall, _ = precision_recall_curve(target, probability)
            metrics["pr_auc"] = float(auc(recall, precision))
            metrics["mcc"] = float(matthews_corrcoef(target, probability >= threshold))
            all_metrics.append({"pipeline": pipeline, "fold": fold, "threshold": threshold, **metrics})
            measures = WeightedMeasures(target, probability, threshold)
            measures.verify(weights[0])
            samples = np.array([measures.calculate(w) for w in weights])
            total = bootstrap.setdefault(pipeline, np.zeros_like(samples))
            total += samples / len(folds)

        row, probability = data[SELECTED]
        calibration.extend(core.calibration_bins(target, probability, fold))
        for value in core.THRESHOLDS:
            thresholds.append({"fold": fold, "threshold": float(value),
                               **scores_at_threshold(target, probability, value)})
        for label, value in (("inner_selected", row["threshold"]), ("fixed_050", .50)):
            decisions.append({"fold": fold, "selected_pipeline": winner, "rule": label, "threshold": value,
                              **scores_at_threshold(target, probability, value)})
        print(f"Fold {fold}: predictions verified and diagnostics calculated", flush=True)

    data = pd.DataFrame(all_metrics)
    summary = data.groupby("pipeline")[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    conditional = []
    for pipeline, samples in bootstrap.items():
        point = [summary.loc[pipeline, f"{key}_mean"] for key in ("f1", "roc_auc")]
        conditional.append(intervals(samples, point, pipeline))
    probability_bins = pd.DataFrame(calibration)
    pooled = probability_bins.groupby("bin", as_index=False).agg(
        n=("count", "sum"), probability_sum=("probability_sum", "sum"), observed_positive=("observed_positive", "sum")
    )
    pooled["mean_probability"] = pooled["probability_sum"] / pooled["n"]
    pooled["observed_rate"] = pooled["observed_positive"] / pooled["n"]
    OUTPUT.mkdir(exist_ok=True)
    frames = {
        "pipeline_diagnostics_folds.csv": data,
        "pipeline_diagnostics_summary.csv": summary.reset_index(),
        "pipeline_conditional_intervals.csv": pd.DataFrame(conditional),
        "selected_calibration_folds.csv": probability_bins,
        "selected_calibration_pooled.csv": pooled,
        "selected_threshold_sweep_folds.csv": pd.DataFrame(thresholds),
        "selected_threshold_rules_folds.csv": pd.DataFrame(decisions),
    }
    for name, frame in frames.items():
        temporary = OUTPUT / (name + ".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(OUTPUT / name)
    write_json(OUTPUT / "diagnostics_manifest.json", {
        "code_sha256": file_sha256(Path(__file__)),
        "analysis_protocol_sha256": file_sha256(PLAN),
        "bootstrap_replicates": N_BOOTSTRAPS,
        "bootstrap_seed": SEED,
        "intervals": "95% percentile intervals from paired household resampling within each validation fold",
        "average_precision": "Average precision on each outer validation fold",
        "pr_auc": "Trapezoidal area under the precision-recall curve on each outer validation fold",
        "calibration": "Ten equal-width bins of pooled outer-validation predictions",
        "threshold_sweep": "Descriptive only. Each fold retains its inner-selected model and original probabilities.",
        "outputs": {name: file_sha256(OUTPUT / name) for name in frames},
    })
    print(summary[[f"{m}_mean" for m in METRICS]].round(5).to_string(), flush=True)


if __name__ == "__main__":
    evaluate()
