"""Reference classifiers evaluated on the same outer folds as the main analysis."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score

from audit_inputs import file_sha256
from proxy_sensitivity import PLAN, PRIVATE, WORK, load_reference, protocol, selection, write_json


OUTPUT = WORK / "reference_results"
CONFIG = WORK / "reference_protocol.json"
FEATURES = {
    "majority": (),
    "demographic_logistic": ("YAS", "CINSIYET", "OKUL_BITEN", "hane_aylik_gelir_grp_5", "IBBS_1"),
    "digital_activity_logistic": (
        "INT_FAAL_EPOSTA", "INT_FAAL_TELEFON", "INT_FAAL_SOSYAL_GRKATILIM",
        "INT_FAAL_MESAJ", "INT_FAAL_ONLINE_HABER",
    ),
}
LABELS = {
    "majority": "Training-fold majority class",
    "demographic_logistic": "Demographic and socioeconomic logistic regression",
    "digital_activity_logistic": "General digital activity logistic regression",
}


def locked_configuration(core):
    with PLAN.open(encoding="utf-8") as file:
        if json.load(file) != protocol(core):
            raise ValueError("The main analysis protocol differs from its locked configuration.")
    return {
        "base_protocol_sha256": file_sha256(PLAN),
        "reference_code_sha256": file_sha256(Path(__file__)),
        "predictors": {name: list(fields) for name, fields in FEATURES.items()},
        "reference_definition": {
            "majority": "The outer training class prevalence is the probability for every validation observation. Use class 1 when it is at least 0.5.",
            "demographic_logistic": "Age, sex, education, household income group, and NUTS-1 region.",
            "digital_activity_logistic": "The first five items in the B4 internet activity group, from B4.1 to B4.5.",
        },
        "logistic_selection": "Use the same 20 logistic candidates, preprocessing, inner folds, and threshold rule as the main protocol.",
        "probability_metric": "Average precision is the step-wise summary of the precision-recall curve.",
    }


def evaluate(core, y, probabilities, threshold):
    labels = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    measures = core.outer_metrics(y, probabilities, threshold)
    measures["average_precision"] = measures.pop("pr_auc")
    return {
        **measures, "mcc": float(matthews_corrcoef(y, labels)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("lock", "run"))
    args = parser.parse_args()
    core = load_reference()
    configuration = locked_configuration(core)
    if args.mode == "lock":
        if CONFIG.exists():
            raise FileExistsError("The reference model protocol is already locked.")
        write_json(CONFIG, configuration)
        print(f"Reference model protocol locked: {file_sha256(CONFIG)}", flush=True)
        return

    if json.loads(CONFIG.read_text(encoding="utf-8")) != configuration:
        raise ValueError("The reference model configuration differs from the locked protocol.")
    if OUTPUT.exists():
        raise FileExistsError(f"Reference results already exist at {OUTPUT}.")
    x, y, groups, predictors = core.load_data()
    for fields in FEATURES.values():
        if not set(fields).issubset(predictors):
            raise ValueError("A reference predictor was not in the audited input set.")
    expected = pd.read_csv(WORK / "denetim/outer_fold_audit.csv").set_index("outer_fold")
    private = PRIVATE / "reference_models"
    private.mkdir(parents=True, exist_ok=True)
    rows = []
    thresholds = []
    calibration = []
    outer = core.grouped_splits(x, y, groups, core.OUTER_FOLDS, core.SEED)
    for fold, (train, val) in enumerate(outer, 1):
        if (len(val), int(y[val].sum()), int(len(np.unique(groups[val])))) != (
            expected.loc[fold, "n_validation"], expected.loc[fold, "n_positive_validation"],
            expected.loc[fold, "households_validation"],
        ):
            raise ValueError(f"Reference fold {fold} differs from the input audit.")
        with np.load(PRIVATE / "search_only" / f"fold_{fold}.npz", allow_pickle=False) as aligned:
            np.testing.assert_array_equal(val, aligned["index"])
            np.testing.assert_array_equal(y[val], aligned["y"])
        seed = core.SEED + 1000 * fold
        predictions = {}
        for name, fields in FEATURES.items():
            if name == "majority":
                probabilities = np.full(len(val), y[train].mean())
                threshold, candidate_index, inner_f1 = .5, None, None
            else:
                x_train = x.iloc[train][list(fields)].reset_index(drop=True)
                _, selected = selection(
                    core, x_train, y[train], groups[train], seed, ("Logistic_full",), name, fold,
                )
                model = core.fitted_model(
                    "Logistic_full", selected["params"], list(fields), x_train, y[train], seed + 950,
                )
                probabilities = core.predict(model, "Logistic_full", list(fields), x.iloc[val])
                threshold = selected["threshold"]
                candidate_index = selected["candidate_index"]
                inner_f1 = selected["inner_f1"]
            if not np.isfinite(probabilities).all():
                raise ValueError(f"Invalid probabilities in {name}, fold {fold}.")
            predictions[name] = probabilities
            rows.append({
                "reference_model": name, "label": LABELS[name], "fold": fold,
                "n_validation": len(val), "threshold": threshold, "predictors": len(fields),
                "candidate_index": candidate_index, "inner_f1": inner_f1,
                **evaluate(core, y[val], probabilities, threshold),
            })
            for threshold_step in range(10, 91, 5):
                fixed = threshold_step / 100
                fixed_labels = probabilities >= fixed
                thresholds.append({
                    "reference_model": name, "fold": fold, "threshold": fixed,
                    "f1": f1_score(y[val], fixed_labels),
                    "precision": precision_score(y[val], fixed_labels, zero_division=0),
                    "recall": recall_score(y[val], fixed_labels),
                })
            calibration.extend({"reference_model": name, **row}
                               for row in core.calibration_bins(y[val], probabilities, fold))
        np.savez_compressed(private / f"fold_{fold}.npz", index=val, y=y[val], **predictions)
        print(f"Reference fold {fold}: complete", flush=True)

    metrics = pd.DataFrame(rows)
    fields = ("f1", "roc_auc", "precision", "recall", "balanced_accuracy", "mcc",
              "average_precision", "brier")
    summary = metrics.groupby(["reference_model", "label"], sort=False)[list(fields)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    OUTPUT.mkdir()
    metrics.to_csv(OUTPUT / "reference_outer_folds.csv", index=False)
    summary.reset_index().to_csv(OUTPUT / "reference_summary.csv", index=False)
    pd.DataFrame(thresholds).to_csv(OUTPUT / "reference_threshold_curves.csv", index=False)
    pd.DataFrame(calibration).to_csv(OUTPUT / "reference_calibration_bins.csv", index=False)
    print(summary[["f1_mean", "roc_auc_mean", "balanced_accuracy_mean", "mcc_mean"]].to_string())


if __name__ == "__main__":
    main()
