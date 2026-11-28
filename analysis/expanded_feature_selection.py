"""Evaluate larger CatBoost feature subsets in the household-grouped design."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from audit_inputs import file_sha256
from survey_fields import MODEL_FEATURES
from proxy_sensitivity import (
    OUTPUT as PROXY_OUTPUT,
    PLAN as PROXY_PLAN,
    PRIVATE as PROXY_PRIVATE,
    WORK,
    load_reference,
    protocol as proxy_protocol,
    select_threshold,
    write_json,
)


OUTPUT = WORK / "feature_selection_expanded"
PLAN = OUTPUT / "protocol.json"
SIZES = (5, 10, 15, 20, 30, 40, 50, 60)
METHODS = ("SHAP", "Permutation")
FULL = "CatBoost_full"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol(core):
    if load_json(PROXY_PLAN) != proxy_protocol(core):
        raise ValueError("The reference analysis inputs or environment differ from the verified run.")
    if tuple(core.SIZES) != SIZES[:len(core.SIZES)]:
        raise ValueError("The expanded grid must preserve the original candidate sizes.")
    reference_files = [
        base / "all" / f"fold_{fold}.{extension}"
        for base, extension in ((PROXY_OUTPUT, "json"), (PROXY_PRIVATE, "npz"))
        for fold in range(1, core.OUTER_FOLDS + 1)
    ]
    return {
        "analysis_code_sha256": file_sha256(Path(__file__)),
        "reference_protocol_sha256": file_sha256(PROXY_PLAN),
        "reference_folds_sha256": {
            str(path.relative_to(WORK)): file_sha256(path) for path in reference_files
        },
        "feature_subset_sizes": list(SIZES),
        "ranking_methods": list(METHODS),
        "size_selection": "Highest mean inner F1 with fixed CatBoost settings; break ties by smaller size.",
        "smallest_within_one_se": (
            "Smallest reduced size whose mean inner F1 is at least the full fixed CatBoost "
            "mean inner F1 minus its fold SD divided by the square root of the inner fold count."
        ),
        "tuning": "Tune each winning size over the original CatBoost grid and reselect its threshold.",
        "outer_curve": "Compare fixed CatBoost settings with thresholds learned in the inner folds.",
        "stability": "Per-method Nogueira index, pairwise Jaccard, and selection frequencies.",
    }


def verified_reference(core, fold, y, validation, features):
    saved = load_json(PROXY_OUTPUT / "all" / f"fold_{fold}.json")
    if saved["protocol_sha256"] != file_sha256(PROXY_PLAN):
        raise ValueError(f"Reference protocol mismatch in fold {fold}.")
    by_pipeline = {row["pipeline"]: row for row in saved["metrics"]}
    with np.load(PROXY_PRIVATE / "all" / f"fold_{fold}.npz") as predictions:
        if not np.array_equal(predictions["index"], validation) or not np.array_equal(
            predictions["y"], y[validation]
        ):
            raise ValueError(f"Outer validation split differs from reference fold {fold}.")
        full = by_pipeline[FULL]
        if full["features"] != features or full["n_validation"] != len(validation):
            raise ValueError(f"Full-model features or sample size differ in fold {fold}.")
        check = core.outer_metrics(y[validation], predictions[FULL], full["threshold"])
        if any(not np.isclose(value, full[key], rtol=0, atol=1e-12) for key, value in check.items()):
            raise ValueError(f"Reference metrics fail verification in fold {fold}.")
    return by_pipeline


def inner_evaluation(core, x, y, splits, features_by_partition, params, seed):
    scores = np.full(len(y), np.nan)
    for partition, ((train, validation), features) in enumerate(zip(splits, features_by_partition, strict=True)):
        model = core.fitted_model(FULL, params, features, x.iloc[train], y[train], seed + partition)
        scores[validation] = core.predict(model, FULL, features, x.iloc[validation])
    if not np.isfinite(scores).all():
        raise ValueError("Invalid inner validation probabilities.")
    threshold, mean_f1 = select_threshold(y, scores, splits, core.THRESHOLDS)
    fold_f1 = [float(f1_score(y[val], scores[val] >= threshold)) for _, val in splits]
    return {"threshold": threshold, "inner_f1": mean_f1, "inner_fold_f1": fold_f1}


def fold_training(core, x, y, groups, features, fold, reference, checkpoint, manifest_hash):
    if checkpoint.exists():
        result = load_json(checkpoint)
        if result["protocol_sha256"] != manifest_hash:
            raise ValueError(f"Training checkpoint for fold {fold} belongs to a different protocol.")
        return result
    seed = core.SEED + 1000 * fold
    splits = core.grouped_splits(x, y, groups, core.INNER_FOLDS, seed)
    print(f"Fold {fold}: ranking on inner training data", flush=True)
    rankings = [
        core.rank_features(x.iloc[train].reset_index(drop=True), y[train], groups[train],
                           features, seed + 100 + partition)
        for partition, (train, _) in enumerate(splits)
    ]
    outer_rankings = core.rank_features(x, y, groups, features, seed + 900)
    candidates = core.parameter_candidates()[FULL]
    baseline = candidates[0]
    full = inner_evaluation(core, x, y, splits, [features] * len(splits), baseline, seed + 300)
    full_se = float(np.std(full["inner_fold_f1"], ddof=1) / np.sqrt(len(splits)))
    curve = [{"method": "Full", "size": len(features), **full}]
    choices = {}
    for method in METHODS:
        previous = reference[f"CatBoost_{method}"]
        if outer_rankings[method][:previous["size"]] != previous["features"]:
            raise ValueError(f"{method} ranking differs from the reference in fold {fold}.")
        size_rows = []
        for size in SIZES:
            chosen = [ranking[method][:size] for ranking in rankings]
            result = inner_evaluation(core, x, y, splits, chosen, baseline, seed + 300)
            size_rows.append({"method": method, "size": size, **result})
            print(f"Fold {fold}: {method}, {size} features, inner F1 {result['inner_f1']:.5f}", flush=True)
        original = min(size_rows[:len(core.SIZES)], key=lambda row: (-row["inner_f1"], row["size"]))
        if original["size"] != previous["size"]:
            raise ValueError(f"{method} size on the original grid differs in fold {fold}.")
        curve.extend(size_rows)
        size = min(size_rows, key=lambda row: (-row["inner_f1"], row["size"]))["size"]
        smallest = next((row["size"] for row in size_rows if row["inner_f1"] >= full["inner_f1"] - full_se), None)
        choices[method] = {"size": size, "smallest_within_one_se": smallest}
    result = {
        "protocol_sha256": manifest_hash, "fold": fold, "curve": curve, "choices": choices,
        "full_inner_f1_se": full_se, "inner_rankings": rankings, "outer_rankings": outer_rankings,
    }
    write_json(checkpoint, result)
    return result


def tune(core, x, y, groups, fold, training, reference, checkpoint, manifest_hash):
    if checkpoint.exists():
        result = load_json(checkpoint)
        if result["protocol_sha256"] != manifest_hash:
            raise ValueError(f"Tuning checkpoint for fold {fold} belongs to a different protocol.")
        return result["choices"]
    seed = core.SEED + 1000 * fold
    splits = core.grouped_splits(x, y, groups, core.INNER_FOLDS, seed)
    choices = {}
    for method in METHODS:
        size = training["choices"][method]["size"]
        previous = reference[f"CatBoost_{method}"]
        if size == previous["size"]:
            choices[method] = {key: previous[key] for key in ("candidate_index", "params", "inner_f1", "threshold")}
            print(f"Fold {fold}: {method} retains the verified {size}-feature configuration", flush=True)
            continue
        chosen = [ranking[method][:size] for ranking in training["inner_rankings"]]
        tested = []
        print(f"Fold {fold}: tuning {method} with {size} features", flush=True)
        for index, params in enumerate(core.parameter_candidates()[FULL]):
            result = inner_evaluation(core, x, y, splits, chosen, params, seed + 500)
            tested.append({"candidate_index": index, "params": params, **result})
            if (index + 1) % 5 == 0:
                print(f"Fold {fold}: {method}, {index + 1} configurations tested", flush=True)
        choices[method] = min(tested, key=lambda row: (-row["inner_f1"], row["candidate_index"]))
    write_json(checkpoint, {"protocol_sha256": manifest_hash, "choices": choices})
    return choices


def evaluate_outer(core, x_train, y_train, x_val, y_val, features, params, threshold, seed):
    model = core.fitted_model(FULL, params, features, x_train, y_train, seed)
    probabilities = core.predict(model, FULL, features, x_val)
    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid outer validation probabilities.")
    return core.outer_metrics(y_val, probabilities, threshold)


def run(core, manifest_hash, only_fold):
    x, y, groups, features = core.load_data()
    splits = core.grouped_splits(x, y, groups, core.OUTER_FOLDS, core.SEED)
    for fold, (train, validation) in enumerate(splits, 1):
        if only_fold is not None and fold != only_fold:
            continue
        checkpoint = OUTPUT / f"fold_{fold}.json"
        if checkpoint.exists():
            if load_json(checkpoint)["protocol_sha256"] != manifest_hash:
                raise ValueError(f"Outer checkpoint for fold {fold} belongs to a different protocol.")
            continue
        reference = verified_reference(core, fold, y, validation, features)
        x_train = x.iloc[train].reset_index(drop=True)
        y_train, train_groups = y[train], groups[train]
        x_val, y_val = x.iloc[validation], y[validation]
        training = fold_training(core, x_train, y_train, train_groups, features, fold, reference,
                                 OUTPUT / f"training_{fold}.json", manifest_hash)
        tuned = tune(core, x_train, y_train, train_groups, fold, training, reference,
                     OUTPUT / f"tuning_{fold}.json", manifest_hash)
        seed = core.SEED + 1000 * fold + 950
        rankings = training["outer_rankings"]
        baseline = core.parameter_candidates()[FULL][0]
        curve = []
        print(f"Fold {fold}: evaluating locked configurations on outer validation data", flush=True)
        for row in training["curve"]:
            method, size = row["method"], row["size"]
            selected = features if method == "Full" else rankings[method][:size]
            metrics = evaluate_outer(core, x_train, y_train, x_val, y_val, selected,
                                     baseline, row["threshold"], seed)
            curve.append({"fold": fold, **row, **metrics})
        finalists = [{
            "method_label": "Full", **{
                key: value for key, value in reference[FULL].items()
                if key not in {"pipeline", "method", "scenario", "selected_by_inner_cv"}
            },
        }]
        for method in METHODS:
            size = training["choices"][method]["size"]
            candidate = tuned[method]
            selected = rankings[method][:size]
            previous = reference[f"CatBoost_{method}"]
            if size == previous["size"]:
                metrics = {key: previous[key] for key in ("f1", "roc_auc", "precision", "recall", "pr_auc",
                                                          "balanced_accuracy", "brier")}
            else:
                metrics = evaluate_outer(core, x_train, y_train, x_val, y_val, selected,
                                         candidate["params"], candidate["threshold"], seed)
            finalists.append({
                "method_label": method, "fold": fold, "features": selected,
                "n_validation": len(validation), "available_predictors": len(features),
                **training["choices"][method], **candidate, **metrics,
            })
        write_json(checkpoint, {
            "protocol_sha256": manifest_hash, "fold": fold, "curve": curve,
            "full_inner_f1_se": training["full_inner_f1_se"], "finalists": finalists,
        })
        print(f"Fold {fold}: saved", flush=True)


def write_csv(frame, name):
    path = OUTPUT / name
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def stability(core, selections, features, prefix):
    summary, frequencies, overlaps, cross = [], [], [], []
    for (label, method), subset in selections.groupby(["selection", "method_label"], sort=False):
        sets = {row.fold: set(row.features) for row in subset.itertuples(index=False)}
        if set(sets) != set(range(1, core.OUTER_FOLDS + 1)):
            raise ValueError(f"Incomplete selections for {label}, {method}.")
        if any(not chosen or chosen - set(features) for chosen in sets.values()):
            raise ValueError(f"Invalid features for {label}, {method}.")
        indicators = np.array([[feature in chosen for feature in features] for chosen in sets.values()], dtype=int)
        selected_fraction = indicators.mean()
        nogueira = 1 - indicators.var(axis=0, ddof=1).mean() / (selected_fraction * (1 - selected_fraction))
        jaccards = []
        for (left, a), (right, b) in combinations(sets.items(), 2):
            score = len(a & b) / len(a | b)
            jaccards.append(score)
            overlaps.append({"selection": label, "method": method, "fold_a": left, "fold_b": right,
                             "intersection": len(a & b), "union": len(a | b), "jaccard": score})
        summary.append({
            "selection": label, "method": method, "folds": len(sets),
            "mean_size": indicators.sum(axis=1).mean(), "nogueira": nogueira,
            "mean_jaccard": np.mean(jaccards), "min_jaccard": min(jaccards), "max_jaccard": max(jaccards),
            "features_in_every_fold": int(indicators.all(axis=0).sum()),
        })
        for feature, column in zip(features, indicators.T, strict=True):
            frequencies.append({"selection": label, "method": method, "feature": feature,
                                "folds_selected": int(column.sum()), "fraction_selected": column.mean()})
    write_csv(pd.DataFrame(summary), f"{prefix}_stability.csv")
    freq = pd.DataFrame(frequencies).sort_values(
        ["selection", "method", "folds_selected", "feature"], ascending=[True, True, False, True]
    )
    write_csv(freq, f"{prefix}_selection_frequency.csv")
    write_csv(pd.DataFrame(overlaps), f"{prefix}_fold_pair_jaccard.csv")
    for (label, fold), subset in selections.groupby(["selection", "fold"], sort=False):
        sets = {row.method_label: set(row.features) for row in subset.itertuples(index=False)}
        a, b = (sets[method] for method in METHODS)
        cross.append({
            "selection": label, "fold": fold, "shared": len(a & b),
            "jaccard": len(a & b) / len(a | b), "shap_size": len(a), "permutation_size": len(b),
        })
    write_csv(pd.DataFrame(cross), f"{prefix}_between_methods.csv")


def summarize(core, manifest_hash):
    paths = [OUTPUT / f"fold_{fold}.json" for fold in range(1, core.OUTER_FOLDS + 1)]
    if not all(path.exists() for path in paths):
        raise ValueError("All outer folds must finish before summarizing the expanded grid.")
    folds = [load_json(path) for path in paths]
    if any(row["protocol_sha256"] != manifest_hash for row in folds):
        raise ValueError("A completed fold belongs to a different protocol.")
    curve = pd.DataFrame(row for fold in folds for row in fold["curve"])
    finalists = pd.DataFrame(row for fold in folds for row in fold["finalists"])
    features = MODEL_FEATURES
    selections = finalists[finalists["method_label"].isin(METHODS)].copy()
    selections["selection"] = "best_inner_f1"
    fixed_rows = []
    for fold in folds:
        training = load_json(OUTPUT / f"training_{fold['fold']}.json")
        if training["protocol_sha256"] != manifest_hash:
            raise ValueError("A training checkpoint belongs to a different protocol.")
        for method, ranking in training["outer_rankings"].items():
            fixed_rows.extend({"fold": fold["fold"], "method_label": method, "features": ranking[:size],
                               "selection": f"fixed_{size:02d}"} for size in SIZES)
    selections = pd.concat([selections, pd.DataFrame(fixed_rows)], ignore_index=True)
    stability(core, selections, features, "expanded")
    write_csv(curve, "performance_by_size_folds.csv")
    write_csv(curve.groupby(["method", "size"], as_index=False).agg(
        f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
        roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
    ), "performance_by_size.csv")
    write_csv(finalists, "tuned_pipeline_folds.csv")
    write_csv(finalists.groupby("method_label", as_index=False).agg(
        f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
        roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
        mean_size=("size", "mean"),
    ), "tuned_pipeline_summary.csv")
    print("All outer folds summarized.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "run", "summarize"))
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    core = load_reference()
    settings = protocol(core)
    if args.action == "lock":
        if PLAN.exists() and load_json(PLAN) != settings:
            raise ValueError("A different protocol already exists in the output directory.")
        OUTPUT.mkdir(exist_ok=True)
        if not PLAN.exists():
            write_json(PLAN, settings)
        return
    if load_json(PLAN) != settings:
        raise ValueError("The expanded-grid protocol or its source files have changed.")
    manifest_hash = file_sha256(PLAN)
    if args.action == "summarize":
        summarize(core, manifest_hash)
    else:
        run(core, manifest_hash, args.fold)
        if args.fold is None:
            summarize(core, manifest_hash)


if __name__ == "__main__":
    main()
