"""Assess the threshold and repeat sensitivity of permutation feature rankings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from audit_inputs import WORK, file_sha256
from expanded_feature_selection import OUTPUT as EXPANDED
from expanded_feature_selection import PLAN, load_json, load_reference, protocol
from proxy_sensitivity import select_threshold, write_json


OUTPUT = WORK / "permutation_threshold_audit"
FIXED = "fixed"
RANK_MODEL = "ranking_model"
REDUCED = "reduced_model"
COUNTS = (3, 30)
COMPARISONS = {
    "repeat_count_at_050": ((FIXED, 3), (FIXED, 30)),
    "ranking_model_threshold_at_30": ((FIXED, 30), (RANK_MODEL, 30)),
    "reduced_model_threshold_at_30": ((FIXED, 30), (REDUCED, 30)),
    "reduced_model_threshold_at_3": ((FIXED, 3), (REDUCED, 3)),
    "both_changes_reduced_threshold": ((FIXED, 3), (REDUCED, 30)),
}


def specification(core):
    if load_json(PLAN) != protocol(core):
        raise ValueError("The verified expanded-grid inputs have changed.")
    references = [EXPANDED / f"{prefix}_{fold}.json" for prefix in ("training", "fold")
                  for fold in range(1, core.OUTER_FOLDS + 1)]
    return {
        "analysis_code": file_sha256(Path(__file__)),
        "expanded_protocol": file_sha256(PLAN),
        "reference_fold_files": {p.name: file_sha256(p) for p in references},
        "repeat_counts": list(COUNTS),
        "extra_repeat_seed_offset": 83,
        "threshold_cv_seed_offset": 61,
        "scope": "Descriptive comparison within outer training partitions only",
    }


def ranking_cutoff(core, x, y, groups, features, parameters, seed):
    splits = core.grouped_splits(x, y, groups, core.INNER_FOLDS, seed + 61)
    oof = np.full(len(y), np.nan)
    for split, (train, val) in enumerate(splits):
        model = core.fitted_model("CatBoost_full", parameters, features, x.iloc[train], y[train], seed + 61 + split)
        oof[val] = core.predict(model, "CatBoost_full", features, x.iloc[val])
    if not np.isfinite(oof).all():
        raise ValueError("The ranking threshold has incomplete internal predictions.")
    return select_threshold(y, oof, splits, core.THRESHOLDS)[0]


def scores(y, p, cutoffs):
    return np.fromiter((f1_score(y, p >= t, zero_division=0) for t in cutoffs), dtype=float)


def audit_fold(core, fold, x, y, groups, fields):
    original = load_json(EXPANDED / f"training_{fold}.json")
    comparison = load_json(EXPANDED / f"fold_{fold}.json")
    if any(record["protocol_sha256"] != file_sha256(PLAN) for record in (original, comparison)):
        raise ValueError(f"Unexpected reference protocol in fold {fold}.")
    chosen = next(row for row in comparison["finalists"] if row["method_label"] == "Permutation")
    seed = core.SEED + 1000 * fold + 900
    train, val = core.grouped_splits(x, y, groups, core.RANK_FOLDS, seed)[0]
    parameters = core.parameter_candidates()["CatBoost_full"][0]
    threshold = ranking_cutoff(core, x.iloc[train], y[train], groups[train], fields, parameters, seed)
    cutoffs = {FIXED: .50, RANK_MODEL: threshold, REDUCED: chosen["threshold"]}
    reference = core.fitted_model("CatBoost_full", parameters, fields, x.iloc[train], y[train], seed)
    prepared = core.prepared_cat(x.iloc[val], fields)
    prepared.index = pd.RangeIndex(len(prepared))
    baseline = scores(y[val], reference.predict_proba(prepared, thread_count=2)[:, 1], cutoffs.values())
    first = np.random.default_rng(seed + 17)
    additional = np.random.default_rng(seed + 83)
    drops = np.empty((len(fields), COUNTS[-1], len(cutoffs)))
    print(f"Fold {fold}: rank model threshold {threshold:.3f}; tuned reduced model threshold {chosen['threshold']:.3f}",
          flush=True)
    for j, field in enumerate(fields):
        values = prepared[field].to_numpy()
        permutations = [first.permutation(values) for _ in range(COUNTS[0])]
        permutations.extend(additional.permutation(values) for _ in range(COUNTS[-1] - COUNTS[0]))
        for start in range(0, len(permutations), 3):
            frames = []
            for perm in permutations[start:start + 3]:
                frame = prepared.copy(deep=False)
                frame[field] = perm
                frames.append(frame)
            merged = pd.concat(frames, ignore_index=True)
            probabilities = reference.predict_proba(merged, thread_count=2)[:, 1].reshape((len(frames), len(val)))
            for k, p in enumerate(probabilities, start):
                drops[j, k, :] = baseline - scores(y[val], p, cutoffs.values())
        if (j + 1) % 20 == 0:
            print(f"Fold {fold}: {j + 1} predictors audited", flush=True)

    result = []
    rankings, numeric = {}, {}
    for index, (name, value) in enumerate(cutoffs.items()):
        for count in COUNTS:
            deltas = drops[:, :count, index]
            means = deltas.mean(axis=1)
            numeric[name, count] = pd.Series(means, index=fields)
            ordering = sorted(range(len(fields)), key=lambda j: (-means[j], fields[j]))
            rankings[name, count] = [fields[j] for j in ordering]
            for rank, j in enumerate(ordering, 1):
                result.append({
                    "fold": fold, "evaluation": name, "threshold": value, "repeats": count,
                    "predictor": fields[j], "rank": rank, "mean_f1_drop": float(means[j]),
                    "sd_f1_drop": float(deltas[j].std(ddof=1)),
                })
    if rankings[FIXED, 3] != original["outer_rankings"]["Permutation"]:
        raise ValueError(f"The original permutation ranks do not reproduce exactly in fold {fold}.")
    contrasts = []
    for label, (first_config, second_config) in COMPARISONS.items():
        a, b = rankings[first_config], rankings[second_config]
        r = numeric[first_config].rank().corr(numeric[second_config].rank())
        for size in dict.fromkeys((5, 10, 30, chosen["size"])):
            left, right = set(a[:size]), set(b[:size])
            contrasts.append({
                "fold": fold, "comparison": label, "size": size, "selected_size": chosen["size"],
                "shared": len(left & right), "jaccard": len(left & right) / len(left | right),
                "spearman_all_78": float(r), "rank_1_reference": a[0], "rank_1_alternative": b[0],
            })
    return result, contrasts


def summarize(core, lock):
    fold_results = [load_json(OUTPUT / f"fold_{i}.json") for i in range(1, core.OUTER_FOLDS + 1)]
    if any(row["protocol_sha256"] != lock for row in fold_results):
        raise ValueError("Incompatible checkpoint for the permutation diagnostic.")
    scores = pd.DataFrame(r for fold in fold_results for r in fold["ranks"])
    pairs = pd.DataFrame(r for fold in fold_results for r in fold["comparisons"])
    scores.to_csv(OUTPUT / "permutation_rankings.csv", index=False)
    pairs.to_csv(OUTPUT / "comparison_by_fold.csv", index=False)
    selected = pairs.loc[pairs["size"] == pairs["selected_size"]]
    summary = selected.groupby("comparison", as_index=False).agg(
        spearman_mean=("spearman_all_78", "mean"), spearman_min=("spearman_all_78", "min"),
        spearman_max=("spearman_all_78", "max"), jaccard_mean=("jaccard", "mean"),
        jaccard_min=("jaccard", "min"), jaccard_max=("jaccard", "max"),
        min_shared=("shared", "min"), max_shared=("shared", "max"),
    )
    summary.to_csv(OUTPUT / "comparison_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "run", "summarize"))
    parser.add_argument("--folds", type=int, nargs="+")
    args = parser.parse_args()
    core = load_reference()
    manifest = specification(core)
    plan = OUTPUT / "protocol.json"
    if args.action == "lock":
        OUTPUT.mkdir(exist_ok=True)
        if not plan.exists():
            write_json(plan, manifest)
    if load_json(plan) != manifest:
        raise ValueError("The permutation analysis protocol or inputs have changed.")
    lock = file_sha256(plan)
    if args.action == "run":
        x, y, groups, features = core.load_data()
        outer = core.grouped_splits(x, y, groups, core.OUTER_FOLDS, core.SEED)
        for fold, (train, _) in enumerate(outer, 1):
            if args.folds is not None and fold not in args.folds:
                continue
            checkpoint = OUTPUT / f"fold_{fold}.json"
            if checkpoint.exists():
                if load_json(checkpoint)["protocol_sha256"] != lock:
                    raise ValueError(f"Incompatible permutation checkpoint for fold {fold}.")
                continue
            ranks, comparisons = audit_fold(core, fold, x.iloc[train].reset_index(drop=True), y[train],
                                            groups[train], features)
            write_json(checkpoint, {"protocol_sha256": lock, "ranks": ranks, "comparisons": comparisons})
            print(f"Fold {fold}: original ranking reproduced and alternatives recorded", flush=True)
    if args.action == "summarize":
        summarize(core, lock)


if __name__ == "__main__":
    main()
