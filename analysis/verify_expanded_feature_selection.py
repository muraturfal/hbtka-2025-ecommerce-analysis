"""Verify the expanded-grid tables and render the outer-fold F1 curve."""

from itertools import combinations
from math import isclose, sqrt
from statistics import mean, stdev

import pandas as pd

from expanded_feature_selection import METHODS, OUTPUT, SIZES, load_json, write_csv


def verify_selection(curve, finalists):
    choices = []
    expected_sizes = {"Full": {78}, **{method: set(SIZES) for method in METHODS}}
    for fold in range(1, 6):
        rows = curve[curve["fold"] == fold]
        if len(rows) != 17 or rows.groupby("method")["size"].agg(set).to_dict() != expected_sizes:
            raise ValueError(f"Incomplete performance grid in fold {fold}.")
        training = load_json(OUTPUT / f"training_{fold}.json")
        full = training["curve"][0]
        full_se = stdev(full["inner_fold_f1"]) / sqrt(len(full["inner_fold_f1"]))
        cutoff = mean(full["inner_fold_f1"]) - full_se
        for method in METHODS:
            reduced = rows[rows["method"] == method].sort_values("size")
            eligible = reduced[reduced["inner_f1"] >= cutoff]
            one_se_size = None if eligible.empty else int(eligible.iloc[0]["size"])
            best = reduced.loc[reduced["inner_f1"].idxmax()]
            tuned = finalists[(finalists["fold"] == fold) & (finalists["method_label"] == method)].iloc[0]
            if tuned["size"] != best["size"]:
                raise ValueError(f"Best size does not match the inner grid in fold {fold}, {method}.")
            reported = tuned["smallest_within_one_se"]
            if (one_se_size is None and not pd.isna(reported)) or (
                one_se_size is not None and reported != one_se_size
            ):
                raise ValueError(f"One-SE size does not match the inner grid in fold {fold}, {method}.")
            choices.append({
                "fold": fold, "method": method,
                "highest_inner_f1_size": int(best["size"]),
                "highest_inner_f1": float(best["inner_f1"]),
                "full_inner_f1": float(full["inner_f1"]), "full_inner_f1_se": full_se,
                "one_se_cutoff": cutoff, "smallest_within_one_se": one_se_size,
                "one_se_size_outer_f1": None if eligible.empty else float(eligible.iloc[0]["f1"]),
            })
    return pd.DataFrame(choices)


def verify_stability():
    frequency = pd.read_csv(OUTPUT / "expanded_selection_frequency.csv")
    stability = pd.read_csv(OUTPUT / "expanded_stability.csv")
    pairs = pd.read_csv(OUTPUT / "expanded_fold_pair_jaccard.csv")
    for row in stability.itertuples(index=False):
        n = row.folds
        frequencies = frequency[(frequency["selection"] == row.selection) & (frequency["method"] == row.method)]
        overlap = pairs[(pairs["selection"] == row.selection) & (pairs["method"] == row.method)]
        counts = frequencies["folds_selected"]
        d = len(counts)
        expected_pairs = set(combinations(range(1, n + 1), 2))
        if d != 78 or set(zip(overlap["fold_a"], overlap["fold_b"])) != expected_pairs:
            raise ValueError(f"Incomplete stability inputs for {row.selection}, {row.method}.")
        mean_intersection = sum(v * (v - 1) / 2 for v in counts) / len(expected_pairs)
        expected_intersection = row.mean_size**2 / d
        nogueira = (mean_intersection - expected_intersection) / (row.mean_size - expected_intersection)
        avg_jaccard = mean(overlap["intersection"] / overlap["union"])
        if not isclose(nogueira, row.nogueira, abs_tol=1e-12) or not isclose(
            avg_jaccard, row.mean_jaccard, abs_tol=1e-12
        ) or int((counts == n).sum()) != row.features_in_every_fold:
            raise ValueError(f"Stability result differs for {row.selection}, {row.method}.")


def main():
    curve = pd.read_csv(OUTPUT / "performance_by_size_folds.csv")
    finalists = pd.read_csv(OUTPUT / "tuned_pipeline_folds.csv")
    one_se = verify_selection(curve, finalists)
    verify_stability()
    performance = pd.read_csv(OUTPUT / "performance_by_size.csv")
    for row in performance.itertuples(index=False):
        folds = curve[(curve["method"] == row.method) & (curve["size"] == row.size)]
        if len(folds) != 5 or not isclose(mean(folds["f1"]), row.f1_mean, abs_tol=1e-12):
            raise ValueError(f"Invalid outer mean F1 for {row.method}, {row.size} predictors.")
    write_csv(one_se, "one_se_selection_by_fold.csv")
    print("Verified size decisions, stability calculations and F1 means.")


if __name__ == "__main__":
    main()
