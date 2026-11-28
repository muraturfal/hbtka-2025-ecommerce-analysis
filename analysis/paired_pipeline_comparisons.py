"""Corrected paired comparisons for the expanded-grid modelling pipelines."""

from statistics import mean, stdev

import numpy as np
import pandas as pd
from scipy.stats import t

from expanded_feature_selection import write_csv
from household_bootstrap import PIPELINE_PAIRS
from outer_fold_diagnostics import OUTPUT as DIAGNOSTICS
from paths import WORK


def holm_adjust(p_values):
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate((len(order) - np.arange(len(order))) * p_values[order]),
    )
    return adjusted


def main():
    folds = pd.read_csv(WORK / "denetim/outer_fold_audit.csv")
    if len(folds) != 5 or not folds["household_overlap"].eq(0).all():
        raise ValueError("Expected five household-grouped outer folds.")
    ratio = mean(folds["households_validation"] / folds["households_train"])
    scores = pd.read_csv(DIAGNOSTICS / "pipeline_diagnostics_folds.csv").set_index(["pipeline", "fold"])
    results = []
    for metric in ("f1", "roc_auc"):
        rows = []
        for left, right in PIPELINE_PAIRS:
            reference, candidate = left.split(":")[1], right.split(":")[1]
            ref = scores.loc[reference, metric].reindex(folds["outer_fold"])
            reduced = scores.loc[candidate, metric].reindex(folds["outer_fold"])
            delta = (reduced - ref).tolist()
            if not np.isfinite(delta).all():
                raise ValueError(f"Missing paired scores for {candidate} versus {reference}.")
            difference = mean(delta)
            corrected_se = stdev(delta) * (1 / len(delta) + ratio) ** 0.5
            if corrected_se <= 0:
                raise ValueError(f"Cannot estimate corrected variance for {candidate} versus {reference}.")
            df = len(delta) - 1
            t_statistic = difference / corrected_se
            margin = float(t.ppf(.975, df)) * corrected_se
            rows.append({
                "metric": metric, "reference": reference, "candidate": candidate,
                "difference": difference, "low": difference - margin, "high": difference + margin,
                "t_statistic": t_statistic, "degrees_of_freedom": df,
                "p": float(2 * t.sf(abs(t_statistic), df)),
            })
        for row, adjusted in zip(rows, holm_adjust(np.array([r["p"] for r in rows])), strict=True):
            row["holm_p"] = float(adjusted)
        results.extend(rows)
    write_csv(pd.DataFrame(results), "expanded_paired_comparisons.csv")


if __name__ == "__main__":
    main()
