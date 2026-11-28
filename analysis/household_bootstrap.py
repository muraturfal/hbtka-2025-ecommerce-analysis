"""Conditional confidence intervals for paired outer-fold predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from audit_inputs import file_sha256
from proxy_sensitivity import OUTPUT, PLAN, PRIVATE, SCENARIOS, WORK, load_reference, protocol, write_json
from reference_models import CONFIG, FEATURES, OUTPUT as REFERENCE_OUTPUT


N_BOOTSTRAPS = 2000
SEED = 202711
PROXY_PAIRS = tuple(("selected:all", f"selected:{key}") for key in SCENARIOS
                    if key not in {"all", "search_only"})
PIPELINE_PAIRS = (
    ("all:CatBoost_full", "all:CatBoost_SHAP"),
    ("all:CatBoost_full", "all:CatBoost_Permutation"),
    ("all:Logistic_full", "all:CatBoost_full"),
)


class WeightedMeasures:
    def __init__(self, y, probability, threshold):
        self.y = y
        self.probability = probability
        self.prediction = probability >= threshold
        self.tp = self.prediction & y.astype(bool)
        self.order = np.argsort(probability, kind="stable")
        ordered = probability[self.order]
        self.tie_block = np.r_[0, np.cumsum(ordered[:-1] != ordered[1:])]
        self.positive = y[self.order] == 1

    def calculate(self, weights):
        positive = np.sum(weights[self.y == 1])
        negative = np.sum(weights) - positive
        if not positive or not negative:
            raise ValueError("Both classes are required in each bootstrap fold.")
        f1 = 2 * np.sum(weights[self.tp]) / (positive + np.sum(weights[self.prediction]))
        ordered = weights[self.order]
        pos = np.bincount(self.tie_block, ordered * self.positive)
        neg = np.bincount(self.tie_block, ordered * ~self.positive)
        auc = np.dot(pos, np.cumsum(neg) - 0.5 * neg) / (positive * negative)
        return np.array([f1, auc])

    def verify(self, weights):
        expected = np.array([
            f1_score(self.y, self.prediction, sample_weight=weights),
            roc_auc_score(self.y, self.probability, sample_weight=weights),
        ])
        np.testing.assert_allclose(self.calculate(weights), expected, rtol=0, atol=1e-12)


def load_probability_file(path, index, y):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["index"], index)
        np.testing.assert_array_equal(archive["y"], y)
        probabilities = {key: archive[key] for key in archive.files if key not in {"index", "y"}}
    if any(value.shape != y.shape or not np.isfinite(value).all() for value in probabilities.values()):
        raise ValueError(f"Invalid probability data in {path.name}.")
    return probabilities


def fold_measures(index, y, fold, reference, reference_only):
    models = {}
    reference_predictions = load_probability_file(PRIVATE / "reference_models" / f"fold_{fold}.npz", index, y)
    for name in FEATURES:
        row = reference.loc[(name, fold)]
        models[name] = WeightedMeasures(y, reference_predictions[name], row["threshold"])
        np.testing.assert_allclose(
            models[name].calculate(np.ones(len(y))), [row["f1"], row["roc_auc"]], rtol=0, atol=1e-12,
        )
    scenarios = ("search_only",) if reference_only else SCENARIOS
    for scenario in scenarios:
        provenance = json.loads((OUTPUT / scenario / f"fold_{fold}.json").read_text(encoding="utf-8"))
        if provenance["protocol_sha256"] != file_sha256(PLAN):
            raise ValueError(f"Out-of-fold data belong to a different protocol: {scenario}, fold {fold}.")
        predictions = load_probability_file(PRIVATE / scenario / f"fold_{fold}.npz", index, y)
        for row in provenance["metrics"]:
            metric = WeightedMeasures(y, predictions[row["pipeline"]], row["threshold"])
            np.testing.assert_allclose(
                metric.calculate(np.ones(len(y))), [row["f1"], row["roc_auc"]], rtol=0, atol=1e-12,
            )
            if scenario == "all":
                models[f"all:{row['pipeline']}"] = metric
            if row["selected_by_inner_cv"]:
                models["search_only" if scenario == "search_only" else f"selected:{scenario}"] = metric
    return models


def intervals(samples, estimate, label, reference=None):
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    return {"model": label, "reference": reference,
            "f1": estimate[0], "f1_low": bounds[0, 0], "f1_high": bounds[1, 0],
            "roc_auc": estimate[1], "roc_auc_low": bounds[0, 1], "roc_auc_high": bounds[1, 1]}


def run(reference_only):
    core = load_reference()
    if json.loads(PLAN.read_text(encoding="utf-8")) != protocol(core):
        raise ValueError("The analysis protocol differs from its locked configuration.")
    x, target, groups, _ = core.load_data()
    reference = pd.read_csv(REFERENCE_OUTPUT / "reference_outer_folds.csv").set_index(["reference_model", "fold"])
    output = WORK / ("reference_intervals" if reference_only else "analysis_intervals")
    if output.exists():
        raise FileExistsError(f"Confidence interval results already exist at {output}.")
    rng = np.random.default_rng(SEED)
    draws = {}
    estimates = {}
    folds = core.grouped_splits(x, target, groups, core.OUTER_FOLDS, core.SEED)
    for fold, (_, val) in enumerate(folds, 1):
        y = target[val]
        household_index = np.unique(groups[val], return_inverse=True)[1]
        n_households = int(household_index.max()) + 1
        models = fold_measures(val, y, fold, reference, reference_only)
        for label, measure in models.items():
            estimates.setdefault(label, np.zeros(2))
            draws.setdefault(label, np.zeros((N_BOOTSTRAPS, 2)))
            estimates[label] += measure.calculate(np.ones(len(y))) / len(folds)
        for i in range(N_BOOTSTRAPS):
            sampled = rng.integers(n_households, size=n_households)
            weights = np.bincount(sampled, minlength=n_households)[household_index]
            for label, measure in models.items():
                if i == 0:
                    measure.verify(weights)
                draws[label][i] += measure.calculate(weights) / len(folds)
        print(f"Household bootstrap fold {fold}: complete", flush=True)
    contrasts = () if reference_only else PROXY_PAIRS + PIPELINE_PAIRS
    results = [intervals(draws[name], estimates[name], name) for name in estimates]
    for base, candidate in contrasts:
        results.append(intervals(draws[candidate] - draws[base],
                                 estimates[candidate] - estimates[base], candidate, base))
    output.mkdir()
    pd.DataFrame(results).to_csv(output / "conditional_household_bootstrap.csv", index=False)
    write_json(output / "bootstrap_method.json", {
        "seed": SEED, "replications": N_BOOTSTRAPS, "interval": "95% percentile",
        "resampling_unit": "Household sampled with replacement within each outer validation fold",
        "pairing": "Apply the same household resamples to every model within a fold",
        "estimand": "Arithmetic mean of outer-fold metrics, conditional on the fitted models and folds",
        "limitations": "The models and selected thresholds are fixed. The intervals do not estimate training variation or correct for overlapping cross-validation training sets.",
        "analysis_protocol_sha256": file_sha256(PLAN),
        "reference_protocol_sha256": file_sha256(CONFIG),
        "bootstrap_code_sha256": file_sha256(Path(__file__)),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    run(args.reference_only)


if __name__ == "__main__":
    main()
