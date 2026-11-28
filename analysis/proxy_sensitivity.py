"""Paired household-grouped sensitivity analysis for near-target survey fields."""

import argparse
import json
import sys
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import f1_score

import modeling
from audit_inputs import PROXY, file_sha256
from paths import CANONICAL, WORK


REFERENCE = Path(modeling.__file__)
AUDIT = WORK / "denetim/input_audit.json"
PLAN = WORK / "proxy_protocol.json"
OUTPUT = WORK / "proxy_results"
PRIVATE = WORK / "private" / "out_of_fold"
SCENARIOS = {
    "all": (),
    "without_search": PROXY[:1],
    "without_search_and_selling": PROXY[:2],
    "without_search_selling_and_banking": PROXY,
    "search_only": (),
}
REQUIRED_VERSIONS = {
    "python": "3.13.9", "pandas": "3.0.5", "scikit-learn": "1.9.0",
    "xgboost": "3.4.0", "catboost": "1.2.8",
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_reference():
    return modeling


def protocol(core):
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if audit["predictors_in_E_by_exact_code"] or audit["questionnaire_codes_in_E_but_not_in_exclusion_list"]:
        raise ValueError("Resolve e-commerce questionnaire coverage before training.")
    environment = {
        "python": ".".join(str(v) for v in sys.version_info[:3]),
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "catboost": catboost.__version__,
    }
    if environment != REQUIRED_VERSIONS:
        raise ValueError(f"Unexpected analysis environment: {environment}.")
    return {
        "analysis": "Household-grouped analysis of concurrent predictors",
        "data_sha256": file_sha256(CANONICAL),
        "input_audit_sha256": file_sha256(AUDIT),
        "model_code_sha256": file_sha256(REFERENCE),
        "survey_fields_sha256": file_sha256(REFERENCE.with_name("survey_fields.py")),
        "analysis_code_sha256": file_sha256(Path(__file__)),
        "environment": environment,
        "outer_folds": core.OUTER_FOLDS, "outer_seed": core.SEED,
        "inner_folds": core.INNER_FOLDS,
        "inner_seed_rule": "2025 + 1000 × outer fold number (1-based)",
        "scenarios_exclusions": {name: list(exclude) for name, exclude in SCENARIOS.items()},
        "search_only_predictors": [PROXY[0]],
        "scenario_pipelines": list(core.PIPELINES),
        "search_only_pipelines": ["Logistic_full"],
        "reduced_feature_sizes": list(core.SIZES),
        "feature_size_rationale": "All predictor sets use the same grid to isolate the effect of excluding concurrent activities.",
        "threshold_grid": core.THRESHOLDS.tolist(),
        "threshold_selection": "Pooled inner validation F1, then nearest to 0.50, then lower threshold.",
        "pipeline_selection": "Mean inner validation F1, then smaller set, then pipeline name, then candidate index.",
        "hyperparameter_candidates": core.parameter_candidates(),
        "primary_exclusion_contrast": "all versus without_search_and_selling",
        "other_exclusion_contrasts": ["without_search", "without_search_selling_and_banking"],
        "performance": "Report held-out outer fold F1 and ROC-AUC for each pipeline and the inner-selected procedure.",
        "paired_summary": "Compute mean of per-fold differences on identical splits.",
        "explanation": "Fit full-feature CatBoost separately in each scenario. Rank variables by mean absolute SHAP over outer validation rows, weighting folds by validation row count.",
    }


def select_threshold(y, scores, splits, thresholds):
    order = np.argsort(scores, kind="stable")
    pos = np.concatenate(([0], np.cumsum(y[order], dtype=np.int64)))
    idx = np.searchsorted(scores[order], thresholds, side="left")
    tp = pos[-1] - pos[idx]
    f1 = 2 * tp / (len(y) - idx + pos[-1])
    best = min(np.flatnonzero(f1 == f1.max()), key=lambda k: (abs(thresholds[k] - .5), k))
    threshold = float(thresholds[best])
    fold_scores = [f1_score(y[val], scores[val] >= threshold) for _, val in splits]
    return threshold, float(np.mean(fold_scores))


def selection(core, x, y, groups, seed, pipelines, scenario, fold):
    features = list(x.columns)
    split = core.grouped_splits(x, y, groups, core.INNER_FOLDS, seed)
    ranks = []
    sizes = {}
    candidates = core.parameter_candidates()
    methods = {"CatBoost_SHAP": "SHAP", "CatBoost_Permutation": "Permutation"}
    if set(pipelines) & methods.keys():
        print(f"{scenario} fold {fold}: ranking and subset sizes", flush=True)
        ranks = [
            core.rank_features(x.iloc[train].reset_index(drop=True), y[train], groups[train],
                               features, seed + 100 + j)
            for j, (train, _) in enumerate(split)
        ]
        baseline = candidates["CatBoost_full"][0]
        for method in methods.values():
            size_scores = []
            for size in core.SIZES:
                oof = np.full(len(y), np.nan)
                for j, (train, val) in enumerate(split):
                    chosen = ranks[j][method][:size]
                    probe = core.fitted_model("CatBoost_full", baseline, chosen, x.iloc[train],
                                              y[train], seed + 300 + j)
                    oof[val] = core.predict(probe, "CatBoost_full", chosen, x.iloc[val])
                _, score = select_threshold(y, oof, split, core.THRESHOLDS)
                size_scores.append((score, size))
            sizes[method] = min(size_scores, key=lambda row: (-row[0], row[1]))[1]

    best_by_pipeline = []
    candidate_rows = []
    for pipeline in pipelines:
        method = methods.get(pipeline)
        size = sizes[method] if method else len(features)
        for index, params in enumerate(candidates[pipeline]):
            oof = np.full(len(y), np.nan)
            for j, (train, val) in enumerate(split):
                chosen = ranks[j][method][:size] if method else features
                model = core.fitted_model(pipeline, params, chosen, x.iloc[train], y[train], seed + 500 + j)
                oof[val] = core.predict(model, pipeline, chosen, x.iloc[val])
            if not np.isfinite(oof).all():
                raise ValueError("An inner validation probability is missing or invalid.")
            threshold, score = select_threshold(y, oof, split, core.THRESHOLDS)
            candidate_rows.append({
                "pipeline": pipeline, "candidate_index": index, "params": params,
                "inner_f1": score, "threshold": threshold, "size": size, "method": method,
            })
        pipeline_best = min(
            (r for r in candidate_rows if r["pipeline"] == pipeline),
            key=lambda r: (-r["inner_f1"], r["candidate_index"]),
        )
        best_by_pipeline.append(pipeline_best)
        print(f"{scenario} fold {fold}: {pipeline} candidate search complete", flush=True)
    winner = min(
        best_by_pipeline,
        key=lambda r: (-r["inner_f1"], r["size"], r["pipeline"], r["candidate_index"]),
    )
    return best_by_pipeline, winner


def run_fold(core, x, y, groups, train, val, fold, scenario, pipelines):
    seed = core.SEED + 1000 * fold
    x_train = x.iloc[train].reset_index(drop=True)
    x_val = x.iloc[val]
    features = list(x.columns)
    best, winner = selection(core, x_train, y[train], groups[train], seed, pipelines, scenario, fold)
    rankings = {}
    if any(r["method"] for r in best):
        rankings = core.rank_features(x_train, y[train], groups[train], features, seed + 900)
    rows = []
    stored_predictions = {}
    shap_ranking = {}
    for candidate in best:
        pipeline = candidate["pipeline"]
        method = candidate["method"]
        chosen = rankings[method][: candidate["size"]] if method else features
        model = core.fitted_model(pipeline, candidate["params"], chosen, x_train, y[train], seed + 950)
        probabilities = core.predict(model, pipeline, chosen, x_val)
        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid outer validation probability.")
        stored_predictions[pipeline] = probabilities
        rows.append({
            **candidate, "scenario": scenario, "fold": fold, "n_validation": len(val),
            "available_predictors": len(features), "features": chosen,
            "selected_by_inner_cv": candidate == winner,
            **core.outer_metrics(y[val], probabilities, candidate["threshold"]),
        })
        if pipeline == "CatBoost_full":
            categorical = [field for field in chosen if field not in core.NUMERIC]
            pool = catboost.Pool(core.prepared_cat(x_val, chosen), cat_features=categorical)
            values = model.get_feature_importance(pool, type="ShapValues", thread_count=2)[:, :-1]
            shap_ranking = dict(zip(chosen, np.abs(values).mean(axis=0).tolist(), strict=True))
    return rows, shap_ranking, stored_predictions


def run_scenario(core, scenario, only_fold=None):
    manifest = protocol(core)
    if json.loads(PLAN.read_text(encoding="utf-8")) != manifest:
        raise ValueError("The analysis protocol or its source files differ from the locked digest.")
    x, y, groups, _ = core.load_data()
    if scenario == "search_only":
        x = x[[PROXY[0]]]
        pipelines = ("Logistic_full",)
    else:
        x = x.drop(columns=list(SCENARIOS[scenario]))
        pipelines = core.PIPELINES
    out = OUTPUT / scenario
    private = PRIVATE / scenario
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    plan_hash = file_sha256(PLAN)
    for fold, (train, val) in enumerate(core.grouped_splits(x, y, groups, core.OUTER_FOLDS, core.SEED), 1):
        if only_fold is not None and fold != only_fold:
            continue
        checkpoint = out / f"fold_{fold}.json"
        local_predictions = private / f"fold_{fold}.npz"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved["protocol_sha256"] != plan_hash or not local_predictions.is_file():
                raise ValueError(f"Incompatible checkpoint in {scenario}, fold {fold}.")
            continue
        rows, shap_values, probabilities = run_fold(core, x, y, groups, train, val, fold, scenario, pipelines)
        tmp = private / f"fold_{fold}.tmp.npz"
        np.savez_compressed(tmp, index=val, y=y[val], **probabilities)
        tmp.replace(local_predictions)
        write_json(checkpoint, {
            "protocol_sha256": plan_hash, "metrics": rows, "mean_absolute_shap": shap_values,
        })
        print(f"{scenario} fold {fold}: saved", flush=True)


def summarize(core):
    if json.loads(PLAN.read_text(encoding="utf-8")) != protocol(core):
        raise ValueError("The analysis protocol or its source files differ from the locked digest.")
    metrics = []
    shap_ranks = []
    for scenario in SCENARIOS:
        for fold in range(1, core.OUTER_FOLDS + 1):
            record = json.loads((OUTPUT / scenario / f"fold_{fold}.json").read_text(encoding="utf-8"))
            if record["protocol_sha256"] != file_sha256(PLAN):
                raise ValueError(f"Unexpected protocol for {scenario}, fold {fold}.")
            metrics.extend(record["metrics"])
            n = record["metrics"][0]["n_validation"]
            shap_ranks.extend({"scenario": scenario, "fold": fold, "feature": name,
                               "mean_absolute_shap": score, "n_validation": n}
                              for name, score in record["mean_absolute_shap"].items())
    scores = pd.DataFrame(metrics)
    wins = scores[scores["selected_by_inner_cv"]].copy()
    reference = wins.loc[wins["scenario"].eq("all"), ["fold", "f1", "roc_auc"]]
    paired = wins.merge(reference, on="fold", suffixes=("", "_all"), validate="many_to_one")
    paired["delta_f1"] = paired["f1"] - paired["f1_all"]
    paired["delta_roc_auc"] = paired["roc_auc"] - paired["roc_auc_all"]
    summary = paired.groupby("scenario", sort=False).agg(
        mean_f1=("f1", "mean"), sd_f1=("f1", "std"), mean_roc_auc=("roc_auc", "mean"),
        sd_roc_auc=("roc_auc", "std"), mean_delta_f1=("delta_f1", "mean"),
        mean_delta_roc_auc=("delta_roc_auc", "mean"),
    )
    shap = pd.DataFrame(shap_ranks)
    shap["weighted"] = shap["mean_absolute_shap"] * shap["n_validation"]
    ranking = shap.groupby(["scenario", "feature"], sort=False)[["weighted", "n_validation"]].sum()
    ranking["mean_absolute_shap"] = ranking["weighted"] / ranking["n_validation"]
    ranking = ranking.reset_index().sort_values(["scenario", "mean_absolute_shap"], ascending=[True, False])
    ranking["rank"] = ranking.groupby("scenario").cumcount() + 1
    scores.to_csv(OUTPUT / "pipeline_outer_folds.csv", index=False)
    summary.to_csv(OUTPUT / "proxy_sensitivity_summary.csv")
    ranking[["scenario", "rank", "feature", "mean_absolute_shap"]].to_csv(OUTPUT / "shap_ranking.csv", index=False)
    print(summary.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["lock", "run", "summarize"])
    parser.add_argument("--scenario", choices=list(SCENARIOS))
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    core = load_reference()
    if args.mode == "lock":
        current = protocol(core)
        if PLAN.exists():
            if json.loads(PLAN.read_text(encoding="utf-8")) != current:
                raise ValueError("The existing protocol belongs to a different run.")
            return
        rng = np.random.default_rng(2025)
        y = rng.integers(0, 2, 240, dtype=np.int8)
        scores = np.round(rng.random(len(y)), 3)
        splits = [(np.array([], dtype=int), val) for val in np.array_split(np.arange(len(y)), 3)]
        expected = core.threshold_and_fold_f1(y, scores, splits)
        if select_threshold(y, scores, splits, core.THRESHOLDS) != expected:
            raise ValueError("Threshold implementations disagree.")
        write_json(PLAN, current)
        print(f"Protocol locked: {file_sha256(PLAN)}", flush=True)
    elif args.mode == "run":
        if not args.scenario:
            parser.error("--scenario is required to run")
        run_scenario(core, args.scenario, args.fold)
    else:
        summarize(core)


if __name__ == "__main__":
    main()
