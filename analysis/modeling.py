"""Model fitting, ranking, thresholds and grouped validation utilities."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


from paths import CANONICAL
from survey_fields import ECOMMERCE_BLOCK, GROUP, MODEL_FEATURES, NUMERIC, TARGET


SEED = 2025
OUTER_FOLDS = 5
INNER_FOLDS = 3
RANK_FOLDS = 4
SIZES = (5, 10, 15, 20, 30)
THRESHOLDS = np.linspace(0.10, 0.90, 161)
PIPELINES = (
    "Logistic_full",
    "RandomForest_full",
    "XGBoost_full",
    "CatBoost_full",
    "CatBoost_SHAP",
    "CatBoost_Permutation",
)


def load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    features = MODEL_FEATURES
    frame = pd.read_excel(CANONICAL, sheet_name=0)
    expected = {0: 12318, 1: 10184}
    if len(frame) != 22502 or frame[TARGET].value_counts().to_dict() != expected:
        raise RuntimeError("Input size or target counts differ from the protocol.")
    if len(features) != 78 or len(set(features)) != 78:
        raise RuntimeError("Expected 78 unique features.")
    if set(features) - set(frame.columns):
        raise RuntimeError("A locked feature is missing from the input.")
    if set(features) & (set(ECOMMERCE_BLOCK) | {TARGET, GROUP}):
        raise RuntimeError("Target, group, or e-commerce block found in features.")
    if frame[features + [GROUP, TARGET]].isna().any().any():
        raise RuntimeError("Missing model, group, or target cell.")
    if frame[GROUP].nunique() != 11037:
        raise RuntimeError("Unexpected household count.")
    x = frame[features].copy()
    y = frame[TARGET].to_numpy(dtype=np.int8)
    groups = frame[GROUP].to_numpy()
    return x, y, groups, features


def grouped_splits(
    x: pd.DataFrame, y: np.ndarray, groups: np.ndarray, folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    result = list(splitter.split(x, y, groups))
    seen = np.zeros(len(x), dtype=np.int8)
    for train, validation in result:
        if set(groups[train]) & set(groups[validation]):
            raise RuntimeError("Household overlap in validation split.")
        seen[validation] += 1
    if not np.all(seen == 1):
        raise RuntimeError("Validation coverage is not exactly once per row.")
    return result


def parameter_candidates() -> dict[str, list[dict]]:
    def sample(baseline: dict, options: dict, seed: int) -> list[dict]:
        candidates = [baseline]
        seen = {json.dumps(baseline, sort_keys=True)}
        for candidate in ParameterSampler(options, n_iter=40, random_state=seed):
            key = json.dumps(candidate, sort_keys=True)
            if key not in seen:
                candidates.append(candidate)
                seen.add(key)
            if len(candidates) == 20:
                break
        if len(candidates) != 20:
            raise RuntimeError("Expected 20 unique parameter candidates.")
        return candidates

    logistic = [{"C": 1.0, "class_weight": None}]
    for weight in (None, "balanced"):
        for c in (0.03, 0.1, 0.3, 0.6, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0):
            candidate = {"C": c, "class_weight": weight}
            if candidate not in logistic:
                logistic.append(candidate)
            if len(logistic) == 20:
                break
        if len(logistic) == 20:
            break
    if len(logistic) != 20:
        raise RuntimeError("Expected 20 logistic candidates.")
    forest = sample(
        {"n_estimators": 300, "min_samples_leaf": 2, "max_features": "sqrt", "max_depth": None, "class_weight": None},
        {"n_estimators": [150, 250, 350, 500], "min_samples_leaf": [1, 2, 4, 8], "max_features": ["sqrt", 0.5, 0.8], "max_depth": [None, 8, 12, 18, 24], "class_weight": [None, "balanced_subsample"]},
        SEED + 43,
    )
    xgb = sample(
        {"n_estimators": 350, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.80, "colsample_bytree": 0.80, "reg_lambda": 1.0, "gamma": 0.0},
        {"n_estimators": [250, 350, 500, 700], "learning_rate": [0.025, 0.04, 0.06, 0.08], "max_depth": [3, 4, 5, 6, 7], "min_child_weight": [1, 3, 5, 8], "subsample": [0.70, 0.85, 1.00], "colsample_bytree": [0.70, 0.85, 1.00], "reg_lambda": [1.0, 3.0, 6.0, 10.0], "gamma": [0.0, 0.05, 0.15, 0.30]},
        SEED + 11,
    )
    cat = sample(
        {"iterations": 350, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "random_strength": 1.0, "border_count": 254},
        {"iterations": [250, 350, 500, 700], "depth": [4, 5, 6, 7, 8], "learning_rate": [0.025, 0.04, 0.06, 0.08], "l2_leaf_reg": [2.0, 4.0, 7.0, 10.0], "random_strength": [0.25, 0.75, 1.5, 3.0], "border_count": [64, 128, 254]},
        SEED + 29,
    )
    return {
        "Logistic_full": logistic,
        "RandomForest_full": forest,
        "XGBoost_full": xgb,
        "CatBoost_full": cat,
        "CatBoost_SHAP": cat,
        "CatBoost_Permutation": cat,
    }


def prepared_cat(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    result = frame[features].copy()
    for feature in features:
        if feature not in NUMERIC:
            result[feature] = result[feature].astype(str)
    return result


def fitted_model(
    pipeline: str,
    params: dict,
    features: list[str],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    seed: int,
):
    numeric = [feature for feature in features if feature in NUMERIC]
    categorical = [feature for feature in features if feature not in NUMERIC]
    if pipeline.startswith("CatBoost"):
        model = CatBoostClassifier(
            **params, loss_function="Logloss", verbose=False,
            allow_writing_files=False, thread_count=2, random_seed=seed,
        )
        model.fit(prepared_cat(x_train, features), y_train, cat_features=categorical)
        return model
    numeric_transform = StandardScaler() if pipeline == "Logistic_full" else "passthrough"
    preprocessor = ColumnTransformer(
        [("numeric", numeric_transform, numeric),
         ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32), categorical)],
        remainder="drop",
    )
    if pipeline == "Logistic_full":
        estimator = LogisticRegression(**params, solver="liblinear", max_iter=2000, random_state=seed)
    elif pipeline == "RandomForest_full":
        estimator = RandomForestClassifier(**params, n_jobs=2, random_state=seed)
    elif pipeline == "XGBoost_full":
        estimator = XGBClassifier(**params, objective="binary:logistic", eval_metric="logloss", tree_method="hist", n_jobs=2, random_state=seed)
    else:
        raise ValueError(pipeline)
    model = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    model.fit(x_train[features], y_train)
    return model


def predict(model, pipeline: str, features: list[str], x: pd.DataFrame) -> np.ndarray:
    data = prepared_cat(x, features) if pipeline.startswith("CatBoost") else x[features]
    return model.predict_proba(data)[:, 1]


def rank_features(
    x: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
    features: list[str], seed: int,
) -> dict[str, list[str]]:
    rank_train, rank_validation = grouped_splits(x, y, groups, RANK_FOLDS, seed)[0]
    baseline = parameter_candidates()["CatBoost_full"][0]
    model = fitted_model("CatBoost_full", baseline, features, x.iloc[rank_train], y[rank_train], seed)
    rank_x = x.iloc[rank_validation]
    rank_y = y[rank_validation]
    category_names = [feature for feature in features if feature not in NUMERIC]
    pool = Pool(prepared_cat(rank_x, features), label=rank_y, cat_features=category_names)
    shap_values = model.get_feature_importance(pool, type="ShapValues")[:, :-1]
    shap_scores = np.abs(shap_values).mean(axis=0)
    baseline_pred = predict(model, "CatBoost_full", features, rank_x) >= 0.5
    baseline_f1 = f1_score(rank_y, baseline_pred)
    rng = np.random.default_rng(seed + 17)
    permutation_scores = []
    for feature in features:
        drops = []
        for _ in range(3):
            changed = rank_x.copy()
            changed[feature] = rng.permutation(changed[feature].to_numpy())
            score = f1_score(rank_y, predict(model, "CatBoost_full", features, changed) >= 0.5)
            drops.append(baseline_f1 - score)
        permutation_scores.append(float(np.mean(drops)))
    return {
        "SHAP": sorted(features, key=lambda feature: (-shap_scores[features.index(feature)], feature)),
        "Permutation": sorted(features, key=lambda feature: (-permutation_scores[features.index(feature)], feature)),
    }


def threshold_and_fold_f1(
    y: np.ndarray, probabilities: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    if np.isnan(probabilities).any():
        raise RuntimeError("An inner validation probability is missing.")
    scores = np.array([f1_score(y, probabilities >= value) for value in THRESHOLDS])
    winners = np.flatnonzero(scores == scores.max())
    best = min(winners, key=lambda index: (abs(THRESHOLDS[index] - 0.5), index))
    threshold = float(THRESHOLDS[best])
    fold_scores = [f1_score(y[validation], probabilities[validation] >= threshold) for _, validation in splits]
    return threshold, float(np.mean(fold_scores))


def select_on_training(
    x: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
    features: list[str], seed: int,
) -> tuple[dict, list[dict], list[dict]]:
    inner = grouped_splits(x, y, groups, INNER_FOLDS, seed)
    print("  Computing feature rankings within inner training folds", flush=True)
    rankings = [
        rank_features(x.iloc[train].reset_index(drop=True), y[train], groups[train], features, seed + 100 + fold)
        for fold, (train, _) in enumerate(inner)
    ]
    baseline = parameter_candidates()["CatBoost_full"][0]
    sizes = {}
    size_rows = []
    for method in ("SHAP", "Permutation"):
        print(f"  Selecting feature count: {method}", flush=True)
        for size in SIZES:
            oof = np.full(len(x), np.nan)
            for fold, (train, validation) in enumerate(inner):
                chosen = rankings[fold][method][:size]
                model = fitted_model("CatBoost_full", baseline, chosen, x.iloc[train], y[train], seed + 300 + fold)
                oof[validation] = predict(model, "CatBoost_full", chosen, x.iloc[validation])
            threshold, score = threshold_and_fold_f1(y, oof, inner)
            size_rows.append({"method": method, "size": size, "inner_f1": score, "threshold": threshold})
        sizes[method] = sorted(
            (row for row in size_rows if row["method"] == method),
            key=lambda row: (-row["inner_f1"], row["size"]),
        )[0]["size"]
    candidates = parameter_candidates()
    result_rows = []
    for pipeline in PIPELINES:
        print(f"  Tuning: {pipeline}", flush=True)
        selected_size = sizes["SHAP"] if pipeline == "CatBoost_SHAP" else sizes["Permutation"] if pipeline == "CatBoost_Permutation" else len(features)
        for candidate_index, params in enumerate(candidates[pipeline]):
            oof = np.full(len(x), np.nan)
            for fold, (train, validation) in enumerate(inner):
                method = "SHAP" if pipeline == "CatBoost_SHAP" else "Permutation" if pipeline == "CatBoost_Permutation" else None
                chosen = rankings[fold][method][:selected_size] if method else features
                model = fitted_model(pipeline, params, chosen, x.iloc[train], y[train], seed + 500 + fold)
                oof[validation] = predict(model, pipeline, chosen, x.iloc[validation])
            threshold, score = threshold_and_fold_f1(y, oof, inner)
            result_rows.append({
                "pipeline": pipeline, "size": selected_size, "candidate_index": candidate_index,
                "params": params, "threshold": threshold, "inner_f1": score,
            })
            if (candidate_index + 1) % 5 == 0:
                print(f"    {candidate_index + 1}/20 candidates", flush=True)
    best = sorted(result_rows, key=lambda row: (-row["inner_f1"], row["size"], row["pipeline"], row["candidate_index"]))[0]
    best_by_pipeline = [
        sorted(
            (row for row in result_rows if row["pipeline"] == pipeline),
            key=lambda row: (-row["inner_f1"], row["size"], row["candidate_index"]),
        )[0]
        for pipeline in PIPELINES
    ]
    return best, size_rows, best_by_pipeline


def outer_metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    prediction = (probabilities >= threshold).astype(int)
    return {
        "f1": float(f1_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "brier": float(brier_score_loss(y, probabilities)),
    }


def calibration_bins(y: np.ndarray, probabilities: np.ndarray, fold: int) -> list[dict]:
    bins = np.minimum(np.floor(probabilities * 10).astype(int), 9)
    result = []
    for bin_index in range(10):
        mask = bins == bin_index
        count = int(mask.sum())
        result.append({
            "outer_fold": fold,
            "bin": bin_index,
            "lower": bin_index / 10,
            "upper": (bin_index + 1) / 10,
            "count": count,
            "probability_sum": float(probabilities[mask].sum()),
            "observed_positive": int(y[mask].sum()),
            "mean_probability": float(probabilities[mask].mean()) if count else np.nan,
            "observed_rate": float(y[mask].mean()) if count else np.nan,
        })
    return result
