"""Verify the SHAP explanations and export survey-labelled figures and summaries."""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_inputs import file_sha256
from paths import CANONICAL, WORK
from expanded_feature_selection import load_json, load_reference, verified_reference
from proxy_sensitivity import OUTPUT as PROXY_OUTPUT
from proxy_sensitivity import PLAN, protocol, write_json
from plot_outer_fold_diagnostics import BLUE, FIGURE_STYLE, GRAY, grid, save_tiff
from full_data_selection import OUTPUT as FULL, FIT_SEED


OUTPUT = WORK / "shap_explanation_audit"
PLOT_SEED = 2025
MAX_POINTS = 5000
AGE = "YAS"
BINARY = {
    "INT_FAAL_MALHIZ_BILGI", "INT_FAAL_BANKA_ISLEM", "INT_FAAL_EPOSTA", "EDEVLET_RANDEVU_REZRVSYN",
    "KULLAN_INSTAGRAM", "YAPAYZEKA_KULLAN", "INT_FAAL_MALHIZMET_SATIS", "KULLAN_TWITTER", "FERT_INT_DIZUSTU",
}
TYPES = {
    "Individual characteristics": {"YAS", "OKUL_BITEN", "CINSIYET", "CALISMA_DURUM"},
    "Digital activities or device use": BINARY,
    "Household characteristics": {"hane_aylik_gelir_grp_5", "IBBS_1"},
}
LABELS = {
    "INT_FAAL_MALHIZ_BILGI": "Product or service information search",
    "YAS": "Age",
    "OKUL_BITEN": "Education level",
    "INT_FAAL_BANKA_ISLEM": "Internet banking",
    "CINSIYET": "Sex",
    "INT_FAAL_EPOSTA": "Email use",
    "EDEVLET_RANDEVU_REZRVSYN": "E-government appointments",
    "KULLAN_INSTAGRAM": "Instagram use",
    "hane_aylik_gelir_grp_5": "Household income group",
    "YAPAYZEKA_KULLAN": "Generative AI use",
    "INT_FAAL_MALHIZMET_SATIS": "Online sale of goods or services",
    "KULLAN_TWITTER": "X (Twitter) use",
    "FERT_INT_DIZUSTU": "Internet use on a laptop",
    "IBBS_1": "NUTS-1 region",
    "CALISMA_DURUM": "Employment status",
}
LEVELS = {
    "CINSIYET": {"1": "Male", "2": "Female"},
    "OKUL_BITEN": {
        "1": "No completed schooling", "2": "Primary school", "3": "Secondary or vocational secondary school",
        "4": "High school or vocational high school", "511": "Two- or three-year college",
        "512": "Four-year college or faculty", "52": "Master’s level or equivalent", "53": "Doctoral level or equivalent",
    },
    "CALISMA_DURUM": {"1": "Worked", "2": "Did not work but retained a job attachment", "3": "Did not work"},
    "IBBS_1": {
        "TR1": "Istanbul", "TR2": "West Marmara", "TR3": "Aegean", "TR4": "East Marmara",
        "TR5": "West Anatolia", "TR6": "Mediterranean", "TR7": "Central Anatolia", "TR8": "West Black Sea",
        "TR9": "East Black Sea", "TRA": "Northeast Anatolia", "TRB": "Central East Anatolia", "TRC": "Southeast Anatolia",
    },
}


def load_full(core, x, y, features):
    record = load_json(FULL / "full_data_selection.json")
    if (record["pipeline"] != "CatBoost_full" or record["features"] != features
            or record["n_explained"] != len(x) or record["data_sha256"] != file_sha256(CANONICAL)
            or record["analysis_protocol_sha256"] != file_sha256(PLAN)):
        raise ValueError("The full-data explanation differs from the recorded specification.")
    model = core.fitted_model("CatBoost_full", record["params"], features, x, y, FIT_SEED)
    categories = [f for f in features if f not in core.NUMERIC]
    pool = core.Pool(core.prepared_cat(x, features), cat_features=categories)
    matrix = model.get_feature_importance(pool, type="ShapValues", thread_count=2)
    margin = model.predict(pool, prediction_type="RawFormulaVal")
    if matrix.shape != (len(x), len(features) + 1) or not np.isfinite(matrix).all():
        raise ValueError("Invalid SHAP matrix.")
    np.testing.assert_allclose(matrix.sum(axis=1), margin, rtol=0, atol=1e-10)
    contributions = pd.DataFrame(matrix[:, :-1], columns=features)
    rank = (
        contributions.abs().mean().rename("mean_absolute_shap").rename_axis("feature").reset_index()
        .sort_values(["mean_absolute_shap", "feature"], ascending=[False, True]).set_index("feature")
    )
    return rank, contributions


def compare_ranks(core, x, y, groups, features, rank):
    folded = []
    for fold, (_, validation) in enumerate(core.grouped_splits(x, y, groups, core.OUTER_FOLDS, core.SEED), 1):
        verified_reference(core, fold, y, validation, features)
        values = pd.Series(load_json(PROXY_OUTPUT / "all" / f"fold_{fold}.json")["mean_absolute_shap"])
        if set(values.index) != set(features):
            raise ValueError(f"Unexpected SHAP features in fold {fold}.")
        folded.append(values.loc[features].rename(f"fold_{fold}"))
    values = pd.concat(folded, axis=1)
    ranks = values.rank(ascending=False, method="average")
    pair_scores = [
        {"fold_a": a, "fold_b": b, "spearman": ranks[a].corr(ranks[b])}
        for a, b in combinations(ranks.columns, 2)
    ]
    result = pd.DataFrame({
        "full_rank": rank["mean_absolute_shap"].rank(ascending=False, method="first").astype(int),
        "full_mean_absolute_shap": rank["mean_absolute_shap"],
        "outer_rank_min": ranks.min(axis=1), "outer_rank_max": ranks.max(axis=1),
        "folds_in_top_5": (ranks <= 5).sum(axis=1), "folds_in_top_10": (ranks <= 10).sum(axis=1),
    }).join(ranks.add_suffix("_rank")).join(values.add_suffix("_mean_absolute_shap")).sort_values("full_rank")
    return result.rename_axis("feature").reset_index(), pd.DataFrame(pair_scores)


def category_summary(x, values):
    rows = []
    for variable, levels in LEVELS.items():
        codes = x[variable].astype(str)
        if set(codes) != set(levels):
            raise ValueError(f"Unexpected category codes for {variable}: {set(codes)}.")
        for code, label in levels.items():
            series = values.loc[codes == code, variable]
            rows.append({
                "variable": LABELS[variable], "variable_code": variable, "category_code": code, "category": label,
                "n": len(series), "mean_signed_shap_log_odds": series.mean(),
                "median_signed_shap_log_odds": series.median(), "q1": series.quantile(.25), "q3": series.quantile(.75),
            })
    return pd.DataFrame(rows)


def density_offsets(values):
    if np.ptp(values) < 1e-12:
        return np.zeros(len(values))
    bins = np.minimum(np.searchsorted(np.linspace(values.min(), values.max(), 81)[1:], values, side="left"), 79)
    counts = np.bincount(bins, minlength=80)
    offsets = np.zeros(len(values))
    for bucket in np.flatnonzero(counts > 1):
        indices = np.flatnonzero(bins == bucket)
        spread = .32 * len(indices) / counts.max()
        offsets[indices] = np.linspace(-spread, spread, len(indices))
    return offsets


def plots(x, values, fields, rank, age_frame):
    if set(fields) != set(LABELS) or set().union(*TYPES.values()) != set(fields):
        raise ValueError("The reproduced top 15 features differ from the figure labels.")
    ordered = fields[::-1]
    fig, axis = plt.subplots(figsize=(7.45, 5.1), layout="constrained")
    for (label, group), color in zip(TYPES.items(), (BLUE, "#21836f", "#795590"), strict=True):
        features = [f for f in ordered if f in group]
        axis.barh([ordered.index(f) for f in features], rank.loc[features, "mean_absolute_shap"], color=color, label=label)
    axis.set(yticks=range(len(ordered)), yticklabels=[LABELS[f] for f in ordered], xlabel="Mean absolute SHAP value (log-odds)")
    axis.grid(axis="x", alpha=.22)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    save_tiff(fig, OUTPUT / "Fig2.tif")

    fig, axis = plt.subplots(figsize=(7.45, 5.25), layout="constrained")
    rng = np.random.default_rng(PLOT_SEED)
    for pos, f in enumerate(ordered):
        index = rng.choice(len(x), size=min(MAX_POINTS, len(x)), replace=False)
        sample = values[f].iloc[index].to_numpy()
        color = "#6b6b6b"
        if f in BINARY:
            if set(x[f]) != {1, 2}:
                raise ValueError(f"Unexpected Yes/No codes for {f}.")
            color = np.where(x[f].iloc[index].to_numpy() == 1, "#b5212e", "#2166ac")
        axis.scatter(sample, pos + density_offsets(sample), c=color, s=6, alpha=.44, linewidths=0)
    axis.axvline(0, color=GRAY, linewidth=.8, linestyle="--")
    axis.set(yticks=range(len(ordered)), yticklabels=[LABELS[f] for f in ordered], xlabel="Signed SHAP value (log-odds)")
    axis.grid(axis="x", alpha=.21)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    legend = [
        plt.Line2D([], [], color=c, linestyle="none", marker="o", label=label, markersize=5)
        for c, label in (("#2166ac", "No"), ("#b5212e", "Yes"), ("#6b6b6b", "Other predictors"))
    ]
    axis.legend(handles=legend, frameon=False, loc="lower right", title="Survey response", fontsize=9)
    save_tiff(fig, OUTPUT / "Fig3.tif")

    fig, axis = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
    axis.axhline(0, color=GRAY, linewidth=.8, linestyle="--")
    axis.fill_between(age_frame["age"], age_frame["q1"], age_frame["q3"], color=BLUE, alpha=.19, label="25th–75th percentile")
    axis.plot(age_frame["age"], age_frame["median"], color=BLUE, linewidth=1.7, label="Median")
    axis.set(xlabel="Age (completed years)", ylabel="Signed SHAP value (log-odds)", xlim=(16, 74))
    axis.set_xticks([16, 20, 30, 40, 50, 60, 70, 74])
    axis.legend(frameon=False, loc="upper right")
    grid(axis)
    save_tiff(fig, OUTPUT / "Fig5.tif")


def main():
    core = load_reference()
    if load_json(PLAN) != protocol(core):
        raise ValueError("The verified proxy-analysis protocol or input differs.")
    x, y, groups, features = core.load_data()
    rank, values = load_full(core, x, y, features)
    ranks, pairs = compare_ranks(core, x, y, groups, features, rank)
    categories = category_summary(x, values)
    age = pd.DataFrame({"age": x[AGE], "shap": values[AGE]}).groupby("age", sort=True)["shap"]
    age_data = age.agg(n="size", median="median", q1=lambda s: s.quantile(.25), q3=lambda s: s.quantile(.75)).reset_index()
    OUTPUT.mkdir(exist_ok=True)
    rank.to_csv(OUTPUT / "full_data_mean_absolute_shap.csv")
    categories.to_csv(OUTPUT / "category_summaries.csv", index=False)
    ranks.to_csv(OUTPUT / "outer_shap_ranks.csv", index=False)
    pairs.to_csv(OUTPUT / "outer_shap_rank_correlations.csv", index=False)
    age_data.to_csv(OUTPUT / "age_shap_summary.csv", index=False)
    with plt.rc_context(FIGURE_STYLE):
        plots(x, values, rank.head(15).index.tolist(), rank, age_data)
    write_json(OUTPUT / "manifest.json", {
        "code_sha256": file_sha256(Path(__file__)), "proxy_protocol_sha256": file_sha256(PLAN),
        "full_model_sha256": file_sha256(FULL / "full_data_selection.json"),
        "outer_shap_pairwise_spearman_mean": float(pairs["spearman"].mean()),
        "outer_shap_pairwise_spearman_min": float(pairs["spearman"].min()),
        "outer_shap_pairwise_spearman_max": float(pairs["spearman"].max()),
        "sample": len(x),
    })
    print(ranks[["feature", "full_rank", "outer_rank_min", "outer_rank_max", "folds_in_top_5"]].head(10).to_string(index=False))
    print(categories[categories["variable_code"] == "CINSIYET"].to_string(index=False))


if __name__ == "__main__":
    main()
