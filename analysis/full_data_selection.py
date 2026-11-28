"""Select the descriptive SHAP model on the full analytical sample."""

from audit_inputs import file_sha256
from paths import CANONICAL, WORK
from proxy_sensitivity import PLAN, load_reference, protocol, write_json
from expanded_feature_selection import load_json


OUTPUT = WORK / "full_data_explanation"
SELECTION_SEED = 8025
RANKING_SEED = 8125
FIT_SEED = 8225


def main():
    core = load_reference()
    if load_json(PLAN) != protocol(core):
        raise ValueError("The analysis protocol or inputs have changed.")
    path = OUTPUT / "full_data_selection.json"
    input_digest = file_sha256(CANONICAL)
    if path.exists():
        if load_json(path)["data_sha256"] != input_digest:
            raise ValueError("The selection belongs to a different analytical sample.")
        return
    x, y, groups, features = core.load_data()
    selected, search, by_pipeline = core.select_on_training(x, y, groups, features, SELECTION_SEED)
    if selected["pipeline"] != "CatBoost_full" or selected["size"] != len(features):
        raise ValueError("The descriptive model selection differs from the reported analysis.")
    OUTPUT.mkdir(exist_ok=True)
    write_json(path, {
        "pipeline": selected["pipeline"],
        "selected_size": selected["size"],
        "features": features,
        "params": selected["params"],
        "threshold": selected["threshold"],
        "inner_f1_for_selection_only": selected["inner_f1"],
        "size_search": search,
        "best_by_pipeline": by_pipeline,
        "n_explained": len(x),
        "selection_seed": SELECTION_SEED,
        "ranking_seed_if_reduced_model_selected": RANKING_SEED,
        "fit_seed": FIT_SEED,
        "data_sha256": input_digest,
        "analysis_protocol_sha256": file_sha256(PLAN),
    })


if __name__ == "__main__":
    main()
