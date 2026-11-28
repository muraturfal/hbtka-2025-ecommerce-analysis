"""Audit the HBTKA input, questionnaire coverage, and household splits."""

import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.model_selection import StratifiedGroupKFold

from audit_routing import routing_audit
from paths import CANONICAL, RAW, WORK
from survey_fields import ECOMMERCE_BLOCK, HOUSEHOLD_FEATURES, MODEL_FEATURES, NUMERIC, TARGET


KEY = ["REFERANS_YIL", "BULTEN_NO"]
PERSON_KEY = [*KEY, "FERTNO"]
SOURCE_TARGET = "SON_KULLANIM_ETICARET"
PROXY = (
    "INT_FAAL_MALHIZ_BILGI",
    "INT_FAAL_MALHIZMET_SATIS",
    "INT_FAAL_BANKA_ISLEM",
)
NAME_ALIASES = {
    "FERT_INT_DGR_CIHAZ": "FERT_INT_DIGER_CIHAZ",
    "HANE_INTERNET_ERISIM_DURUMU": "HANE_INTERNET_ERISIM_DURUM",
}
COUNT_AND_ID = {*PERSON_KEY, "HANE_FAKTOR", "FERT_FAKTOR"}
SEED = 2025


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_inputs():
    features, ecommerce, hh_features = MODEL_FEATURES, ECOMMERCE_BLOCK, HOUSEHOLD_FEATURES
    people = pd.read_excel(RAW / "hbtka_2025_fert.xlsx").copy()
    households = pd.read_excel(RAW / "hbtka_2025_hh.xlsx").copy()
    if (len(people), len(households)) != (25_493, 11_924):
        raise ValueError("Unexpected sizes for the source workbooks.")
    if people[PERSON_KEY].isna().any().any() or households[KEY].isna().any().any():
        raise ValueError("Missing household or person key.")
    if people.duplicated(PERSON_KEY).any() or households.duplicated(KEY).any():
        raise ValueError("Nonunique household or person key.")
    if set(people[KEY[0]]) != {2025} or set(households[KEY[0]]) != {2025}:
        raise ValueError("Household grouping on BULTEN_NO assumes one reference year.")
    if set(people.columns) & set(hh_features):
        raise ValueError("Household fields unexpectedly duplicate individual columns.")

    merged = people.merge(
        households[KEY + hh_features], on=KEY, how="left", sort=False,
        validate="many_to_one", indicator=True,
    )
    unmatched = int(merged["_merge"].ne("both").sum())
    if len(merged) != len(people) or unmatched:
        raise ValueError(f"Invalid household merge, unmatched people: {unmatched}.")
    merged = merged.drop(columns="_merge")
    selected = merged.loc[merged["SON_KULLANIM_INTERNET"].eq(1)].reset_index(drop=True)
    if not selected["YAS"].between(16, 74).all():
        raise ValueError("Eligible internet users outside the stated age range.")
    target_codes = selected[SOURCE_TARGET]
    if target_codes.isna().any() or set(target_codes) != {1, 2, 3, 90}:
        raise ValueError("Unexpected source target codes.")
    expected = selected.copy()
    expected.insert(selected.columns.get_loc(SOURCE_TARGET), TARGET, target_codes.eq(1).astype("int8"))
    expected = expected.drop(columns=ecommerce)
    if selected.shape[1] != 168 or expected.shape != (22_502, 134):
        raise ValueError("Unexpected number of eligible records or linked variables.")
    current = expected[[*features, "BULTEN_NO", TARGET]].copy()
    if current[TARGET].value_counts().to_dict() != {0: 12_318, 1: 10_184}:
        raise ValueError("Unexpected numbers of positive and negative observations.")
    if current["BULTEN_NO"].nunique() != 11_037:
        raise ValueError("Unexpected number of eligible households.")
    if len(set(features)) != 78 or len(set(ecommerce)) != 35:
        raise ValueError("Predictor set or excluded block differs from the study specification.")
    if set(features) & ({*ecommerce, *COUNT_AND_ID, TARGET, "SON_KULLANIM_INTERNET"}):
        raise ValueError("Prohibited fields are present in the predictor list.")
    if current[features].isna().any().any():
        raise ValueError("Missing cells in the prespecified predictors.")
    return people, households, selected, current


def checked_splits(y, groups, n_splits, seed):
    folds = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(y, y, groups))
    validation_coverage = np.zeros(len(y), dtype=np.int64)
    for train, val in folds:
        if np.intersect1d(groups[train], groups[val]).size:
            raise ValueError("Household overlap between training and validation.")
        if set(y[train]) != {0, 1} or set(y[val]) != {0, 1}:
            raise ValueError("Both target classes must occur in each split.")
        validation_coverage[val] += 1
    if not (validation_coverage == 1).all():
        raise ValueError("The split does not cover every observation exactly once.")
    return folds


def fold_audit(y, groups):
    rows = []
    for k, (train, val) in enumerate(checked_splits(y, groups, 5, SEED), 1):
        row = {"outer_fold": k, "household_overlap": 0}
        for side, partition in (("train", train), ("validation", val)):
            row.update({
                f"n_{side}": len(partition),
                f"households_{side}": len(np.unique(groups[partition])),
                f"n_positive_{side}": int(y[partition].sum()),
                f"n_negative_{side}": int((y[partition] == 0).sum()),
                f"positive_share_{side}": float(y[partition].mean()),
            })
        rows.append(row)
        inner_seed = SEED + 1000 * k
        for j, (inner_train, _) in enumerate(checked_splits(y[train], groups[train], 3, inner_seed)):
            rank_training = train[inner_train]
            checked_splits(y[rank_training], groups[rank_training], 4, inner_seed + 100 + j)
        checked_splits(y[train], groups[train], 4, inner_seed + 900)
    folds = pd.DataFrame(rows)
    expected_sizes = [4500, 4501, 4501, 4500, 4500]
    expected_positives = [2036, 2037, 2038, 2036, 2037]
    expected_households = [2193, 2221, 2226, 2193, 2204]
    if (folds["n_validation"].tolist(), folds["n_positive_validation"].tolist(),
            folds["households_validation"].tolist()) != (expected_sizes, expected_positives, expected_households):
        raise ValueError("Validation partition counts differ from the study.")
    return folds


def codebook_rows(path):
    pages = {}
    reader = PdfReader(path, strict=True)
    for i in range(4, 14):
        lines = (reader.pages[i].extract_text(extraction_mode="layout") or "").splitlines()
        pages[i + 1] = lines
    return pages


def question_locations(pages, names):
    locations = {}
    for page, lines in pages.items():
        for line in lines:
            token = line.strip().split(maxsplit=1)
            if token and token[0] in names:
                locations.setdefault(token[0], []).append((page, " ".join(line.split())))
    return locations


def question_audit(sample, tr_pages, en_pages):
    features, ecommerce, hh_features = MODEL_FEATURES, ECOMMERCE_BLOCK, HOUSEHOLD_FEATURES
    names = set(sample.columns) | set(NAME_ALIASES.values())
    page_lines = "\n".join(line for lines in tr_pages.values() for line in lines)
    start = re.search(r"(?m)^[ \t]*E\s*-\s*Ticaret[ \t]*$", page_lines)
    end = re.search(r"(?m)^[ \t]*F\s*-\s*e\s*Beceriler[ \t]*$", page_lines)
    if not start or not end or start.end() >= end.start():
        raise ValueError("The e-commerce section boundaries were not found.")
    e_section = page_lines[start.end():end.start()]
    e_doc_codes = {
        line.strip().split()[0] for line in e_section.splitlines()
        if line.strip() and line.strip().split()[0] in sample.columns
    }
    tr = question_locations(tr_pages, names)
    en = question_locations(en_pages, names)
    rows = []
    for variable in sample.columns:
        source_code = NAME_ALIASES.get(variable, variable)
        selected = variable in features
        blank_count = int(sample[variable].isna().sum())
        if variable == SOURCE_TARGET:
            role = "target source (also in excluded E block)"
        elif selected:
            role = "predictor"
        elif variable in e_doc_codes:
            role = "excluded e-commerce block"
        elif variable in COUNT_AND_ID:
            role = "identifier or survey weight"
        elif variable == "SON_KULLANIM_INTERNET":
            role = "eligibility filter"
        elif blank_count:
            role = "not selected; observed blanks, routing to verify"
        else:
            role = "not selected; no blank in eligible sample"
        tr_matches = tr.get(variable) or tr.get(source_code, [])
        en_matches = en.get(variable) or en.get(source_code, [])
        rows.append({
            "variable": variable,
            "role": role,
            "file": "household" if variable in hh_features else "individual or common key",
            "model_type": ("numeric" if variable in NUMERIC else "categorical") if selected else "",
            "in_ecommerce_exclusion_list": variable in ecommerce,
            "in_TurkStat_ecommerce_section": variable in e_doc_codes,
            "observed_blanks": blank_count,
            "distinct_nonmissing_values": int(sample[variable].nunique()),
            "tr_document_pages": ", ".join(str(page) for page in sorted({p for p, _ in tr_matches})),
            "en_document_pages": ", ".join(str(page) for page in sorted({p for p, _ in en_matches})),
            "tr_record_line": " | ".join(line for _, line in tr_matches),
            "en_record_line": " | ".join(line for _, line in en_matches),
        })
    return (
        pd.DataFrame(rows),
        sorted(e_doc_codes - set(ecommerce)),
        sorted(set(ecommerce) - e_doc_codes),
    )


def main():
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    people, households, sample, current = load_inputs()
    folds = fold_audit(current[TARGET].to_numpy(), current["BULTEN_NO"].to_numpy())
    tr_pdf = RAW / "hhbt_.tr.pdf"
    en_pdf = RAW / "hhbt_en.pdf"
    audit, doc_only_e, list_only_e = question_audit(sample, codebook_rows(tr_pdf), codebook_rows(en_pdf))
    rows_in_e = audit.loc[audit["in_TurkStat_ecommerce_section"], "variable"]
    if doc_only_e or list_only_e or set(rows_in_e) != set(ECOMMERCE_BLOCK):
        raise ValueError("The guide and the excluded e-commerce block differ.")
    routing = routing_audit(sample, audit)
    hh_sizes = current.groupby("BULTEN_NO").size()
    size_distribution = hh_sizes.value_counts().sort_index().rename_axis("eligible_people_per_household")
    target_counts = sample[SOURCE_TARGET].value_counts().sort_index()
    feature_rows = audit[audit["role"].eq("predictor")]
    household_ids_in_people = people[KEY].drop_duplicates().shape[0]
    # Preserve the workbook round trip used to infer types in the model inputs.
    CANONICAL.parent.mkdir(parents=True, exist_ok=True)
    if CANONICAL.exists():
        pd.testing.assert_frame_equal(current, pd.read_excel(CANONICAL), check_dtype=False, check_exact=True)
    else:
        temporary = CANONICAL.with_name("analytic_sample.tmp.xlsx")
        current.to_excel(temporary, index=False)
        pd.testing.assert_frame_equal(current, pd.read_excel(temporary), check_dtype=False, check_exact=True)
        temporary.replace(CANONICAL)
    summary = {
        "raw_individual_rows": len(people),
        "raw_household_rows": len(households),
        "households_with_individual_records": household_ids_in_people,
        "unmatched_individual_rows": 0,
        "duplicate_household_keys": 0,
        "duplicate_person_keys": 0,
        "joined_fields": sample.shape[1],
        "analytic_individual_rows": len(current),
        "analytic_households": len(hh_sizes),
        "source_target_counts": {str(int(k)): int(v) for k, v in target_counts.items()},
        "model_positive_count": int(current[TARGET].sum()),
        "model_negative_count": int((current[TARGET] == 0).sum()),
        "model_predictors": len(feature_rows),
        "model_predictor_blanks": int(feature_rows["observed_blanks"].sum()),
        "household_mean_eligible_people": float(hh_sizes.mean()),
        "household_median_eligible_people": float(hh_sizes.median()),
        "household_min_eligible_people": int(hh_sizes.min()),
        "household_max_eligible_people": int(hh_sizes.max()),
        "outer_folds": len(folds),
        "inner_folds_per_outer_fold": 3,
        "household_overlap_all_checked_splits": 0,
        "other_fields_with_verified_applicability": len(routing),
        "questionnaire_codes_in_E_but_not_in_exclusion_list": doc_only_e,
        "exclusion_list_codes_without_exact_E_match": list_only_e,
        "predictors_in_E_by_exact_code": feature_rows.loc[
            feature_rows["in_TurkStat_ecommerce_section"], "variable"
        ].tolist(),
        "predictors_without_exact_or_documented_TR_locator": feature_rows.loc[
            feature_rows["tr_document_pages"].eq(""), "variable"
        ].tolist(),
        "predictors_without_exact_or_documented_EN_locator": feature_rows.loc[
            feature_rows["en_document_pages"].eq(""), "variable"
        ].tolist(),
        "input_sha256": {
            path.name: file_sha256(path)
            for path in (RAW / "hbtka_2025_fert.xlsx", RAW / "hbtka_2025_hh.xlsx", CANONICAL, tr_pdf, en_pdf)
        },
    }
    out = WORK / "denetim"
    out.mkdir(exist_ok=True)
    folds.to_csv(out / "outer_fold_audit.csv", index=False)
    audit.to_csv(out / "variable_inventory.csv", index=False, encoding="utf-8-sig")
    routing.to_csv(out / "applicability_checks.csv", index=False)
    size_distribution.rename("households").to_csv(out / "household_size_distribution.csv")
    (out / "input_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
