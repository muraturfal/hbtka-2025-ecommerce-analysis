"""Check questionnaire applicability for omitted fields with blank cells."""

import pandas as pd


def routing_audit(sample, inventory):
    simple = {
        "OKUMA_YAZMA": ("OKUL_BITEN", [1]),
        "CALISMAMA_NEDEN": ("CALISMA_DURUM", [3]),
        "ISTEKI_DURUM": ("CALISMA_DURUM", [1, 2]),
        "ISCO08": ("CALISMA_DURUM", [1, 2]),
        "DOGUM_YER_ULKE_KOD": ("DOGUM_YER", [2]),
        "UYRUK_ULKE_KOD": ("UYRUK", [2]),
        "CEP_SAHIP": ("KULLANIM_CEP", [1]),
        "INT_FAAL_SAGLIK_BILGI_ARM_F": ("INT_FAAL_SAGLIK_BILGI_ARM", [1]),
        "INT_FAAL_SAGLIK_BILGI_ARM_R": ("INT_FAAL_SAGLIK_BILGI_ARM", [1]),
        "INT_FAAL_MALHIZ_BILGI_GVNLK": ("INT_FAAL_MALHIZ_BILGI", [1]),
        "YAPAYZEKA_AMAC_OZEL": ("YAPAYZEKA_KULLAN", [1]),
        "YAPAYZEKA_AMAC_IS": ("YAPAYZEKA_KULLAN", [1]),
        "YAPAYZEKA_AMAC_EGT_FRML": ("YAPAYZEKA_KULLAN", [1]),
        "YAPAYZEKA_KULLANMAMA_NEDEN": ("YAPAYZEKA_KULLAN", [2]),
        "EKIMLIK_KAMU_HZMT": ("EKIMLIK_ERSM_OZEL_AMAC", [1]),
        "EKIMLIK_OZEL_HZMT": ("EKIMLIK_ERSM_OZEL_AMAC", [1]),
        "EKIMLIK_KLLNMM_SBP_HBR_DGL": ("EKIMLIK_ERSM_OZEL_AMAC", [2]),
        "EKIMLIK_KLLNMM_SBP_YOK": ("EKIMLIK_KLLNMM_SBP_HBR_DGL", [2]),
        "EYETENEK_YZLM_HZPRG_FORML": ("EYETENEK_YZLM_HZPRG_KULLNM", [1]),
        "EBECERI_ICERIK_KONTROL": ("EBECERI_ICERIK_SUPHE", [1]),
        "INT_HESAP_SIL": ("INT_HESAP_AC", [1]),
        "INT_HESAP_SIL_SORUN": ("INT_HESAP_SIL", [1]),
    }
    for column in sample:
        if column.startswith("EDEVLET_TALEP_HIC_") and column != "EDEVLET_TALEP_HIC_IHTIYACYOK":
            simple[column] = ("EDEVLET_TALEP_HIC_IHTIYACYOK", [2])
        if column.startswith("EKIMLIK_KLLNMM_SBP_") and column not in simple:
            simple[column] = ("EKIMLIK_KLLNMM_SBP_YOK", [2])
        if column.startswith("EBECERI_ICERIK_KONTROL_"):
            simple[column] = ("EBECERI_ICERIK_KONTROL", [1])
        if column.startswith("EBECERI_KNTRL_ETMEME_"):
            simple[column] = ("EBECERI_ICERIK_KONTROL", [2])
    c1 = ["EDEVLET_KSL_BILGI_ERISME", "EDEVLET_KAMU_BILGI_ERISME", "EDEVLET_BILGI_EDINME"]
    c2_5 = ["EDEVLET_FORM_INDIRME", "EDEVLET_RANDEVU_REZRVSYN", "EDEVLET_HESAP_BLG_ALMA", "EDEVLET_KSL_VERGI_ONAY"]
    c6 = ["EDEVLET_TALEP_BELGE_SRTFKA", "EDEVLET_TALEP_YARDIM_HAK", "EDEVLET_TALEP_DIGER"]
    c8 = [c for c in sample if c.startswith("EDEVLET_SORUN_") and c != "EDEVLET_SORUN_HIC"]
    complex_rules = {
        "EDEVLET_HICBIRI": ("No to each of C1.1–C1.3", sample[c1].eq(2).all(axis=1)),
        "EDEVLET_TALEP_HIC_IHTIYACYOK": ("No to each C6 request", sample[c6].eq(2).all(axis=1)),
        "EDEVLET_SORUN_HIC": ("No to C8.1–C8.6", sample[c8].eq(2).all(axis=1)),
    }
    any_activity = sample[c1 + c2_5 + c6].eq(1).any(axis=1)
    for column in c8:
        complex_rules[column] = ("At least one e-government activity in C1.1–C6.3", any_activity)
    omitted = inventory.loc[
        inventory["observed_blanks"].gt(0)
        & ~inventory["in_TurkStat_ecommerce_section"]
        & inventory["role"].ne("predictor"), "variable"
    ]
    if len(omitted) != 47:
        raise ValueError("Expected 47 omitted fields outside module E with observed blanks.")
    rows = []
    for column in omitted:
        if column in complex_rules:
            rule, eligible = complex_rules[column]
        elif column in simple:
            parent, levels = simple[column]
            rule = f"{parent} in {levels}"
            eligible = sample[parent].isin(levels)
        else:
            raise ValueError(f"No applicability rule recorded for {column}.")
        observed = sample[column].notna()
        disagreements = int((observed != eligible).sum())
        if disagreements:
            raise ValueError(f"Observed applicability differs for {column}: {disagreements} records.")
        rows.append({"variable": column, "rule": rule, "observed_blanks": int((~observed).sum()),
                     "disagreements": disagreements})
    return pd.DataFrame(rows)
