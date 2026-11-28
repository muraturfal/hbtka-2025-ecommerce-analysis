"""Reproduce the 2025 HBTKA analyses with authorised survey workbooks."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SCENARIOS = (
    "all", "without_search", "without_search_and_selling",
    "without_search_selling_and_banking", "search_only",
)
STAGES = {
    "prepare": [("audit_inputs",)],
    "proxy": [
        ("proxy_sensitivity", "lock"),
        *(("proxy_sensitivity", "run", "--scenario", name) for name in SCENARIOS),
        ("proxy_sensitivity", "summarize"),
    ],
    "references": [("reference_models", "lock"), ("reference_models", "run"),
                   ("household_bootstrap",), ("household_bootstrap", "--reference-only")],
    "feature_selection": [
        ("expanded_feature_selection", "lock"), ("expanded_feature_selection", "run"),
        ("verify_expanded_feature_selection",),
    ],
    "diagnostics": [
        ("outer_fold_diagnostics",), ("paired_pipeline_comparisons",),
        ("plot_outer_fold_diagnostics",),
    ],
    "permutation": [
        ("permutation_threshold_audit", "lock"), ("permutation_threshold_audit", "run"),
        ("permutation_threshold_audit", "summarize"),
    ],
    "shap": [("full_data_selection",), ("shap_explanation_audit",)],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with the TurkStat workbooks and guides.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local directory for analysis outputs.")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all", help="Run all stages or one stage.")
    args = parser.parse_args()
    data = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    inputs = ("hbtka_2025_fert.xlsx", "hbtka_2025_hh.xlsx", "hhbt_.tr.pdf", "hhbt_en.pdf")
    missing = [name for name in inputs if not (data / name).is_file()]
    if missing:
        parser.error("Missing TurkStat inputs: " + ", ".join(missing))
    if output.is_relative_to(data) or data.is_relative_to(output):
        parser.error("Use separate directories for the source files and analysis outputs.")
    if args.stage == "all" and output.exists() and any(output.iterdir()):
        parser.error("The full run requires an empty output directory. Run individual unfinished stages to continue.")
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HBTKA_DATA_DIR=str(data), HBTKA_OUTPUT_DIR=str(output), PYTHONDONTWRITEBYTECODE="1")
    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        print(f"Stage: {stage}", flush=True)
        for module, *arguments in STAGES[stage]:
            subprocess.run([sys.executable, str(ROOT / "analysis" / f"{module}.py"), *arguments],
                           env=env, check=True)


if __name__ == "__main__":
    main()
