"""Local input and output directories for the analysis."""

import os
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("HBTKA_DATA_DIR", PACKAGE / "data")).expanduser().resolve()
WORK = Path(os.environ.get("HBTKA_OUTPUT_DIR", PACKAGE / "results")).expanduser().resolve()
CANONICAL = WORK / "private" / "analytic_sample.xlsx"
