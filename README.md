# Analysis code for the 2025 HBTKA e-commerce study

This package accompanies the revised manuscript *Classification of e-commerce use in Türkiye with machine learning: a study of individual, digital, and household characteristics*.

## Setup

Use Python 3.13.9. From the extracted directory, create a virtual environment with `python -m venv .venv` and install the dependencies using the environment's Python.

| System | Installation command |
| --- | --- |
| macOS or Linux | `.venv/bin/python -m pip install -r requirements.txt` |
| Windows | `.venv\Scripts\python.exe -m pip install -r requirements.txt` |

## Survey inputs

Obtain the 2025 ICT Usage Survey in Households and by Individuals microdata directly from [TurkStat](https://takvim.tuik.gov.tr/Kurumsal/Mikro_Veri). Store the authorised source files in a local input directory and keep the workbook rows in their supplied order.

| File | Contents |
| --- | --- |
| `hbtka_2025_fert.xlsx` | Individual-level workbook |
| `hbtka_2025_hh.xlsx` | Household-level workbook |
| `hhbt_.tr.pdf` | Turkish microdata guide |
| `hhbt_en.pdf` | English microdata guide |

The package ships with source code and variable names. `analysis/survey_fields.py` lists the 78 predictors, the 35 fields in the e-commerce module, and the eight linked household fields. The data preparation stage reconstructs the target and the analytical sample from the source workbooks.

## Run the analysis

The publication figures were rendered in Arial. Install Arial to reproduce their typography.

Substitute your local input and results paths. Use the virtual environment's Python executable in place of `python` if the environment is inactive.

```text
python run_analysis.py --data-dir "/path/to/turkstat-inputs" --output-dir "/path/to/local-results"
```

The full run starts in an empty output directory. It fits the nested models for five outer folds across multiple predictor sets and can take several hours. The outer split seed is 2025. Inner folds use 2025 plus 1,000 times the outer fold number. The ordered model candidates are generated in `analysis/modeling.py` and recorded in the run protocol.

Run an individual stage by adding `--stage` and its name. Start with `prepare`, then run the stages below in order using the same input and output directories. Each stage reads the earlier outputs it needs. The proxy, expanded feature selection, and permutation stages retain verified fold checkpoints in the output directory.

| Stage | Outputs used in the manuscript |
| --- | --- |
| `prepare` | Sample and class counts (Table 1), household linkage, fold counts, variable inventory, and questionnaire applicability checks in `denetim/` |
| `proxy` | Five-fold nested performance and fold-level SHAP rankings by predictor set in `proxy_results/`. The 5–30 grid is held constant across predictor sets for Table 4. |
| `references` | Majority and reduced logistic baselines in `reference_results/`. The one-variable logistic baseline is generated in `proxy`. Conditional household-bootstrap intervals are saved in `analysis_intervals/` and `reference_intervals/`. |
| `feature_selection` | Separate SHAP and permutation analyses for 5, 10, 15, 20, 30, 40, 50, and 60 predictors, including the one-standard-error check and stability summaries in `feature_selection_expanded/` |
| `diagnostics` | Expanded-grid scores (Tables 2, 3 and 5), including average precision and trapezoidal PR-AUC, two-sided corrected paired comparisons, calibration, and threshold diagnostics. Fig 1 and Fig 4 are written to `outer_fold_diagnostics/`. |
| `permutation` | Comparisons of 3 and 30 permutations and alternate ranking thresholds in `permutation_threshold_audit/` |
| `shap` | Full-sample model selection in `full_data_explanation/`. Fold-level rank comparisons, category summaries (S1 Table), and Fig 2, Fig 3 and Fig 5 are written to `shap_explanation_audit/`. |

The diagnostics report `average_precision` and `pr_auc` separately in the fold-level and summary CSV files. The PR-AUC column uses trapezoidal integration of the precision–recall curve in each outer fold. The corrected comparison CSV reports the t statistic, degrees of freedom, two-sided p-value, and Holm-adjusted p-value for each contrast.

Keep the results directory local. It contains an analytical workbook and row-level validation predictions under `private/`. Those files are used to calculate the reported aggregates and remain subject to TurkStat's data-use terms.

## License

The code and documentation are available under the [MIT License](LICENSE).
