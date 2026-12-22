# Reproducibility Guide

This guide explains how to recreate the TSLA analysis from the repository root and how to inspect the generated research artifacts.

## 1. Environment

- Python 3.12
- Git
- A virtual environment is recommended
- Jupyter Notebook or JupyterLab for notebook inspection

Create and activate an environment on Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Check required input data

The full pipeline expects these files:

- `data/tsla_prc.csv`
- `data/ff_daily.csv`

The TSLA file must include `Date` and `Adj Close`. The factor file must include `Date`, `mkt-rf`, `smb`, `hml` and `rf`.

Before running the analysis, confirm that the data files are present:

```powershell
Test-Path data/tsla_prc.csv
Test-Path data/ff_daily.csv
```

If either file is absent, do not substitute an unrelated dataset. Obtain the correct source data and record the provider, dataset/version, retrieval date, units, licence and attribution in the data documentation before proceeding.

## 3. Run the analysis pipeline

From the repository root:

```powershell
python src/analysis.py
```

The pipeline regenerates tables under `outputs/tables/` and figures under `outputs/figures/`. It includes data preparation, OLS and Fama–French estimation, diagnostics, GARCH-family comparisons, forecast evaluation and monthly influence/sensitivity outputs.

## 4. Run automated tests

```powershell
python -m unittest discover -s tests -v
```

The test suite checks selected data transformations, model functions and research artifact contracts. GitHub Actions additionally compiles `src/` and `tests/` and validates the diagnostics notebook structure and committed outputs.

A passing test suite is not the same as independently verifying data provenance or reproducing every reported empirical result from source data. For a clean reproduction, run the pipeline in a fresh environment with the documented input files, then inspect the regenerated outputs.

## 5. Open the notebooks

Start Jupyter from the repository root:

```powershell
python -m jupyter lab
```

Recommended order:

1. `notebooks/TSLA_Stock_Analysis.ipynb` — initial data exploration, descriptive analysis, monthly OLS and Fama–French benchmark. It reads the input CSV files and estimates the models in notebook cells.
2. Run `python src/analysis.py` before opening `notebooks/02_Econometric_Diagnostics_GARCH.ipynb`. The second notebook reads the generated tables and figures; it is an inspection and interpretation notebook, not a replacement for the pipeline.

For the second notebook, execute cells from top to bottom after the pipeline has completed. It locates the repository root by searching parent directories for the expected project files.

## 6. Key outputs

| Artifact | Purpose |
|---|---|
| `outputs/tables/research_summary.json` | Machine-readable summary of sample, model and forecast results |
| `outputs/tables/regression_coefficients.csv` | OLS and factor-model coefficients, HAC inference and confidence intervals |
| `outputs/tables/monthly_ols_influence_diagnostics.csv` | Monthly OLS influence statistics |
| `outputs/tables/monthly_ols_leave_one_out.csv` | Leave-one-month-out sensitivity results |
| `outputs/tables/volatility_model_comparison.csv` | In-sample GARCH-family comparison |
| `outputs/tables/oos_forecast_comparison.csv` | MSE and QLIKE forecast comparison |
| `outputs/tables/oos_volatility_forecasts.csv` | Date-aligned out-of-sample forecasts |
| `outputs/figures/` | Charts and residual diagnostics |

## 7. Reproduction checklist

- [ ] Use Python 3.12 and install the pinned requirements.
- [ ] Confirm both required input files are present.
- [ ] Record the source, version, retrieval date, units and licence for each input.
- [ ] Run `python src/analysis.py` from the repository root.
- [ ] Run `python -m unittest discover -s tests -v`.
- [ ] Execute Notebook 01 from top to bottom.
- [ ] Run the pipeline before executing Notebook 02.
- [ ] Compare regenerated tables with the documented sample counts and results.
- [ ] Record any differences caused by source-data revisions or environment changes.

## 8. Known boundaries

- The documented historical sample ends on 16 October 2020.
- Notebook 02 reads generated pipeline outputs and should not be described as a standalone end-to-end pipeline.
- The current automated tests validate selected code behaviour and artifact structure; they do not establish data licensing or independently verify the source-data history.
- Any coursework-derived code, datasets or figures should be attributed according to the applicable academic rules.
