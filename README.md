# Tesla (TSLA): Stock Returns, Financial Econometrics & Volatility Forecasting

**Research area:** Quantitative Finance · Financial Econometrics · Time-Series Analysis  
**Tools:** Python · pandas · NumPy · statsmodels · ARCH · Matplotlib · Jupyter  
**Historical sample:** 29 June 2010 – 16 October 2020

## Project overview

This project studies Tesla's historical equity returns and conditional volatility through a reproducible Python research workflow. It combines monthly return analysis, a daily Fama–French three-factor benchmark, econometric diagnostics, GARCH-family estimation and chronological out-of-sample forecast evaluation.

The work is structured around three questions:

1. Is previous-month realised volatility statistically associated with subsequent monthly TSLA returns?
2. How are TSLA daily excess returns associated with the market, size and value factors?
3. Do GARCH-family forecasts outperform a simple rolling-variance benchmark under more than one loss function?

The project is an academic research exercise. It is not an investment recommendation, trading strategy or current-market forecast.

## Research highlights

- **Monthly OLS:** 123 observations; lagged-volatility coefficient 0.3501, HAC p-value 0.2248 and R² 0.017. The coefficient is not statistically significant at the 5% level in this specification.
- **Fama–French three-factor model:** 2,594 daily observations and in-sample R² of 0.2012. This is an explanatory benchmark, not a causal result.
- **Volatility models:** GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1) estimated with Student-t innovations and compared using AIC/BIC.
- **Forecast evaluation:** one-step-ahead forecasts assessed using MSE and QLIKE against squared daily returns as a noisy variance proxy. A 21-day rolling-variance benchmark is included in the updated pipeline.

The regenerated OOS comparison includes the 21-day rolling-variance benchmark. Across 453 test observations, GJR-GARCH has the lowest MSE (2,682.36), while GARCH has the lowest QLIKE (3.9652). All three GARCH-family specifications outperform the rolling benchmark on both metrics in this sample.

## Methods

### 1. Data preparation and monthly measures

Daily simple returns are calculated from adjusted closing prices. Monthly returns use month-end adjusted prices. Monthly realised volatility is the within-month standard deviation of daily returns scaled by √21:

\[
RV_t = \sigma(r_{d,t})\sqrt{21}
\]

The primary monthly regression uses previous-month realised volatility as the explanatory variable.

### 2. OLS and robust inference

The primary model is:

\[
R_t = \alpha + \beta RV_{t-1} + \varepsilon_t
\]

HAC standard errors use three lags. The daily Fama–French three-factor model uses five-lag HAC standard errors. The pipeline reports coefficient estimates, robust standard errors, p-values and 95% confidence intervals. It also exports Cook's distance/leverage diagnostics and a leave-one-month-out sensitivity table for the primary monthly OLS model.

Diagnostics include Breusch–Pagan, Breusch–Godfrey, Jarque–Bera, Durbin–Watson and Ramsey RESET tests. VIF is calculated for the factor regressors. Monthly OLS influence statistics, including Cook's distance, are exported for review; influential observations are flagged for investigation, not automatically removed.

### 3. Conditional-volatility models

The baseline GARCH(1,1) model uses Student-t innovations. Normal and Student-t innovation distributions are compared using in-sample AIC/BIC. The model comparison also includes GJR-GARCH(1,1) and EGARCH(1,1).

Residual assessment includes standardised-residual and squared-residual Ljung–Box tests, ARCH-LM, a residual time-series plot and a Student-t Q-Q plot.

### 4. Out-of-sample forecast evaluation

The training sample ends on 31 December 2018. The remaining observations form the test period. GARCH-family parameters are estimated on the training sample and held fixed, while one-step-ahead conditional variance forecasts update as new returns become available.

The updated pipeline also includes a **21-day rolling sample-variance benchmark**. Its forecast for date *t* uses only returns observed through *t − 1*, avoiding look-ahead leakage.

Forecasts are evaluated with:

- **MSE:** penalises squared forecast errors.
- **QLIKE:** a variance-oriented loss function that provides a complementary ranking.

Squared daily returns are used as a proxy for realised variance. They are not equivalent to intraday realised variance. Model rankings can differ by loss function, so no single metric should be treated as definitive.

## Selected historical findings

The following results are from the regenerated pipeline, including the rolling-variance benchmark and OLS influence/sensitivity diagnostics.

### Monthly OLS

| Metric | Result |
|---|---:|
| Observations | 123 |
| Lagged-volatility coefficient | 0.3501 |
| HAC p-value | 0.2248 |
| R² | 0.017 |

### Fama–French three-factor model

| Metric | Result |
|---|---:|
| Observations | 2,594 |
| R² | 0.2012 |

### Original GARCH-family comparison

| Model | AIC | BIC |
|---|---:|---:|
| EGARCH(1,1) | 13,106.00 | 13,141.17 |
| GARCH(1,1) | 13,111.86 | 13,141.17 |
| GJR-GARCH(1,1) | 13,113.29 | 13,148.46 |

EGARCH had the lowest in-sample AIC in the original run. The estimated asymmetry terms for EGARCH and GJR-GARCH were not statistically significant at 5%.

### Updated out-of-sample comparison

| Model | MSE | QLIKE |
|---|---:|---:|
| GARCH(1,1) | 2,694.25 | **3.9652** |
| GJR-GARCH(1,1) | **2,682.36** | 3.9984 |
| EGARCH(1,1) | 2,688.80 | 4.0107 |

These results illustrate that the model with the lowest MSE need not have the lowest QLIKE. All three GARCH-family models outperform the rolling benchmark on both reported loss functions in this evaluation sample.

## Research and portfolio documents

For readers who want a concise academic account or a portfolio-ready overview, see:

- [Academic research brief](docs/academic-research-brief.md) — research question, methods, historical findings, interpretation and limitations.
- [Portfolio case study](docs/portfolio-case-study.md) — concise presentation of the problem, analytical workflow, selected findings and skills demonstrated.
- [Reproducibility guide](docs/reproducibility-guide.md) — environment setup, execution order, expected artifacts, notebook use and validation.

## Recommended reading order

1. Start with this README for the project overview and headline findings.
2. Read the [academic research brief](docs/academic-research-brief.md) for the research narrative.
3. Review the [methodology](docs/econometric-methodology.md) and [research notes](docs/research-notes.md) for technical detail.
4. Follow the [reproducibility guide](docs/reproducibility-guide.md) to run the project locally.

## Repository structure

```text
tsla-stock-returns-volatility-research/
├── data/                       # Historical input datasets
├── docs/
│   ├── econometric-methodology.md
│   ├── portfolio-summary.md
│   └── research-notes.md
├── notebooks/
│   ├── TSLA_Stock_Analysis.ipynb
│   └── 02_Econometric_Diagnostics_GARCH.ipynb
├── outputs/
│   ├── figures/
│   └── tables/
├── src/
│   ├── analysis.py
│   ├── diagnostics.py
│   └── volatility.py
├── tests/
│   ├── test_analysis.py
│   └── test_econometric_upgrade.py
├── requirements.txt
└── README.md
```

## Key visual outputs

The pipeline writes figures to `outputs/figures/`, including:

- `tsla_adjusted_price.png` — historical adjusted price.
- `monthly_volatility.png` — monthly realised volatility.
- `garch_standardized_residuals.png` and `garch_student_t_qq_plot.png` — residual diagnostics.
- `oos_volatility_forecast_comparison.png` — smoothed out-of-sample variance comparison.

Tables and machine-readable summaries are saved to `outputs/tables/`, including regression coefficients with confidence intervals, OLS influence diagnostics, GARCH comparisons, forecast metrics and the research summary.

## Reproducibility

Use Python 3.12 and create an isolated environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the full pipeline from the repository root:

```powershell
python src/analysis.py
```

Run the automated tests:

```powershell
python -m unittest discover -s tests -v
```

The pipeline regenerates the analysis tables and figures. The diagnostics/GARCH notebook is designed to inspect those generated outputs; run the pipeline first.

## Limitations and research integrity

- The sample ends on 16 October 2020 and does not describe current TSLA market behaviour.
- The monthly regression contains 123 observations and may be sensitive to influential months.
- HAC standard errors do not solve omitted-variable bias, non-stationarity or incorrect data units.
- The regressions are observational and do not establish causality.
- Squared daily returns are a noisy proxy for realised variance.
- The rolling benchmark and GARCH forecasts use historical information only; forecast performance remains specific to this sample and evaluation design.
- In-sample AIC/BIC is not a substitute for out-of-sample validation.
- Data provenance, third-party attribution and redistribution permissions must be confirmed separately before public redistribution of raw data.

## Skills demonstrated

Financial data engineering · Time-series analysis · OLS and HAC inference · Fama–French factor modelling · Econometric diagnostics · Influence analysis · GARCH-family estimation · Volatility forecasting · MSE and QLIKE evaluation · Automated testing · Reproducible research · Git/GitHub.
