# Tesla (TSLA): Stock Returns, Financial Econometrics & Volatility Forecasting

**Research Area:** Quantitative Finance · Financial Econometrics · Time-Series Analysis
**Tools:** Python · Pandas · NumPy · Statsmodels · ARCH · Matplotlib
**Sample Period:** 29 June 2010 – 16 October 2020

---

## 1. Project Overview

This project investigates the behaviour of Tesla (TSLA) stock returns and conditional volatility using financial econometric methods and Python.

The research examines three main questions:

1. Is previous-month realised volatility statistically associated with subsequent monthly TSLA returns?
2. How are TSLA daily excess returns associated with the Fama–French market, size and value factors?
3. How effectively do alternative GARCH-family models capture and forecast time-varying volatility in TSLA daily returns?

The analysis combines monthly OLS regression with HAC inference, Fama–French three-factor modelling, econometric diagnostics, conditional-volatility estimation and out-of-sample forecast evaluation.

The project emphasises reproducible analysis, statistical interpretation and model evaluation rather than investment recommendations or trading signals.

## 2. Data and Research Scope

The analysis uses historical TSLA adjusted-price data covering **29 June 2010 to 16 October 2020**.

The original research window is retained to preserve the historical coursework dataset and maintain consistency across the analysis.

### Data preparation

The data pipeline includes:

- Date and adjusted-price validation.
- Removal of invalid and non-positive price observations.
- Chronological sorting and duplicate-date handling.
- Calculation of daily simple returns from adjusted closing prices.
- Construction of monthly return and realised-volatility measures.
- Alignment of TSLA excess returns with Fama–French factor observations.

The factor regression uses overlapping dates only.

**Data provenance:** The original data files were supplied with the coursework materials. The original provider, citation requirements and redistribution licence should be verified before public redistribution. Raw data should be excluded if the applicable licence does not permit publication.

## 3. Methodology

### 3.1 Monthly Returns and Realised Volatility

Monthly returns are calculated using month-end adjusted prices.

Monthly realised volatility is measured as the within-month standard deviation of daily returns, scaled by the square root of 21:

\[
RV_t = \sigma(r_{d,t})\sqrt{21}
\]

The analysis uses lagged monthly realised volatility to examine its statistical association with subsequent monthly returns.

### 3.2 OLS Regression with HAC Inference

The primary monthly regression is:

\[
R_t = \alpha + \beta RV_{t-1} + \varepsilon_t
\]

Heteroskedasticity and autocorrelation consistent (HAC) standard errors are estimated using three lags.

The analysis also includes:

- Breusch–Pagan heteroskedasticity test.
- Breusch–Godfrey serial-correlation test.
- Jarque–Bera normality test.
- Durbin–Watson statistic.
- Ramsey RESET specification test.
- Variance Inflation Factor (VIF) where applicable.

These diagnostics support model assessment but do not establish that a specification is universally correct.

### 3.3 Fama–French Three-Factor Model

The daily TSLA excess-return regression is specified as:

\[
R_{TSLA,t}-R_{f,t}
=
\alpha+
\beta_m(MKT-RF)_t+
\beta_s SMB_t+
\beta_h HML_t+
\varepsilon_t
\]

Five-lag HAC standard errors are used.

The model examines the relationship between TSLA excess returns and the market, size and value factors. The pipeline assumes decimal-return units; factor data documentation and units should be verified before interpreting coefficient magnitudes.

### 3.4 GARCH Conditional-Volatility Modelling

A baseline GARCH(1,1) model with Student-t innovations is estimated to capture time-varying conditional volatility.

The analysis also compares three volatility specifications:

- GARCH(1,1)
- GJR-GARCH(1,1)
- EGARCH(1,1)

Normal and Student-t innovation distributions are also compared for the baseline GARCH specification using in-sample AIC and BIC.

Returns are multiplied by 100 for model estimation, with conditional volatility converted back to decimal units.

Model assessment includes:

- Convergence checks.
- Standardised-residual diagnostics.
- Ljung–Box tests on standardised residuals and squared residuals.
- ARCH-LM testing.
- Student-t Q-Q plot.

### 3.5 Out-of-Sample Volatility Forecasting

The three GARCH-family models are evaluated using a chronological training and testing split.

The training sample ends on 31 December 2018, with the remaining observations used for out-of-sample evaluation.

One-step-ahead conditional variance forecasts are compared using:

- Mean Squared Error (MSE).
- Quasi-Likelihood (QLIKE).

The evaluation uses squared daily returns as a proxy for realised variance, rather than intraday realised volatility.

Model parameters are estimated on the training sample and held fixed during the test period, while conditional variance forecasts update using newly observed returns.

Both evaluation metrics are reported because model rankings may differ depending on the loss function.

## 4. Key Empirical Findings

### 4.1 Monthly Volatility and Returns

The monthly OLS regression reports:

| Metric | Result |
|---|---:|
| Observations | 123 |
| Lagged-volatility coefficient | 0.3501 |
| HAC p-value | 0.2248 |
| R-squared | 0.017 |

The lagged-volatility coefficient is positive but not statistically significant at the 5% level.

The results do not provide sufficient evidence of a statistically significant relationship between previous-month realised volatility and subsequent monthly TSLA returns in this specification.

### 4.2 Fama–French Three-Factor Regression

The daily three-factor regression reports:

| Metric | Result |
|---|---:|
| Observations | 2,594 |
| R-squared | 0.2012 |

The model explains approximately 20.12% of the in-sample variation in daily TSLA excess returns.

This result describes the explanatory performance of the selected three-factor specification and should not be interpreted as evidence of causal relationships.

### 4.3 Volatility Model Comparison

The in-sample model comparison reports:

| Model | AIC | BIC |
|---|---:|---:|
| EGARCH(1,1) | 13,106.00 | 13,141.17 |
| GARCH(1,1) | 13,111.86 | 13,141.17 |
| GJR-GARCH(1,1) | 13,113.29 | 13,148.46 |

EGARCH has the lowest in-sample AIC among the three specifications.

However, the estimated asymmetry coefficient is not statistically significant at the 5% level for either EGARCH or GJR-GARCH:

- EGARCH asymmetry coefficient: -0.0174; p-value: 0.2533.
- GJR-GARCH asymmetry coefficient: 0.0106; p-value: 0.5651.

Therefore, the model comparison does not provide statistically significant evidence of asymmetric volatility effects in these specifications.

### 4.4 Out-of-Sample Forecast Evaluation

The out-of-sample evaluation covers 453 daily observations.

| Model | MSE | QLIKE |
|---|---:|---:|
| GARCH(1,1) | 2,694.25 | **3.9652** |
| GJR-GARCH(1,1) | **2,682.36** | 3.9984 |
| EGARCH(1,1) | 2,688.80 | 4.0107 |

The GJR-GARCH model achieves the lowest MSE, while the baseline GARCH model achieves the lowest QLIKE.

Consequently, no single model dominates across both evaluation metrics.

These findings illustrate the importance of evaluating volatility forecasts using multiple loss functions rather than relying exclusively on in-sample information criteria.

## 5. GARCH Residual Diagnostics

The baseline GARCH model's diagnostic results include:

| Diagnostic | p-value |
|---|---:|
| Ljung–Box: standardised residuals, lag 10 | 0.9647 |
| Ljung–Box: standardised residuals, lag 20 | 0.9937 |
| Ljung–Box: squared residuals, lag 10 | 0.1185 |
| Ljung–Box: squared residuals, lag 20 | 0.4936 |
| ARCH-LM | 0.1843 |

At the 5% significance level, these tests do not indicate statistically significant remaining serial correlation or ARCH effects in the tested residual specifications.

This does not establish perfect model specification; residual diagnostics should be interpreted alongside model assumptions and other evidence.

## 6. Repository Structure

```text
tsla-stock-research/
│
├── data/
│
├── docs/
│   └── econometric-methodology.md
│
├── notebooks/
│   └── 02_Econometric_Diagnostics_GARCH.ipynb
│
├── outputs/
│   ├── figures/
│   └── tables/
│
├── src/
│   ├── analysis.py
│   ├── diagnostics.py
│   └── volatility.py
│
├── tests/
│   ├── test_analysis.py
│   └── test_econometric_upgrade.py
│
├── requirements.txt
└── README.md
```

## 7. Reproducibility

### Environment setup

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the research pipeline:

```bash
python src/analysis.py
```

Run automated tests:

```bash
python -m unittest discover -s tests -v
```

The pipeline generates model summaries, diagnostic results, forecast tables and research visualisations in the `outputs/` directory.

## 8. Limitations and Research Integrity

Several limitations should be considered when interpreting the findings:

- The historical sample ends in October 2020 and does not represent current TSLA market behaviour.
- The monthly regression uses a relatively small sample of 123 observations.
- HAC standard errors do not resolve omitted-variable bias, non-stationarity or incorrect data units.
- The Fama–French regression is an explanatory benchmark, not a causal model.
- Squared daily returns are a noisy proxy for realised variance.
- In-sample model fit does not establish out-of-sample forecasting superiority.
- Forecast rankings depend on the selected evaluation metric.
- The absence of statistically significant asymmetry estimates should not be interpreted as proof that asymmetric volatility effects never occur.
- Original data provenance, licensing and third-party coursework components must be acknowledged appropriately.

This project is an academic quantitative-finance research exercise. It is not investment advice or a trading strategy.

## 9. Skills Demonstrated

- Financial data cleaning and time-series preparation.
- Python-based quantitative analysis.
- OLS regression and HAC inference.
- Fama–French factor modelling.
- Econometric residual and specification diagnostics.
- Multicollinearity assessment using VIF.
- GARCH-family volatility estimation.
- In-sample model selection using AIC and BIC.
- Out-of-sample forecast evaluation using MSE and QLIKE.
- Reproducible research workflows, automated testing and Git version control.