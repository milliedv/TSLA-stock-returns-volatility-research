# Econometric Methodology and Diagnostics

## 1. Research Scope

This research examines historical Tesla (TSLA) stock returns and volatility using financial econometric techniques.

The original coursework sample is retained, covering 29 June 2010 to 16 October 2020. No post-2020 observations are added, and the supplied historical data are not overwritten.

The analysis includes monthly OLS regression, Fama–French three-factor modelling, econometric diagnostics, conditional-volatility estimation and out-of-sample volatility forecast evaluation.

## 2. Data Preparation

Daily simple returns are calculated from adjusted closing prices.

The data preparation process includes date and price validation, removal of invalid observations, chronological sorting and duplicate-date handling.

Monthly returns are calculated using month-end adjusted prices. Monthly realised volatility is measured as the within-month standard deviation of daily returns, scaled by the square root of 21.

The monthly regression uses lagged realised volatility to preserve temporal ordering.

The factor regression uses overlapping dates between TSLA excess returns and the Fama–French factor observations.

## 3. OLS Regression and HAC Inference

The monthly return model is specified as:

\[
R_t = \alpha + \beta RV_{t-1} + \varepsilon_t
\]

Heteroskedasticity and autocorrelation consistent (HAC) covariance estimation is applied using three lags.

The daily Fama–French three-factor model is specified as:

\[
R_{TSLA,t}-R_{f,t}
=
\alpha+
\beta_m(MKT-RF)_t+
\beta_s SMB_t+
\beta_h HML_t+
\varepsilon_t
\]

Five-lag HAC covariance estimation is applied to the factor regression. Regression tables report 95% confidence intervals alongside coefficient estimates, robust standard errors and p-values.

The factor pipeline assumes decimal-return units. Original factor data documentation and units must be verified before interpreting coefficient magnitudes.

## 4. OLS Diagnostics

The diagnostics module reports:

- Breusch–Pagan heteroskedasticity test.
- Breusch–Godfrey serial-correlation test.
- Jarque–Bera residual normality test.
- Durbin–Watson statistic.
- Ramsey RESET specification test.
- Variance Inflation Factor (VIF) for multi-regressor specifications.

Small p-values provide evidence against the corresponding test null hypotheses. Diagnostic results should be interpreted in context rather than treated as automatic pass/fail decisions.

HAC inference does not resolve model misspecification, omitted-variable bias, non-stationarity or data errors.

## 5. GARCH Conditional-Volatility Modelling

### 5.1 Baseline GARCH(1,1)

The baseline specification is a constant-mean GARCH(1,1) model with Student-t innovations, estimated using daily simple returns.

Decimal returns are multiplied by 100 for numerical scaling during estimation. Conditional volatility is converted back to decimal units.

Gaussian and Student-t innovation specifications are compared using in-sample Akaike Information Criterion (AIC) and Bayesian Information Criterion (BIC).

In-sample information criteria are used for model comparison and do not establish out-of-sample forecasting performance.

### 5.2 Alternative Volatility Specifications

The analysis compares three volatility models:

- GARCH(1,1).
- GJR-GARCH(1,1).
- EGARCH(1,1).

Model comparison includes log-likelihood, AIC, BIC, convergence status and asymmetry estimates where applicable.

The asymmetry coefficients are assessed using their estimated statistical significance. A non-significant coefficient should not be interpreted as proof that asymmetric volatility effects never occur.

### 5.3 Residual Diagnostics

The baseline GARCH model is assessed using standardised-residual diagnostics.

The diagnostic procedures include:

- Ljung–Box tests on standardised residuals.
- Ljung–Box tests on squared standardised residuals.
- ARCH-LM testing.
- Standardised-residual visualisation.
- Student-t Q-Q plot.

These procedures assess evidence of remaining serial correlation, volatility clustering and departures from distributional assumptions.

Model convergence, parameter estimates and residual diagnostics should be reviewed together.

## 6. Out-of-Sample Volatility Forecasting

GARCH, GJR-GARCH and EGARCH specifications are evaluated using a chronological training and testing split.

The training sample ends on 31 December 2018. The subsequent observations form the out-of-sample testing period.

The models generate one-step-ahead conditional variance forecasts.

Model parameters are estimated on the training sample and held fixed during the test period. Conditional variance forecasts are updated as newly observed returns become available. A 21-day rolling sample-variance benchmark is also evaluated; the forecast for each target date uses only the preceding 21 observed returns, preventing look-ahead leakage.

Forecast performance is evaluated using:

- Mean Squared Error (MSE).
- Quasi-Likelihood (QLIKE).

Squared daily returns are used as a proxy for realised variance. They are not equivalent to intraday realised variance.

Both metrics are reported because model rankings may differ depending on the selected loss function. Forecast performance should not be inferred solely from in-sample AIC or BIC.

## 7. Reproducibility and Research Integrity

The analysis is implemented in Python using a reproducible pipeline.

Automated tests are provided for data preparation, monthly metrics, econometric diagnostics, GARCH estimation, out-of-sample forecasting, the rolling-variance benchmark and VIF calculations. Monthly OLS influence statistics are exported for review; flagged observations are not automatically removed.

The historical sample ends on 16 October 2020. Results are not current-market estimates and should not be generalised beyond the selected sample without further validation.

The regressions are observational and do not establish causal relationships.

Original data provenance, citation requirements and redistribution rights must be verified before public distribution. Third-party and coursework-derived components should be acknowledged appropriately.