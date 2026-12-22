# Tesla (TSLA): Stock Returns, Financial Econometrics and Volatility Forecasting

## Abstract

This study examines historical Tesla (TSLA) equity returns and conditional volatility using a Python-based financial econometrics workflow. The analysis combines a monthly regression of returns on lagged realised volatility, a daily Fama–French three-factor benchmark, regression diagnostics, GARCH-family volatility models and chronological out-of-sample forecast evaluation. The historical sample runs from 29 June 2010 to 16 October 2020. The monthly OLS estimate is positive but statistically insignificant at the 5% level. In the 453-observation out-of-sample evaluation, GJR-GARCH records the lowest mean squared error (MSE), whereas GARCH records the lowest QLIKE. All three GARCH-family specifications outperform a 21-day rolling-variance benchmark on both metrics in this sample. The findings are historical and specification-dependent; they do not establish causality or current predictive performance.

**Keywords:** Tesla; financial econometrics; Fama–French factors; GARCH; volatility forecasting; HAC inference; out-of-sample evaluation.

## 1. Research motivation and questions

Equity returns exhibit time-varying volatility, and modelling that variation is an important task in quantitative finance and risk analysis. This project uses TSLA as a single-stock case study to examine three questions:

1. Is previous-month realised volatility statistically associated with subsequent monthly TSLA returns?
2. How are TSLA daily excess returns associated with the market, size and value factors?
3. Do GARCH-family volatility forecasts outperform a simple rolling-variance benchmark under more than one loss function?

The questions are descriptive and predictive within a historical sample. They are not framed as causal claims.

## 2. Data and variable construction

The supplied historical TSLA adjusted-price sample covers 29 June 2010 to 16 October 2020. Daily simple returns are calculated from adjusted closing prices. Monthly returns are calculated from month-end adjusted prices. Monthly realised volatility is the within-month standard deviation of daily returns scaled by the square root of 21:

\[
RV_t = \operatorname{sd}(r_{d,t})\sqrt{21}.
\]

The primary monthly regression uses the previous month's realised volatility, \(RV_{t-1}\), to preserve temporal ordering. The factor model joins TSLA daily returns with overlapping Fama–French factor dates and constructs TSLA excess returns by subtracting the risk-free rate.

**Data note:** The repository still requires complete source-level provenance: TSLA price provider and download date, Fama–French dataset name/version and download date, original units, licence/redistribution status, and attribution for any coursework-derived starter materials. Factor units must be checked against the source documentation before interpreting coefficient magnitudes. This brief does not claim that those outstanding checks have been completed.

## 3. Empirical methodology

### 3.1 Monthly OLS with HAC inference

The primary specification is:

\[
R_t = \alpha + \beta RV_{t-1} + \varepsilon_t.
\]

The model is estimated using OLS with heteroskedasticity and autocorrelation consistent (HAC) standard errors and three lags. The pipeline reports coefficient estimates, robust standard errors, p-values and 95% confidence intervals. Influence diagnostics and leave-one-month-out estimates are used to assess sensitivity; influential months are flagged for review rather than automatically excluded.

### 3.2 Fama–French three-factor benchmark

The daily factor regression is:

\[
R_{TSLA,t}-R_{f,t}
= \alpha + \beta_m(MKT-RF)_t
+ \beta_s SMB_t + \beta_h HML_t + \varepsilon_t.
\]

HAC standard errors use five lags. This model is a separate explanatory benchmark from the monthly OLS specification.

### 3.3 Conditional volatility models

The volatility analysis estimates GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1) specifications with Student-t innovations. Model fit is compared using in-sample AIC and BIC, and the baseline GARCH model is assessed using standardised-residual and squared-residual Ljung–Box tests and ARCH-LM diagnostics.

In-sample information criteria are not treated as evidence of out-of-sample forecasting superiority.

### 3.4 Out-of-sample evaluation

The training sample ends on 31 December 2018. The subsequent 453 observations form the test period. GARCH-family parameters are estimated using the training sample and held fixed during the test period, while conditional variance forecasts update as new returns become available.

A 21-day rolling sample-variance benchmark uses only returns available before each target date. Forecasts are evaluated using MSE and QLIKE. Squared daily returns are used as a noisy variance proxy, not as intraday realised variance.

## 4. Results

### 4.1 Monthly return and lagged volatility

The primary monthly regression contains 123 observations. The estimated lagged-volatility coefficient is 0.3501, with a HAC p-value of 0.2248 and R-squared of 0.0165. The estimated association is positive but not statistically significant at the 5% level. The low R-squared indicates that this single-variable specification explains only a small share of monthly return variation.

Leave-one-month-out estimates retain a positive coefficient, ranging approximately from 0.1450 to 0.5214, while the HAC p-values remain above 0.05 (approximately 0.0903 to 0.6756). This sensitivity exercise does not change the main inference.

### 4.2 Fama–French three-factor benchmark

The daily factor regression contains 2,594 observations and has an in-sample R-squared of 0.2012. The estimated coefficients are 1.3054 for MKT-RF, 0.6486 for SMB and -0.8333 for HML. The source data's units and conventions must be confirmed before drawing substantive conclusions from coefficient magnitudes.

### 4.3 Volatility model comparison

EGARCH has the lowest in-sample AIC (13,106.00), followed by GARCH (13,111.86) and GJR-GARCH (13,113.29). The estimated asymmetry terms for EGARCH and GJR-GARCH are not statistically significant at the 5% level in the reported fits. These in-sample comparisons do not determine which model forecasts best.

### 4.4 Out-of-sample forecast results

| Model | MSE | QLIKE | Test observations |
|---|---:|---:|---:|
| GARCH(1,1) | 2,694.25 | **3.9652** | 453 |
| GJR-GARCH(1,1) | **2,682.36** | 3.9984 | 453 |
| EGARCH(1,1) | 2,688.80 | 4.0107 | 453 |
| 21-day rolling variance | 2,815.96 | 4.1546 | 453 |

GJR-GARCH has the lowest MSE, while GARCH has the lowest QLIKE. The different rankings illustrate why forecast evaluation should report more than one loss function. All three GARCH-family models outperform the rolling benchmark on both metrics in this specific test sample.

## 5. Interpretation

The results provide evidence of a non-significant positive association between previous-month realised volatility and subsequent monthly returns under the chosen OLS specification. The daily factor model provides a separate benchmark for systematic return exposures. For volatility forecasting, the GARCH-family models outperform the simple rolling-variance benchmark in the reported test sample, although the preferred model depends on the loss function.

The evidence should not be interpreted as proof that GARCH models will outperform in other periods, assets or market regimes. A single chronological holdout is informative but does not establish stable performance across multiple forecast windows.

## 6. Limitations

1. **Historical coverage:** the sample ends on 16 October 2020 and does not describe current TSLA behaviour.
2. **Data provenance:** source names, retrieval dates, dataset versions, units and redistribution permissions remain to be fully documented.
3. **Monthly sample size:** the primary regression has 123 observations and may be sensitive to specification choices.
4. **Proxy for realised variance:** squared daily returns are noisy observations of variance and are not intraday realised variance.
5. **Forecast design:** one chronological test period cannot establish performance across different market regimes.
6. **Inference:** HAC standard errors do not resolve omitted-variable bias, non-stationarity, measurement error or misspecification.
7. **Causality:** the regressions are observational and do not identify causal effects.

## 7. Conclusion

This project demonstrates an integrated workflow for historical equity-return analysis, factor modelling, econometric diagnostics and conditional-volatility forecast evaluation. Its main empirical result is that GARCH-family forecasts outperform a 21-day rolling-variance benchmark under both reported loss functions in the selected 453-observation test sample, while model rankings differ between MSE and QLIKE. The monthly lagged-volatility relationship is positive but statistically insignificant. Further research should prioritise complete data provenance, additional forecast windows and careful validation of factor-data units before stronger generalisations are made.

## Reproducibility and supporting materials

The code, notebooks, generated tables and figures are maintained in this repository. Follow the [reproducibility guide](reproducibility-guide.md) for environment setup and execution order. The [econometric methodology](econometric-methodology.md) documents model specifications and diagnostics in more detail.

**Research integrity statement:** This is an academic portfolio project using a historical sample. It is not an investment recommendation. Data-source attribution, licence compliance and any coursework-derived code attribution must be completed and checked before presenting the repository as a fully provenance-verified public research release.
