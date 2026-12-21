# Portfolio summary

## Tesla (TSLA): Stock Returns & Volatility Research

**Focus:** Quantitative finance, financial econometrics, asset-pricing benchmarks and volatility forecasting.

Developed a reproducible Python research pipeline using historical TSLA adjusted-price data (29 June 2010–16 October 2020). The project constructs daily and monthly returns, measures monthly realised volatility, estimates a monthly OLS model with HAC-robust inference, and evaluates a daily Fama–French three-factor benchmark.

Extended the analysis to conditional-volatility modelling using GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1) specifications. Compared innovation distributions with AIC/BIC, examined standardised-residual diagnostics, and assessed one-step-ahead out-of-sample forecasts using MSE and QLIKE. The updated pipeline adds a 21-day rolling-variance benchmark and reports 95% confidence intervals and monthly OLS influence diagnostics.

**Selected historical results:** the monthly lagged-volatility coefficient is 0.3501 (HAC p-value 0.2248; 123 observations), while the Fama–French model has an in-sample R² of 0.2012 (2,594 observations). In the 453-observation out-of-sample evaluation, GJR-GARCH has the lowest MSE (2,682.36), while GARCH has the lowest QLIKE (3.9652); all three GARCH-family models outperform the 21-day rolling-variance benchmark on both metrics. Leave-one-month-out estimates keep a positive coefficient (0.1450 to 0.5214), with all HAC p-values above 0.05.

**Tools:** Python, pandas, NumPy, statsmodels, ARCH, Matplotlib, Jupyter Notebook, Git and GitHub.

**Skills demonstrated:** financial data cleaning, time-series transformation, asset-pricing regression, robust statistical inference, econometric diagnostics, influence analysis, conditional-volatility estimation, forecast evaluation, automated testing and research communication.

**Scope:** historical academic research only. The dataset ends on 16 October 2020; findings are not current investment signals or causal claims.
