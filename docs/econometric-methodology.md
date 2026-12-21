# Econometric methodology and diagnostics

## Scope
This upgrade retains the original TSLA coursework sample, 29 June 2010–16 October 2020. No post-2020 observations are added and the supplied data are not overwritten.

## OLS diagnostics
The monthly return/lagged-volatility model retains OLS with HAC covariance (three lags). The daily Fama–French model retains HAC covariance (five lags). The diagnostics module reports Breusch–Pagan heteroskedasticity, Breusch–Godfrey serial correlation, Jarque–Bera residual normality, Durbin–Watson and Ramsey RESET. VIF is provided for multi-regressor specifications. Small p-values are evidence against test null hypotheses, not automatic pass/fail decisions. HAC inference does not repair misspecification, omitted variables, non-stationarity or data errors.

## GARCH(1,1)
GARCH is estimated on daily simple returns. Decimal returns are multiplied by 100 for numerical scaling; conditional volatility is converted back to decimal units. The baseline is constant-mean GARCH(1,1) with Student-t innovations. Gaussian and Student-t specifications are compared by in-sample AIC/BIC. Inspect convergence, parameter constraints and standardised-residual diagnostics before interpretation. In-sample information criteria are not out-of-sample forecast validation.

## Data integrity
The existing factor pipeline assumes decimal units for mkt-rf, smb, hml and rf. Verify the original source documentation and units before interpreting coefficient magnitudes. Confirm data provenance and redistribution rights before public distribution.
