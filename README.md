# Tesla (TSLA): Stock Returns & Volatility Research

**Area:** Quantitative Finance · Financial Econometrics · Python  
**Sample:** Historical coursework data, 29 June 2010–16 October 2020

## Project overview
This reproducible research project studies Tesla daily adjusted prices and addresses three questions:
1. Is previous-month realised volatility statistically associated with the next month's TSLA return?
2. How are TSLA daily excess returns related to the Fama–French market, size and value factors?
3. Can GARCH(1,1) describe time-varying conditional volatility in daily TSLA returns?

The project combines OLS with HAC inference, econometric diagnostics and conditional-volatility modelling. It is an academic research exercise, not investment advice or a trading strategy.

## Data and sample limitations
The supplied TSLA price file covers **29 June 2010 to 16 October 2020**. This fixed historical research window is retained; no post-2020 data are added. The factor regression uses only overlapping dates.

The data files were supplied with the original coursework materials. Before making this repository public, verify the original data provider, citation requirements and redistribution licence. If redistribution is not permitted, remove raw CSVs from the public repository and provide authorised retrieval instructions.

## Methodology
### Data preparation
Dates and adjusted closing prices are validated, invalid/non-positive prices removed, observations sorted and duplicate dates removed. Daily simple returns are calculated from adjusted closing prices.

### Monthly realised volatility and OLS
Monthly returns use month-end adjusted prices. Monthly realised volatility is the within-month standard deviation of daily returns scaled by sqrt(21). The primary model is monthly_return(t) = alpha + beta * lagged_volatility(t) + error(t). HAC standard errors use three lags. Temporal ordering does not establish causality or out-of-sample predictive value.

### Fama–French three-factor benchmark
Daily TSLA excess returns are regressed on mkt-rf, smb and hml with five-lag HAC standard errors. The current pipeline assumes decimal-return units. Confirm the source documentation and units before interpreting magnitudes.

### OLS diagnostics
src/diagnostics.py reports Breusch–Pagan, Breusch–Godfrey, Jarque–Bera, Durbin–Watson and Ramsey RESET diagnostics. VIF is available for multi-regressor specifications. These tests inform assessment; they do not mechanically validate or invalidate a model.

### GARCH conditional volatility
src/volatility.py estimates GARCH(1,1) on daily returns with Student-t innovations and compares normal versus Student-t innovations using in-sample AIC/BIC. Returns are multiplied by 100 for estimation and conditional volatility is converted back to decimal units. GARCH estimates conditional volatility, not expected returns. Review convergence and standardised-residual diagnostics before interpretation.

## Repository structure
- src/analysis.py — data preparation, monthly OLS and Fama–French models
- src/diagnostics.py — OLS residual/specification diagnostics and VIF
- src/volatility.py — GARCH estimation and distribution comparison
- tests/ — automated tests
- docs/econometric-methodology.md — modelling choices and interpretation cautions
- outputs/figures/ — generated figures
- outputs/tables/ — generated datasets, model summaries and diagnostics

## Run locally
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/analysis.py
python -m unittest discover -s tests -v
```

## Existing baseline findings
The supplied outputs report a monthly lagged-volatility coefficient of approximately 0.350 with HAC p-value approximately 0.225 (123 observations; R-squared approximately 0.017). It is not statistically significant at 5% in that specification. The supplied Fama–French output reports R-squared approximately 0.201 over 2,594 daily observations. These historical estimates should be regenerated after running the upgraded pipeline.

## Limitations and research integrity
- The sample ends in October 2020 and does not describe current TSLA behaviour.
- Monthly observations are limited and estimates may be specification-sensitive.
- HAC standard errors do not solve omitted-variable bias, non-stationarity or incorrect data units.
- GARCH in-sample fit is not evidence of forecast profitability.
- No causal claims should be made.
- Publish raw data only if the source licence permits it.
- Identify the original coursework context and third-party/starter components.
