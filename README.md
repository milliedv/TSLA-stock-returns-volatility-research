# Tesla (TSLA): Stock Returns & Volatility Research

**Area:** Quantitative Finance · Financial Econometrics · Python  
**Research question:** Does historical realised volatility provide explanatory power for subsequent Tesla stock returns?

## Project overview

This project studies Tesla (TSLA) daily adjusted prices and investigates two related questions:

1. Is the previous month's realised volatility statistically associated with the next month's stock return?
2. How are TSLA daily excess returns related to the Fama–French market, size and value factors?

The repository is designed as a reproducible research project. It includes data validation, return and volatility construction, OLS estimation with heteroskedasticity-and-autocorrelation-consistent (HAC) standard errors, visualisations and machine-readable outputs.

## Data and sample limitations

The currently supplied TSLA price file covers **29 June 2010 to 16 October 2020**. The factor file supplied with the coursework extends beyond this period, but the factor regression uses only dates overlapping the TSLA sample.

The data files were supplied with the original coursework materials. **Before making this repository public, verify the original data provider, citation requirements and redistribution licence.** If redistribution is not permitted, remove the raw CSVs from the public repository and provide instructions for obtaining them from the authorised source.

The supplied historical sample is not current-market data. Findings must be interpreted as historical sample results, not present-day investment signals.

## Methodology

### 1. Data preparation

- Parse dates and numeric adjusted closing prices.
- Remove missing or non-positive adjusted prices.
- Sort observations chronologically and remove duplicate dates.
- Calculate daily simple returns from adjusted closing prices.

### 2. Monthly returns and realised volatility

Monthly return is calculated from month-end adjusted closing prices:

`monthly_return_t = month_end_price_t / month_end_price_(t-1) - 1`

Monthly realised volatility is calculated using the standard deviation of daily returns within each month, scaled by `sqrt(21)`:

`monthly_volatility_t = std(daily_returns within month t) * sqrt(21)`

The explanatory variable is the previous month's realised volatility. This temporal ordering avoids using the current month's volatility to explain the same month's return, although it does not by itself establish predictive validity.

### 3. Monthly OLS model

`monthly_return_t = alpha + beta * lagged_volatility_t + error_t`

The model reports HAC standard errors with three lags. Statistical association should not be interpreted as causation.

### 4. Fama–French three-factor model

Daily TSLA excess returns are regressed on the market excess return, SMB and HML factors. HAC standard errors with five lags are reported. The factor data are assumed to be expressed in decimal-return units; verify the original data documentation before interpreting coefficients.

## Repository structure

```text
├── data/                 # Input datasets (check redistribution rights)
├── docs/                 # Research notes and interpretation
├── outputs/
│   ├── figures/          # Generated charts
│   └── tables/           # Clean data and model outputs
├── src/
│   └── analysis.py       # Reproducible analysis pipeline
├── requirements.txt
└── README.md
```

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/analysis.py
```

Generated figures and tables are saved under `outputs/`.

## Key outputs

- `outputs/figures/tsla_adjusted_price.png`
- `outputs/figures/tsla_drawdown.png`
- `outputs/figures/monthly_volatility.png`
- `outputs/figures/returns_vs_lagged_volatility.png`
- `outputs/tables/regression_coefficients.csv`
- `outputs/tables/model_summaries.txt`
- `outputs/tables/research_summary.json`

## Limitations and next steps

- The sample ends in October 2020 and should not be described as current TSLA behaviour.
- The monthly sample is relatively small; coefficient estimates may be sensitive to specification.
- HAC standard errors address some residual autocorrelation and heteroskedasticity in inference, but do not solve omitted-variable bias or non-stationarity.
- A statistically significant coefficient would not establish a tradable strategy. Out-of-sample tests, transaction costs and benchmark comparisons would be needed before making investment claims.
- The factor regression is an explanatory benchmark, not a causal model.

## Academic context and authorship

This portfolio project is an independent redevelopment of a personal undergraduate coursework project. The author should document the original coursework context, identify any starter code or third-party components, and retain appropriate data and code attribution. Do not publish material that is subject to course, institutional or data-provider restrictions.
