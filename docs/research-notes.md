# Research notes and interpretation checklist

## Primary research question

Is previous-month realised volatility statistically associated with the subsequent monthly TSLA return?

The direction of the association is not assumed in advance. A positive or negative coefficient is an empirical result, not a recommendation.

## Inference and influence review

1. Report coefficient magnitude, variable units, HAC standard error, p-value, 95% confidence interval and R-squared.
2. Inspect the monthly return versus lagged-volatility scatter plot.
3. Review Cook's distance and leverage diagnostics in `monthly_ols_influence_diagnostics.csv`.
4. Treat the top influential observations as review flags, not automatic grounds for deletion.
5. Review the leave-one-month-out coefficient and p-value ranges in `monthly_ols_leave_one_out.csv`; this checks whether the main estimate is disproportionately sensitive to any single month. In the regenerated run, coefficients range from approximately 0.1450 to 0.5214 and HAC p-values range from approximately 0.0903 to 0.6756. The coefficient remains positive, but no leave-one-month-out estimate is significant at 5%. Report this alongside—not instead of—the original specification.
6. Avoid causal language: volatility is not randomly assigned.
7. Do not describe an in-sample association as predictive without a properly designed out-of-sample evaluation.

## Forecast evaluation checklist

1. Preserve chronological ordering and ensure every forecast origin precedes its target date.
2. Confirm that the 21-day rolling-variance benchmark uses only returns available before the forecast target.
3. Compare the benchmark and GARCH-family models on the same valid target dates.
4. Report both MSE and QLIKE; lower values indicate better performance within each metric, but rankings may differ.
5. State that squared daily returns are a noisy proxy for realised variance.
6. Do not select a model using in-sample AIC/BIC alone.

## Data provenance to complete separately

- TSLA price source and download date: **to be confirmed**.
- Fama–French factor source and dataset version: **to be confirmed**.
- Data licence / redistribution permission: **to be confirmed**.
- Original coursework starter-code attribution: **to be confirmed**.

## Known scope boundary

The currently supplied TSLA price sample runs from 2010-06-29 through 2020-10-16. This repository does not claim to analyse TSLA prices after that date.
