# Research notes and interpretation checklist

## Primary hypothesis

H1: Previous-month realised volatility is associated with the subsequent monthly TSLA return.

The direction of the association is not assumed in advance. A positive or negative coefficient is an empirical result, not a recommendation.

## Interpretation checklist

1. Report coefficient magnitude and units, not only its p-value.
2. Report HAC standard errors, confidence intervals and R-squared.
3. Inspect the scatter plot and influential observations.
4. Consider whether the relationship is driven by a small number of extreme months.
5. Avoid causal language: volatility is not randomly assigned.
6. Do not call the relationship predictive without a properly designed out-of-sample evaluation.

## Data provenance to complete before publication

- TSLA price source and download date: **to be confirmed**.
- Fama–French factor source and dataset version: **to be confirmed**.
- Data licence / redistribution permission: **to be confirmed**.
- Original coursework starter-code attribution: **to be confirmed**.

## Known scope boundary

The currently supplied TSLA price sample runs from 2010-06-29 through 2020-10-16. This repository does not claim to analyse TSLA prices after that date.
