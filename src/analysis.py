"""Reproducible TSLA stock-return and volatility research pipeline."""
from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from diagnostics import diagnose_ols, calculate_vif
from volatility import (
    save_garch_outputs,
    fit_garch,
    diagnose_garch,
    plot_garch_residual_diagnostics,
    save_volatility_model_comparison,
    evaluate_out_of_sample_forecasts,
    plot_oos_forecast_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"


def load_tsla(path: Path | None = None) -> pd.DataFrame:
    """Load, validate, sort and calculate daily adjusted-price returns."""
    path = path or DATA / "tsla_prc.csv"
    df = pd.read_csv(path)
    required = {"Date", "Adj Close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"TSLA file is missing required columns: {sorted(missing)}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Adj Close"]).copy()
    df = df[df["Adj Close"] > 0]
    df = df.sort_values("Date").drop_duplicates("Date", keep="last")
    df = df.set_index("Date")
    df["daily_return"] = df["Adj Close"].pct_change(fill_method=None)
    return df


def build_monthly(tsla: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly return and realised volatility from daily returns.

    Volatility is the within-month standard deviation of daily returns scaled
    by sqrt(21), i.e. an approximate monthly volatility measure.
    """
    monthly_price = tsla["Adj Close"].resample("ME").last().dropna()
    monthly_return = monthly_price.pct_change(fill_method=None).rename("monthly_return")
    monthly_vol = (
        tsla["daily_return"].resample("ME").std() * np.sqrt(21)
    ).rename("monthly_volatility")
    monthly = pd.concat([monthly_return, monthly_vol], axis=1).dropna()
    monthly["lagged_volatility"] = monthly["monthly_volatility"].shift(1)
    monthly["year"] = monthly.index.year
    monthly = monthly.dropna(subset=["lagged_volatility"])
    return monthly


def fit_volatility_model(monthly: pd.DataFrame):
    """OLS of monthly return on previous month's realised volatility, HAC SEs."""
    x = sm.add_constant(monthly["lagged_volatility"])
    return sm.OLS(monthly["monthly_return"], x).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3}
    )


def fit_ff3(tsla: pd.DataFrame, ff_path: Path | None = None):
    """Daily Fama-French three-factor regression with HAC standard errors."""
    ff_path = ff_path or DATA / "ff_daily.csv"
    ff = pd.read_csv(ff_path)
    ff["Date"] = pd.to_datetime(ff["Date"], errors="coerce")
    ff = ff.dropna(subset=["Date"]).set_index("Date").sort_index()
    cols = ["mkt-rf", "smb", "hml", "rf"]
    missing = set(cols).difference(ff.columns)
    if missing:
        raise ValueError(f"Factor file is missing columns: {sorted(missing)}")
    joined = tsla[["daily_return"]].join(ff[cols], how="inner").dropna()
    joined["tsla_excess_return"] = joined["daily_return"] - joined["rf"]
    x = sm.add_constant(joined[["mkt-rf", "smb", "hml"]])
    model = sm.OLS(joined["tsla_excess_return"], x).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5}
    )
    return model, joined


def save_figures(tsla: pd.DataFrame, monthly: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 5))
    plt.plot(tsla.index, tsla["Adj Close"], linewidth=1.4)
    plt.title("Tesla (TSLA) Adjusted Closing Price")
    plt.xlabel("Date"); plt.ylabel("Adjusted close (USD)"); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(FIGURES / "tsla_adjusted_price.png", dpi=180); plt.close()

    wealth = (1 + tsla["daily_return"].fillna(0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    plt.figure(figsize=(11, 4))
    plt.fill_between(drawdown.index, drawdown.values, 0, alpha=.35)
    plt.title("TSLA Historical Drawdown"); plt.xlabel("Date"); plt.ylabel("Drawdown")
    plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(FIGURES / "tsla_drawdown.png", dpi=180); plt.close()

    plt.figure(figsize=(10, 5))
    plt.scatter(monthly["lagged_volatility"], monthly["monthly_return"], alpha=.7)
    plt.title("Monthly TSLA Returns vs. Previous-Month Volatility")
    plt.xlabel("Previous-month realised volatility (monthly-scaled)")
    plt.ylabel("Monthly return"); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(FIGURES / "returns_vs_lagged_volatility.png", dpi=180); plt.close()

    plt.figure(figsize=(11, 4))
    plt.plot(monthly.index, monthly["monthly_volatility"], linewidth=1.2)
    plt.title("TSLA Monthly Realised Volatility")
    plt.xlabel("Date"); plt.ylabel("Monthly-scaled volatility"); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(FIGURES / "monthly_volatility.png", dpi=180); plt.close()


def model_table(model, name: str) -> pd.DataFrame:
    """Build a coefficient table with HAC inference and 95% confidence bounds."""
    confidence_interval = model.conf_int()
    return pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.values,
        "robust_std_error": model.bse.values,
        "t_statistic": model.tvalues.values,
        "p_value": model.pvalues.values,
        "ci_95_lower": confidence_interval.iloc[:, 0].to_numpy(),
        "ci_95_upper": confidence_interval.iloc[:, 1].to_numpy(),
    }).assign(model=name)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Load and prepare data
    tsla = load_tsla()
    monthly = build_monthly(tsla)

    # 2. Estimate regression models
    vol_model = fit_volatility_model(monthly)
    ff_model, ff_sample = fit_ff3(tsla)

    monthly_exog = sm.add_constant(monthly[["lagged_volatility"]])
    ff_exog = sm.add_constant(ff_sample[["mkt-rf", "smb", "hml"]])

    # 3. OLS diagnostics
    diagnostics = {
        "monthly_ols": diagnose_ols(
            vol_model, monthly_exog, bg_lags=3
        ),
        "fama_french_3_factor": diagnose_ols(
            ff_model, ff_exog, bg_lags=5
        ),
    }

    (TABLES / "ols_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8",
    )

    calculate_vif(ff_exog).to_csv(
        TABLES / "ff3_vif.csv", index=False
    )

    # 4. Fit baseline GARCH(1,1) once
    garch_result, garch_volatility = fit_garch(
        tsla["daily_return"],
        dist="t",
    )

    # 5. Save baseline GARCH outputs using the fitted model
    garch_summary = save_garch_outputs(
        tsla["daily_return"],
        TABLES,
        fitted_result=garch_result,
    )

    # 6. GARCH residual diagnostics
    garch_diagnostics = diagnose_garch(garch_result)

    (TABLES / "garch_diagnostics.json").write_text(
        json.dumps(garch_diagnostics, indent=2),
        encoding="utf-8",
    )

    plot_garch_residual_diagnostics(
        garch_result,
        FIGURES,
    )

    # 7. Compare volatility model specifications
    volatility_comparison, fitted_models = (
        save_volatility_model_comparison(
            tsla["daily_return"], TABLES
        )
    )

    # 8. Out-of-sample forecast evaluation
    oos_comparison, forecast_table = (
        evaluate_out_of_sample_forecasts(
            tsla["daily_return"],
            train_end="2018-12-31",
            output_dir=TABLES,
        )
    )

    plot_oos_forecast_comparison(
        forecast_file=TABLES / "oos_volatility_forecasts.csv",
        output_dir=FIGURES,
    )

    # 9. Save analysis-ready datasets and regression tables
    tsla.to_csv(TABLES / "tsla_daily_clean.csv")
    monthly.to_csv(TABLES / "tsla_monthly_metrics.csv")

    pd.concat(
        [
            model_table(
                vol_model,
                "Monthly return ~ lagged volatility",
            ),
            model_table(
                ff_model,
                "Daily Fama-French 3-factor",
            ),
        ],
        ignore_index=True,
    ).to_csv(
        TABLES / "regression_coefficients.csv",
        index=False,
    )

    # Influence diagnostics for the primary monthly OLS specification.
    # These are descriptive flags for review, not automatic exclusion rules.
    influence = vol_model.get_influence().summary_frame()
    influence.insert(0, "date", monthly.index.strftime("%Y-%m-%d"))
    influence.to_csv(
        TABLES / "monthly_ols_influence_diagnostics.csv",
        index=False,
    )
    influence.nlargest(10, "cooks_d").to_csv(
        TABLES / "monthly_ols_top_influential_observations.csv",
        index=False,
    )

    # Leave-one-out sensitivity check: refit the same specification after
    # excluding each month in turn. This is a diagnostic, not a replacement
    # for the full-sample estimate.
    leave_one_out_rows = []
    for omitted_date in monthly.index:
        loo_sample = monthly.drop(index=omitted_date)
        loo_model = fit_volatility_model(loo_sample)
        leave_one_out_rows.append({
            "omitted_month": omitted_date.strftime("%Y-%m-%d"),
            "lagged_volatility_coefficient": float(
                loo_model.params["lagged_volatility"]
            ),
            "hac_p_value": float(
                loo_model.pvalues["lagged_volatility"]
            ),
            "r_squared": float(loo_model.rsquared),
        })
    leave_one_out = pd.DataFrame(leave_one_out_rows)
    leave_one_out.to_csv(
        TABLES / "monthly_ols_leave_one_out.csv",
        index=False,
    )

    # 10. Research summary
    summary = {
        "sample_start": str(tsla.index.min().date()),
        "sample_end": str(tsla.index.max().date()),
        "daily_observations_after_cleaning": int(len(tsla)),
        "monthly_observations_in_volatility_model": int(len(monthly)),
        "ff3_daily_observations": int(len(ff_sample)),

        "volatility_model": {
            "r_squared": float(vol_model.rsquared),
            "adjusted_r_squared": float(vol_model.rsquared_adj),
            "lagged_volatility_coefficient": float(
                vol_model.params["lagged_volatility"]
            ),
            "lagged_volatility_p_value": float(
                vol_model.pvalues["lagged_volatility"]
            ),
            "hac_maxlags": 3,
        },

        "garch_model": garch_summary,
        "garch_diagnostics": garch_diagnostics,

        "volatility_model_comparison": (
            volatility_comparison.to_dict(orient="records")
        ),

        "out_of_sample_forecast_comparison": (
            oos_comparison.to_dict(orient="records")
        ),

        "ff3_model": {
            "r_squared": float(ff_model.rsquared),
            "adjusted_r_squared": float(ff_model.rsquared_adj),
            "coefficients": {
                k: float(v) for k, v in ff_model.params.items()
            },
            "p_values": {
                k: float(v) for k, v in ff_model.pvalues.items()
            },
            "hac_maxlags": 5,
        },

        "caveats": [
            "Historical sample ends on 2020-10-16; results are not current-market estimates.",
            "The monthly volatility measure is within-month daily-return standard deviation scaled by sqrt(21).",
            "The regressions are observational and do not establish causality.",
            "Out-of-sample variance is evaluated using squared daily returns as a proxy, not intraday realized variance.",
            "The uploaded source data provenance and redistribution rights must be verified before public GitHub publication.",
        ],
    }

    (TABLES / "research_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # 11. Save figures
    save_figures(tsla, monthly)

    # 12. Save regression summaries
    with open(
            TABLES / "model_summaries.txt",
            "w",
            encoding="utf-8",
    ) as f:
        f.write(
            "MONTHLY RETURN / LAGGED VOLATILITY MODEL (HAC SEs)\n"
        )
        f.write(vol_model.summary().as_text())

        f.write(
            "\n\nDAILY FAMA-FRENCH THREE-FACTOR MODEL (HAC SEs)\n"
        )
        f.write(ff_model.summary().as_text())

    # 13. Print final report
    print("\nResearch pipeline completed.")
    print(
        f"Sample: {summary['sample_start']} "
        f"to {summary['sample_end']}"
    )

    print(
        f"Daily observations: {len(tsla)} | "
        f"Monthly observations: {len(monthly)} | "
        f"FF3 observations: {len(ff_sample)}"
    )

    print(
        "Monthly lagged-vol coefficient: "
        f"{vol_model.params['lagged_volatility']:.6f} "
        f"(p={vol_model.pvalues['lagged_volatility']:.4g})"
    )

    print(f"FF3 R-squared: {ff_model.rsquared:.4f}")

    print(
        "GARCH(1,1) AIC:",
        round(garch_summary["aic"], 3),
        "convergence flag:",
        garch_summary["convergence_flag"],
    )

    print("\nAll research outputs have been saved.")


if __name__ == "__main__":
    main()
