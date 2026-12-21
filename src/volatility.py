
"""GARCH conditional-volatility estimation for daily TSLA returns."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_arch,
)


def fit_garch(
    returns: pd.Series,
    mean: str = "Constant",
    p: int = 1,
    q: int = 1,
    dist: str = "t",
):
    """
    Fit GARCH to decimal returns.

    Returns are scaled to percentage units for estimation.
    Conditional volatility is converted back to decimal units.
    """

    clean = pd.to_numeric(
        returns,
        errors="coerce",
    ).dropna().astype(float)

    clean = clean.sort_index()

    if len(clean) < 100:
        raise ValueError(
            "At least 100 non-missing daily returns are required."
        )

    if not clean.index.is_unique:
        raise ValueError("Return dates must be unique.")

    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError(
            "Returns must contain only finite values."
        )

    if p < 1 or q < 1:
        raise ValueError("GARCH p and q must be positive integers.")

    if dist not in {"normal", "t"}:
        raise ValueError(
            "Supported distributions are 'normal' and 't'."
        )

    result = arch_model(
        clean * 100,
        mean=mean,
        vol="GARCH",
        p=p,
        q=q,
        dist=dist,
        rescale=False,
    ).fit(
        disp="off",
        show_warning=False,
    )

    conditional_vol = pd.Series(
        result.conditional_volatility / 100,
        index=clean.index,
        name="garch_conditional_volatility",
    )

    return result, conditional_vol



def fit_garch_distribution_comparison(
    returns: pd.Series,
    student_t_result=None,
) -> pd.DataFrame:
    """Compare Normal and Student-t innovations for GARCH(1,1)."""

    rows = []

    if student_t_result is None:
        student_t_result, _ = fit_garch(
            returns,
            dist="t",
        )

    normal_result, _ = fit_garch(
        returns,
        dist="normal",
    )

    fitted_results = {
        "normal": normal_result,
        "t": student_t_result,
    }

    for distribution, result in fitted_results.items():
        rows.append({
            "distribution": distribution,
            "aic": float(result.aic),
            "bic": float(result.bic),
            "log_likelihood": float(result.loglikelihood),
            "convergence_flag": int(result.convergence_flag),
        })

    return pd.DataFrame(rows)




def save_garch_outputs(
    returns: pd.Series,
    output_dir: Path,
    fitted_result=None,
) -> dict:
    """Save baseline GARCH outputs and return model summary."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if fitted_result is None:
        result, volatility = fit_garch(
            returns,
            dist="t",
        )
    else:
        result = fitted_result

        clean = pd.to_numeric(
            returns,
            errors="coerce",
        ).dropna().sort_index()

        volatility = pd.Series(
            result.conditional_volatility / 100,
            index=clean.index,
            name="garch_conditional_volatility",
        )

    comparison = fit_garch_distribution_comparison(
        returns,
        student_t_result=result,
    )

    volatility.to_csv(
        output_dir / "garch_conditional_volatility.csv",
        header=True,
    )

    comparison.to_csv(
        output_dir / "garch_distribution_comparison.csv",
        index=False,
    )

    (output_dir / "garch_model_summary.txt").write_text(
        result.summary().as_text(),
        encoding="utf-8",
    )

    summary = {
        "specification": (
            "GARCH(1,1), constant mean, Student-t innovations"
        ),
        "observations": int(result.nobs),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "log_likelihood": float(result.loglikelihood),
        "convergence_flag": int(result.convergence_flag),
        "parameters": {
            key: float(value)
            for key, value in result.params.items()
        },
        "notes": [
            "Decimal returns are multiplied by 100 for estimation; "
            "conditional volatility is converted back to decimal units.",
            "AIC/BIC comparison is in-sample and is not forecast validation.",
            "Conditional volatility is not a guaranteed trading signal.",
        ],
    }

    (output_dir / "garch_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary



def diagnose_garch(result) -> dict:
    """
    Diagnose standardized residuals from a fitted GARCH model.
    """

    residuals = result.std_resid.dropna()

    lb_returns = acorr_ljungbox(
        residuals,
        lags=[10, 20],
        return_df=True
    )

    lb_squared = acorr_ljungbox(
        residuals ** 2,
        lags=[10, 20],
        return_df=True
    )

    arch_lm = het_arch(
        residuals,
        nlags=10
    )

    return {
        "ljung_box_standardized_residuals": {
            str(k): float(v)
            for k, v in lb_returns["lb_pvalue"].items()
        },
        "ljung_box_squared_residuals": {
            str(k): float(v)
            for k, v in lb_squared["lb_pvalue"].items()
        },
        "arch_lm": {
            "statistic": float(arch_lm[0]),
            "p_value": float(arch_lm[1])
        }
    }



def plot_garch_residual_diagnostics(result, output_dir="outputs/figures"):
    """
    Plot standardized GARCH residuals and Student-t Q-Q plot.
    Save both figures for research documentation.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    residuals = result.std_resid.dropna()

    # 1. Standardized residual time-series plot
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(residuals.index, residuals, linewidth=0.7)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.axhline(2, linestyle=":", linewidth=1)
    ax.axhline(-2, linestyle=":", linewidth=1)

    ax.set_title("GARCH(1,1) Standardized Residuals")
    ax.set_xlabel("Date")
    ax.set_ylabel("Standardized Residual")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output_path / "garch_standardized_residuals.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # 2. Q-Q plot against Student-t distribution
    nu = float(result.params["nu"])

    fig, ax = plt.subplots(figsize=(7, 7))

    stats.probplot(
        residuals,
        dist=stats.t,
        sparams=(nu,),
        plot=ax
    )

    ax.set_title(f"GARCH Standardized Residuals: Student-t Q-Q Plot (nu={nu:.2f})")
    ax.set_xlabel("Theoretical Student-t Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output_path / "garch_student_t_qq_plot.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("GARCH residual diagnostic plots saved successfully.")



def compare_volatility_models(returns):
    """
    Compare symmetric GARCH, asymmetric GJR-GARCH,
    and EGARCH models using Student-t innovations.

    Returns a comparison DataFrame and fitted model objects.
    """

    returns_pct = returns.dropna() * 100

    specifications = {
        "GARCH(1,1)": {
            "vol": "GARCH",
            "p": 1,
            "o": 0,
            "q": 1
        },
        "GJR-GARCH(1,1)": {
            "vol": "GARCH",
            "p": 1,
            "o": 1,
            "q": 1
        },
        "EGARCH(1,1)": {
            "vol": "EGARCH",
            "p": 1,
            "o": 1,
            "q": 1
        }
    }

    fitted_models = {}
    comparison_rows = []

    for model_name, specification in specifications.items():

        model = arch_model(
            returns_pct,
            mean="Constant",
            dist="t",
            **specification
        )

        result = model.fit(
            disp="off",
            show_warning=False
        )

        fitted_models[model_name] = result

        asymmetry_name = "gamma[1]"
        asymmetry_coefficient = result.params.get(
            asymmetry_name, float("nan")
        )
        asymmetry_pvalue = result.pvalues.get(
            asymmetry_name, float("nan")
        )

        comparison_rows.append({
            "model": model_name,
            "log_likelihood": result.loglikelihood,
            "AIC": result.aic,
            "BIC": result.bic,
            "convergence_flag": result.convergence_flag,
            "asymmetry_coefficient": asymmetry_coefficient,
            "asymmetry_pvalue": asymmetry_pvalue
        })

    comparison = pd.DataFrame(comparison_rows)

    comparison = comparison.sort_values(
        by="AIC"
    ).reset_index(drop=True)

    return comparison, fitted_models


def save_volatility_model_comparison(
    returns,
    output_dir="outputs/tables"
):
    """
    Save model comparison results without overwriting
    the existing baseline GARCH output files.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    comparison, fitted_models = compare_volatility_models(
        returns
    )

    comparison.to_csv(
        output_path / "volatility_model_comparison.csv",
        index=False
    )

    for model_name, result in fitted_models.items():

        safe_name = (
            model_name.lower()
            .replace("-", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(",", "")
        )

        with open(
            output_path / f"{safe_name}_summary.txt",
            "w",
            encoding="utf-8"
        ) as file:
            file.write(str(result.summary()))

    print("\nVolatility Model Comparison")
    print(comparison.to_string(index=False))
    print("\nComparison files saved successfully.")

    return comparison, fitted_models


def evaluate_out_of_sample_forecasts(
    returns,
    train_end="2018-12-31",
    output_dir="outputs/tables",
):
    """
    Evaluate one-step-ahead out-of-sample volatility forecasts.

    Parameters are estimated using the training sample only.
    Parameters remain fixed during the test period, while
    conditional variance forecasts update using newly observed returns.
    """

    returns = returns.dropna().sort_index()
    returns_pct = returns * 100

    split_date = pd.Timestamp(train_end)

    test_start_idx = returns.index.searchsorted(
        split_date,
        side="right",
    )

    if test_start_idx <= 0 or test_start_idx >= len(returns):
        raise ValueError("Invalid training and testing split.")

    test_returns = returns_pct.iloc[test_start_idx:]
    actual_variance = test_returns ** 2

    specifications = {
        "GARCH(1,1)": {
            "vol": "GARCH",
            "p": 1,
            "o": 0,
            "q": 1,
        },
        "GJR-GARCH(1,1)": {
            "vol": "GARCH",
            "p": 1,
            "o": 1,
            "q": 1,
        },
        "EGARCH(1,1)": {
            "vol": "EGARCH",
            "p": 1,
            "o": 1,
            "q": 1,
        },
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Establish and validate forecast-to-target date alignment.
    forecast_origins = returns.index[test_start_idx - 1:-1]

    if len(forecast_origins) != len(test_returns):
        raise ValueError(
            "Forecast origin dates do not match the test observations."
        )

    if not np.all(forecast_origins < test_returns.index):
        raise ValueError(
            "Forecast origin dates must precede their target dates."
        )

    results = []
    forecast_table = pd.DataFrame(index=test_returns.index)

    forecast_table["forecast_origin_date"] = [
        date.strftime("%Y-%m-%d")
        for date in forecast_origins
    ]

    # Simple rolling-variance benchmark. The one-day shift ensures that
    # the forecast for date t only uses returns observed through date t-1.
    rolling_variance = (
        returns_pct.shift(1)
        .rolling(window=21, min_periods=21)
        .var(ddof=1)
        .reindex(test_returns.index)
    )
    forecast_table["21-day rolling variance"] = rolling_variance

    benchmark_valid = (
        rolling_variance.notna()
        & actual_variance.notna()
        & (rolling_variance > 0)
    )
    benchmark_predicted = rolling_variance.loc[benchmark_valid]
    benchmark_actual = actual_variance.loc[benchmark_valid]
    results.append({
        "model": "21-day rolling variance",
        "MSE": float(np.mean((benchmark_actual - benchmark_predicted) ** 2)),
        "QLIKE": float(
            np.mean(
                np.log(benchmark_predicted)
                + benchmark_actual / benchmark_predicted
            )
        ),
        "test_observations": int(benchmark_valid.sum()),
        "convergence_flag": 0,
    })

    for model_name, specification in specifications.items():

        model = arch_model(
            returns_pct,
            mean="Constant",
            dist="t",
            **specification,
        )

        fitted = model.fit(
            last_obs=test_start_idx,
            disp="off",
            show_warning=False,
        )

        forecasts = fitted.forecast(
            horizon=1,
            start=test_start_idx - 1,
            align="origin",
            reindex=True,
        )

        # Extract one-step-ahead forecasts from their origin dates.
        predicted_variance = forecasts.variance.iloc[
            test_start_idx - 1:-1, 0
        ].copy()

        if len(predicted_variance) != len(test_returns):
            raise ValueError(
                f"{model_name}: Forecast count does not match "
                "test observations."
            )

        predicted_variance.index = test_returns.index

        valid = (
            predicted_variance.notna()
            & actual_variance.notna()
            & (predicted_variance > 0)
        )

        predicted = predicted_variance.loc[valid]
        actual = actual_variance.loc[valid]

        mse = np.mean((actual - predicted) ** 2)

        qlike = np.mean(
            np.log(predicted) + actual / predicted
        )

        results.append({
            "model": model_name,
            "MSE": float(mse),
            "QLIKE": float(qlike),
            "test_observations": int(valid.sum()),
            "convergence_flag": int(fitted.convergence_flag),
        })

        forecast_table[
            f"{model_name}_forecast_variance"
        ] = predicted_variance

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "QLIKE"
    ).reset_index(drop=True)

    comparison.to_csv(
        output_path / "oos_forecast_comparison.csv",
        index=False,
    )

    forecast_table["actual_squared_return"] = actual_variance

    forecast_table.to_csv(
        output_path / "oos_volatility_forecasts.csv",
        index_label="date",
    )

    print("\nOut-of-Sample Forecast Comparison")
    print(f"Training observations: {test_start_idx}")
    print(f"Testing observations: {len(test_returns)}")
    print(comparison.to_string(index=False))
    print("\nForecast outputs saved successfully.")

    return comparison, forecast_table


def plot_oos_forecast_comparison(
    forecast_file="outputs/tables/oos_volatility_forecasts.csv",
    output_dir="outputs/figures"
):
    """
    Visualise actual squared returns and forecast variance.
    A 20-day rolling average is used to make volatility
    patterns easier to compare.
    """

    forecast_path = Path(forecast_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(
        forecast_path,
        parse_dates=["date"],
        index_col="date"
    )

    data.index.name = "Date"

    columns = {
        "actual_squared_return": "Actual squared returns",
        "GARCH(1,1)_forecast_variance": "GARCH(1,1)",
        "GJR-GARCH(1,1)_forecast_variance": "GJR-GARCH(1,1)",
        "EGARCH(1,1)_forecast_variance": "EGARCH(1,1)",
        "21-day rolling variance": "21-day rolling variance benchmark"
    }

    missing_columns = [
        col for col in columns if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in forecast file: {missing_columns}"
        )

    fig, ax = plt.subplots(figsize=(14, 6))

    for column, label in columns.items():
        smoothed = data[column].rolling(
            window=20,
            min_periods=20
        ).mean()

        ax.plot(
            smoothed.index,
            smoothed,
            linewidth=1.5,
            label=label
        )

    ax.set_title(
        "TSLA Out-of-Sample Volatility Forecast Comparison"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("20-Day Rolling Average Variance Proxy ((%)²)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path / "oos_volatility_forecast_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        "Forecast comparison chart saved successfully:"
        "\noutputs/figures/oos_volatility_forecast_comparison.png"
    )
