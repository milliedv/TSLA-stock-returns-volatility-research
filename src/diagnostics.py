
"""Econometric diagnostics for TSLA OLS specifications."""

import numpy as np
import pandas as pd

from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    acorr_breusch_godfrey,
    linear_reset,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera, durbin_watson


def diagnose_ols(
    model,
    exog: pd.DataFrame,
    bg_lags: int = 5,
) -> dict:
    """
    Perform econometric diagnostic tests for an OLS model.

    Tests:
    - Durbin-Watson
    - Breusch-Pagan
    - Breusch-Godfrey
    - Jarque-Bera
    - Ramsey RESET
    """

    if bg_lags < 1:
        raise ValueError("bg_lags must be at least 1.")

    resid = np.asarray(model.resid, dtype=float)
    exog_array = np.asarray(exog, dtype=float)

    if not np.isfinite(resid).all():
        raise ValueError("Model residuals contain missing or infinite values.")

    if not np.isfinite(exog_array).all():
        raise ValueError("Exogenous variables contain missing or infinite values.")

    if len(resid) != len(exog_array):
        raise ValueError(
            "Residuals and exogenous variables must have matching observations."
        )

    # Heteroskedasticity test
    bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(
        resid,
        exog_array,
    )

    # Serial correlation test
    bg_lm, bg_p, bg_f, bg_fp = acorr_breusch_godfrey(
        model,
        nlags=bg_lags,
        result_object=False,
    )

    # Residual normality test
    jb, jb_p, skew, kurtosis = jarque_bera(resid)

    # Functional form specification test
    reset = linear_reset(
        model,
        power=2,
        use_f=True,
    )

    return {
        "n_observations": int(model.nobs),

        "durbin_watson": float(durbin_watson(resid)),

        "breusch_pagan": {
            "lm_stat": float(bp_lm),
            "lm_p_value": float(bp_p),
            "f_stat": float(bp_f),
            "f_p_value": float(bp_fp),
        },

        "breusch_godfrey": {
    "lags": int(bg_lags),
    "lm_stat": float(bg_lm),
    "lm_p_value": float(bg_p),
    "f_stat": float(bg_f),
    "f_p_value": float(bg_fp),
},

        "jarque_bera": {
            "stat": float(jb),
            "p_value": float(jb_p),
            "skew": float(skew),
            "kurtosis": float(kurtosis),
        },

        "ramsey_reset": {
            "f_stat": float(reset.fvalue),
            "p_value": float(reset.pvalue),
        },
    }


def calculate_vif(exog: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Variance Inflation Factors for explanatory variables.

    The intercept column is excluded from the calculation.
    """

    if not isinstance(exog, pd.DataFrame):
        raise TypeError("exog must be a pandas DataFrame.")

    x = exog.drop(
        columns=["const"],
        errors="ignore",
    ).astype(float)

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError(
            "Exogenous variables contain missing or infinite values."
        )

    if x.shape[1] == 0:
        return pd.DataFrame(
            columns=["variable", "vif"]
        )

    if (x.nunique() <= 1).any():
        raise ValueError(
            "VIF cannot be reliably calculated for constant variables."
        )

    if x.shape[1] == 1:
        return pd.DataFrame({
            "variable": x.columns,
            "vif": [1.0],
        })

    vif_values = [
        variance_inflation_factor(
            x.to_numpy(),
            i,
        )
        for i in range(x.shape[1])
    ]

    return pd.DataFrame({
        "variable": x.columns,
        "vif": vif_values,
    })
