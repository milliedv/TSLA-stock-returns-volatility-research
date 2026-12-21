"""Econometric diagnostics for TSLA OLS specifications."""
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera, durbin_watson

def diagnose_ols(model, exog: pd.DataFrame, bg_lags: int = 5) -> dict:
    resid = np.asarray(model.resid)
    bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(resid, exog)
    bg_lm, bg_p, bg_f, bg_fp = acorr_breusch_godfrey(model, nlags=bg_lags)
    jb, jb_p, skew, kurtosis = jarque_bera(resid)
    reset = linear_reset(model, power=2, use_f=True)
    return {
        "n_observations": int(model.nobs),
        "durbin_watson": float(durbin_watson(resid)),
        "breusch_pagan": {"lm_stat": float(bp_lm), "lm_p_value": float(bp_p), "f_stat": float(bp_f), "f_p_value": float(bp_fp)},
        "breusch_godfrey": {"lags": int(bg_lags), "lm_stat": float(bg_lm), "lm_p_value": float(bg_p), "f_stat": float(bg_f), "f_p_value": float(bg_fp)},
        "jarque_bera": {"stat": float(jb), "p_value": float(jb_p), "skew": float(skew), "kurtosis": float(kurtosis)},
        "ramsey_reset": {"f_stat": float(reset.fvalue), "p_value": float(reset.pvalue)}
    }

def calculate_vif(exog: pd.DataFrame) -> pd.DataFrame:
    x = exog.drop(columns=["const"], errors="ignore").astype(float)
    if x.shape[1] < 2:
        return pd.DataFrame({"variable": x.columns, "vif": [1.0] * x.shape[1]})
    return pd.DataFrame({"variable": x.columns, "vif": [variance_inflation_factor(x.to_numpy(), i) for i in range(x.shape[1])]})
