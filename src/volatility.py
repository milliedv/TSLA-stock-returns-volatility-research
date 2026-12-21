"""GARCH conditional-volatility estimation for daily TSLA returns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from arch import arch_model

def fit_garch(returns: pd.Series, mean: str = "Constant", p: int = 1, q: int = 1, dist: str = "t"):
    """Fit GARCH to decimal returns; estimate on percent-scaled returns."""
    clean = pd.to_numeric(returns, errors="coerce").dropna().astype(float)
    if len(clean) < 100:
        raise ValueError("At least 100 non-missing daily returns are required.")
    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError("Returns must be finite.")
    result = arch_model(clean * 100, mean=mean, vol="GARCH", p=p, q=q, dist=dist, rescale=False).fit(disp="off", show_warning=False)
    conditional_vol = pd.Series(result.conditional_volatility / 100, index=clean.index, name="garch_conditional_volatility")
    return result, conditional_vol

def fit_garch_distribution_comparison(returns: pd.Series) -> pd.DataFrame:
    rows = []
    for distribution in ("normal", "t"):
        result, _ = fit_garch(returns, dist=distribution)
        rows.append({"distribution": distribution, "aic": float(result.aic), "bic": float(result.bic), "log_likelihood": float(result.loglikelihood), "convergence_flag": int(result.convergence_flag)})
    return pd.DataFrame(rows)

def save_garch_outputs(returns: pd.Series, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    result, volatility = fit_garch(returns, dist="t")
    comparison = fit_garch_distribution_comparison(returns)
    volatility.to_csv(output_dir / "garch_conditional_volatility.csv", header=True)
    comparison.to_csv(output_dir / "garch_distribution_comparison.csv", index=False)
    (output_dir / "garch_model_summary.txt").write_text(result.summary().as_text(), encoding="utf-8")
    summary = {"specification": "GARCH(1,1), constant mean, Student-t innovations", "observations": int(result.nobs), "aic": float(result.aic), "bic": float(result.bic), "log_likelihood": float(result.loglikelihood), "convergence_flag": int(result.convergence_flag), "parameters": {k: float(v) for k, v in result.params.items()}, "notes": ["Decimal returns are multiplied by 100 for estimation; conditional volatility is converted back to decimal units.", "AIC/BIC comparison is in-sample and is not forecast validation.", "Conditional volatility is not a guaranteed trading signal."]}
    (output_dir / "garch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
