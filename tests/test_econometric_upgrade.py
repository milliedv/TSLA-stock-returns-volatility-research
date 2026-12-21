from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import statsmodels.api as sm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnostics import diagnose_ols, calculate_vif
from volatility import fit_garch

class TestEconometricUpgrade(unittest.TestCase):
    def test_diagnostics(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame({"x1": rng.normal(size=180), "x2": rng.normal(size=180)})
        exog = sm.add_constant(x)
        model = sm.OLS(0.3 + 0.5*x.x1 - 0.2*x.x2 + rng.normal(size=180), exog).fit()
        result = diagnose_ols(model, exog, bg_lags=4)
        self.assertIn("breusch_pagan", result)
        self.assertIn("breusch_godfrey", result)
        self.assertIn("jarque_bera", result)
        self.assertIn("ramsey_reset", result)
    def test_vif(self):
        rng = np.random.default_rng(7)
        vif = calculate_vif(sm.add_constant(pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})))
        self.assertEqual(len(vif), 2)
        self.assertTrue(np.isfinite(vif.vif).all())
    def test_garch(self):
        rng = np.random.default_rng(9)
        returns = pd.Series(rng.normal(0.0003, 0.015, 350), index=pd.bdate_range("2019-01-01", periods=350))
        _, vol = fit_garch(returns)
        self.assertEqual(len(vol), len(returns))
        self.assertTrue((vol > 0).all())

if __name__ == "__main__":
    unittest.main()
