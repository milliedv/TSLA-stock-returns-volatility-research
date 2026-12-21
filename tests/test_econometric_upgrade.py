from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import statsmodels.api as sm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnostics import diagnose_ols, calculate_vif
from volatility import (
    fit_garch,
    evaluate_out_of_sample_forecasts,
)
import tempfile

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
    def test_out_of_sample_forecasts(self):
        rng = np.random.default_rng(21)

        returns = pd.Series(
            rng.normal(0.0003, 0.015, 500),
            index=pd.bdate_range("2019-01-01", periods=500),
        )

        train_end = returns.index[349]

        with tempfile.TemporaryDirectory() as temp_dir:
            comparison, forecast_table = evaluate_out_of_sample_forecasts(
                returns,
                train_end=train_end,
                output_dir=temp_dir,
            )

        # Check that all three models are evaluated.
        self.assertEqual(len(comparison), 4)

        expected_models = {
            "GARCH(1,1)",
            "GJR-GARCH(1,1)",
            "EGARCH(1,1)",
            "21-day rolling variance",
        }
        self.assertEqual(set(comparison["model"]), expected_models)

        # Check the out-of-sample observations.
        self.assertEqual(len(forecast_table), 150)

        # Check forecast values.
        forecast_columns = [
            "GARCH(1,1)_forecast_variance",
            "GJR-GARCH(1,1)_forecast_variance",
            "EGARCH(1,1)_forecast_variance",
        ]

        for column in forecast_columns:
            self.assertIn(column, forecast_table.columns)
            self.assertTrue((forecast_table[column].dropna() > 0).all())

        benchmark_column = "21-day rolling variance"
        self.assertIn(benchmark_column, forecast_table.columns)
        benchmark_values = forecast_table[benchmark_column].dropna()
        self.assertEqual(len(benchmark_values), 130)
        self.assertTrue((benchmark_values > 0).all())

        # Check forecast dates are earlier than their target dates.
        self.assertIn("forecast_origin_date", forecast_table.columns)

        origin_dates = pd.to_datetime(
            forecast_table["forecast_origin_date"]
        )

        self.assertTrue(
            np.all(origin_dates.to_numpy() < forecast_table.index.to_numpy())
        )

        # Check evaluation metrics.
        self.assertTrue(np.isfinite(comparison["MSE"]).all())
        self.assertTrue(np.isfinite(comparison["QLIKE"]).all())
if __name__ == "__main__":
    unittest.main()
