"""Structural validation for notebooks and generated research artifacts.

These checks do not rerun econometric models. They verify that committed
outputs retain the schema and temporal properties expected by the reports.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
NOTEBOOKS = ROOT / "notebooks"


class TestResearchArtifacts(unittest.TestCase):
    def test_diagnostics_notebook_is_valid_and_has_no_embedded_errors(self):
        notebook_path = NOTEBOOKS / "02_Econometric_Diagnostics_GARCH.ipynb"
        notebook = nbformat.read(notebook_path, as_version=4)
        nbformat.validate(notebook)

        self.assertGreaterEqual(len(notebook.cells), 8)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for cell in code_cells:
            for output in cell.get("outputs", []):
                self.assertNotEqual(
                    output.get("output_type"),
                    "error",
                    msg=f"Notebook contains an error output in cell: {cell.source[:100]}",
                )

    def test_notebook_inputs_exist_in_repository(self):
        required = [
            "regression_coefficients.csv",
            "ols_diagnostics.json",
            "ff3_vif.csv",
            "monthly_ols_influence_diagnostics.csv",
            "monthly_ols_leave_one_out.csv",
            "volatility_model_comparison.csv",
            "garch_diagnostics.json",
            "oos_forecast_comparison.csv",
            "oos_volatility_forecasts.csv",
        ]
        missing = [name for name in required if not (TABLES / name).is_file()]
        self.assertEqual(missing, [], msg=f"Missing notebook inputs: {missing}")

    def test_regression_and_sensitivity_output_schemas(self):
        coefficients = pd.read_csv(TABLES / "regression_coefficients.csv")
        required_coefficients = {
            "term", "coefficient", "robust_std_error", "t_statistic",
            "p_value", "ci_95_lower", "ci_95_upper", "model",
        }
        self.assertTrue(required_coefficients.issubset(coefficients.columns))
        self.assertTrue(coefficients[list(required_coefficients - {"term", "model"})].apply(
            pd.to_numeric, errors="coerce"
        ).notna().all().all())

        loo = pd.read_csv(TABLES / "monthly_ols_leave_one_out.csv")
        self.assertGreaterEqual(len(loo), 20)
        self.assertTrue({
            "omitted_month", "lagged_volatility_coefficient", "hac_p_value", "r_squared"
        }.issubset(loo.columns))
        self.assertTrue(
            pd.to_numeric(loo["lagged_volatility_coefficient"], errors="coerce").notna().all()
        )
        self.assertTrue(loo["hac_p_value"].between(0, 1).all())

    def test_forecast_outputs_are_aligned_and_causally_ordered(self):
        comparison = pd.read_csv(TABLES / "oos_forecast_comparison.csv")
        required_models = {
            "GARCH(1,1)", "GJR-GARCH(1,1)", "EGARCH(1,1)",
            "21-day rolling variance",
        }
        self.assertEqual(set(comparison["model"]), required_models)
        self.assertTrue(comparison[["MSE", "QLIKE"]].apply(
            pd.to_numeric, errors="coerce"
        ).notna().all().all())
        self.assertTrue((comparison[["MSE", "QLIKE"]] > 0).all().all())

        forecasts = pd.read_csv(
            TABLES / "oos_volatility_forecasts.csv",
            parse_dates=["date", "forecast_origin_date"],
        )
        self.assertEqual(len(forecasts), 453)
        self.assertTrue((forecasts["forecast_origin_date"] < forecasts["date"]).all())
        required_forecasts = {
            "actual_squared_return",
            "GARCH(1,1)_forecast_variance",
            "GJR-GARCH(1,1)_forecast_variance",
            "EGARCH(1,1)_forecast_variance",
            "21-day rolling variance",
        }
        self.assertTrue(required_forecasts.issubset(forecasts.columns))
        for column in required_forecasts - {"actual_squared_return"}:
            values = pd.to_numeric(forecasts[column], errors="coerce").dropna()
            self.assertTrue((values > 0).all(), msg=f"Non-positive values in {column}")

    def test_research_summary_matches_committed_sample_and_counts(self):
        summary = json.loads((TABLES / "research_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["sample_start"], "2010-06-29")
        self.assertEqual(summary["sample_end"], "2020-10-16")
        self.assertEqual(summary["monthly_observations_in_volatility_model"], 123)
        self.assertEqual(summary["ff3_daily_observations"], 2594)
        forecast_rows = summary["out_of_sample_forecast_comparison"]
        self.assertEqual(len(forecast_rows), 4)
        self.assertTrue(all(row["test_observations"] == 453 for row in forecast_rows))


if __name__ == "__main__":
    unittest.main()
