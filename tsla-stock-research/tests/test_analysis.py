from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_tsla, build_monthly

class TestTSLAResearchPipeline(unittest.TestCase):
    def test_daily_data_is_sorted_and_unique(self):
        df = load_tsla(ROOT / "data" / "tsla_prc.csv")
        self.assertTrue(df.index.is_monotonic_increasing)
        self.assertFalse(df.index.has_duplicates)
        self.assertTrue((df["Adj Close"] > 0).all())

    def test_monthly_metrics_have_lagged_volatility(self):
        daily = load_tsla(ROOT / "data" / "tsla_prc.csv")
        monthly = build_monthly(daily)
        self.assertIn("monthly_return", monthly.columns)
        self.assertIn("monthly_volatility", monthly.columns)
        self.assertIn("lagged_volatility", monthly.columns)
        self.assertTrue(monthly[["monthly_return", "monthly_volatility", "lagged_volatility"]].notna().all().all())

if __name__ == "__main__":
    unittest.main()
