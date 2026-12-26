from __future__ import annotations

import unittest

import pandas as pd

from export_research_sqlite import drawdown_episodes, portfolio_components


class ResearchSqliteTest(unittest.TestCase):
    def test_drawdown_episode_detects_peak_trough_recovery(self) -> None:
        index = pd.period_range("2020-01", periods=6, freq="M")
        equity = pd.Series([1.0, 1.1, 1.0, 0.85, 1.05, 1.2], index=index)
        episodes = drawdown_episodes(equity)
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["peak_date"], "2020-02-01")
        self.assertEqual(episodes[0]["trough_date"], "2020-04-01")
        self.assertEqual(episodes[0]["recovery_date"], "2020-06-01")
        self.assertAlmostEqual(episodes[0]["max_drawdown"], 0.85 / 1.1 - 1.0)
        self.assertEqual(episodes[0]["recovered"], 1)

    def test_next_open_components_charge_turnover_and_match_returns(self) -> None:
        index = pd.period_range("2020-01", periods=4, freq="M")
        close = pd.DataFrame({"A": [100.0, 110.0, 121.0, 133.1]}, index=index)
        open_ = pd.DataFrame({"A": [100.0, 100.0, 110.0, 121.0]}, index=index)
        positions = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0]}, index=index)
        comp = portfolio_components(close, open_, positions, "next_open", 25.0)
        valid = comp["net"].dropna()
        self.assertEqual(len(valid), 2)
        self.assertAlmostEqual(float(comp["turnover"].iloc[1]), 1.0)
        self.assertAlmostEqual(
            float(valid.iloc[1]), (open_.iloc[2, 0] / open_.iloc[1, 0] - 1.0) - 0.0025
        )


if __name__ == "__main__":
    unittest.main()
