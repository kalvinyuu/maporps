from __future__ import annotations

import unittest

import pandas as pd

from research_point_in_time import membership_matrix


class PointInTimeTest(unittest.TestCase):
    def test_membership_uses_latest_snapshot_not_future(self) -> None:
        dates = pd.DatetimeIndex(["2020-01-01", "2020-06-01"])
        sets = [{"AAA"}, {"BBB"}]
        index = pd.period_range("2020-01", periods=6, freq="M")
        mask = membership_matrix(dates, sets, index, pd.Index(["AAA", "BBB"]))
        self.assertTrue(bool(mask.loc[pd.Period("2020-01", "M"), "AAA"]))
        self.assertFalse(bool(mask.loc[pd.Period("2020-01", "M"), "BBB"]))
        self.assertTrue(bool(mask.loc[pd.Period("2020-05", "M"), "AAA"]))
        self.assertFalse(bool(mask.loc[pd.Period("2020-05", "M"), "BBB"]))
        self.assertTrue(bool(mask.loc[pd.Period("2020-06", "M"), "BBB"]))
        self.assertFalse(bool(mask.loc[pd.Period("2020-06", "M"), "AAA"]))


if __name__ == "__main__":
    unittest.main()
