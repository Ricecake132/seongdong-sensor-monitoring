import unittest
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze import parse_sensor_time, true_runs
from verify import runs


class AnalysisHelpers(unittest.TestCase):
    def test_timestamp_formats(self):
        data = pd.Series(["2026-11-30_00:07:00", "2026-11-30_00-07-00", "invalid"])
        parsed = parse_sensor_time(data)
        self.assertEqual(parsed.iloc[0], parsed.iloc[1])
        self.assertTrue(pd.isna(parsed.iloc[2]))

    def test_runs_are_broken_by_missing_hour(self):
        idx = pd.date_range("2026-11-30", periods=7, freq="h")
        mask = pd.Series([True, True, False, True, True, True, False], index=idx)
        self.assertEqual([n for _, _, n in true_runs(mask)], [2, 3])
        self.assertEqual(runs([0, 1, 3, 4, 5]), [[0, 1], [3, 4, 5]])

    def test_runs_at_window_boundaries(self):
        idx = pd.date_range("2026-11-30", periods=25, freq="h")
        self.assertEqual(true_runs(pd.Series(True, index=idx))[0][2], 25)
        self.assertEqual(true_runs(pd.Series(False, index=idx)), [])


if __name__ == "__main__":
    unittest.main()
