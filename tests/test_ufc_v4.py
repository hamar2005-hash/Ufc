import unittest
import pandas as pd

from ufc_v4 import (
    STAT_METRICS, V4_FEATURES, build_v4_chronological_rows,
    _normalise_stats,
)


def stats_row(name, date, landed=10, absorbed=5, td_attempts=2, got_taken=0, time=300):
    return {
        "Name": name, "Date": date, "Time": time,
        "Knockdowns": 1, "Sig Strikes Landed": landed,
        "Sig Strikes Attempted": 20, "Sig Strikes Absorbed": absorbed,
        "Takedowns": 1, "Takedown Attempts": td_attempts,
        "Got Taken Down": got_taken, "Submission Attempts": 1,
        "Clinch Strikes": 2, "Ground Strikes": 3,
    }


class TestUFCV4Chronology(unittest.TestCase):
    def setUp(self):
        self.results = pd.DataFrame([
            {"Date": "01/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Bravo", "Result": 1, "Method": "KO/TKO"},
            {"Date": "01/01/2020", "Fighter 1": "Charlie", "Fighter 2": "Delta", "Result": 2, "Method": "Decision"},
            {"Date": "08/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Charlie", "Result": 1, "Method": "Decision"},
        ])
        self.stats = pd.DataFrame([
            stats_row("Alpha", "01/01/2020", landed=90),
            stats_row("Bravo", "01/01/2020", landed=10),
            stats_row("Charlie", "01/01/2020", landed=40),
            stats_row("Delta", "01/01/2020", landed=20),
            stats_row("Alpha", "08/01/2020", landed=1),
            stats_row("Charlie", "08/01/2020", landed=100),
        ])

    def test_first_event_has_no_prior_stat_features(self):
        frame, _ = build_v4_chronological_rows(self.results, self.stats)
        first = frame[frame.date == pd.Timestamp("2020-01-01")]
        self.assertTrue((first["sig_landed_per_min_diff"] == 0).all())

    def test_same_day_results_do_not_leak_between_bouts(self):
        frame, _ = build_v4_chronological_rows(self.results, self.stats)
        first_day = frame[frame.date == pd.Timestamp("2020-01-01")]
        self.assertEqual(len(first_day), 2)
        # Charlie's stats from the other bout on the same date cannot influence
        # their feature row for that date.
        charlie_bout = first_day[first_day.fighter1 == "Charlie"].iloc[0]
        self.assertEqual(charlie_bout["sig_landed_per_min_diff"], 0.0)

    def test_prior_event_stats_are_available_next_event(self):
        frame, _ = build_v4_chronological_rows(self.results, self.stats)
        later = frame[frame.date == pd.Timestamp("2020-01-08")].iloc[0]
        self.assertNotEqual(later["sig_landed_per_min_diff"], 0.0)

    def test_features_include_striking_and_grappling(self):
        for name in ("sig_landed_per_min_diff", "knockdowns_per_15_diff",
                     "takedown_defence_diff", "submission_attempts_per_15_diff"):
            self.assertIn(name, V4_FEATURES)

    def test_duplicate_stat_keys_are_rejected(self):
        duplicate = pd.concat([self.stats, self.stats.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            _normalise_stats(duplicate)


if __name__ == "__main__":
    unittest.main()
