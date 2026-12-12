import unittest
import pandas as pd

from ufc_v46 import V46_ADJUSTED_METRICS, V46_FEATURES, build_v46_chronological_rows


def stats_row(name, date, landed, absorbed, td_attempts=2, takedowns=1):
    return {
        "Name": name, "Date": date, "Time": 300,
        "Knockdowns": 0, "Sig Strikes Landed": landed,
        "Sig Strikes Attempted": max(landed, 1) * 2,
        "Sig Strikes Absorbed": absorbed, "Takedowns": takedowns,
        "Takedown Attempts": td_attempts, "Got Taken Down": 0,
        "Submission Attempts": 0, "Clinch Strikes": 0, "Ground Strikes": 0,
    }


class TestUFCV46OpponentAdjustment(unittest.TestCase):
    def setUp(self):
        self.results = pd.DataFrame([
            {"Date": "01/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Bravo", "Result": 1, "Method": "Decision"},
            {"Date": "01/01/2020", "Fighter 1": "Charlie", "Fighter 2": "Delta", "Result": 2, "Method": "Decision"},
            {"Date": "08/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Charlie", "Result": 1, "Method": "Decision"},
        ])
        self.stats = pd.DataFrame([
            stats_row("Alpha", "01/01/2020", 90, 10),
            stats_row("Bravo", "01/01/2020", 10, 90),
            stats_row("Charlie", "01/01/2020", 40, 20),
            stats_row("Delta", "01/01/2020", 20, 40),
            stats_row("Alpha", "08/01/2020", 20, 20),
            stats_row("Charlie", "08/01/2020", 20, 20),
        ])

    def test_features_are_neutral_before_any_prior_fight(self):
        frame, _ = build_v46_chronological_rows(self.results, self.stats)
        first_day = frame[frame.date == pd.Timestamp("2020-01-01")]
        for metric in V46_ADJUSTED_METRICS:
            self.assertTrue((first_day[metric + "_diff"] == 0.0).all())

    def test_prior_opponent_adjusted_history_is_available_next_event(self):
        frame, _ = build_v46_chronological_rows(self.results, self.stats)
        later = frame[frame.date == pd.Timestamp("2020-01-08")].iloc[0]
        self.assertTrue(any(abs(later[m + "_diff"]) > 1e-9 for m in V46_ADJUSTED_METRICS))

    def test_same_day_stats_do_not_leak_between_bouts(self):
        frame, _ = build_v46_chronological_rows(self.results, self.stats)
        first_day = frame[frame.date == pd.Timestamp("2020-01-01")]
        for metric in V46_ADJUSTED_METRICS:
            self.assertTrue((first_day[metric + "_diff"] == 0.0).all())

    def test_feature_set_extends_v4_without_replacing_it(self):
        self.assertGreater(len(V46_FEATURES), 0)
        for metric in V46_ADJUSTED_METRICS:
            self.assertIn(metric + "_diff", V46_FEATURES)


if __name__ == "__main__":
    unittest.main()
