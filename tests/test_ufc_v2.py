import unittest
import pandas as pd

from ufc_v2 import V2_FEATURES, build_v2_chronological_rows


class TestUFCV2Chronology(unittest.TestCase):
    def setUp(self):
        self.results = pd.DataFrame([
            {"Date": "01/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Bravo", "Result": 1, "Method": "KO/TKO"},
            {"Date": "01/01/2020", "Fighter 1": "Charlie", "Fighter 2": "Delta", "Result": 2, "Method": "Decision"},
            {"Date": "08/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Charlie", "Result": 2, "Method": "Submission"},
            {"Date": "08/01/2020", "Fighter 1": "Bravo", "Fighter 2": "Delta", "Result": 1, "Method": "Decision"},
            {"Date": "15/01/2020", "Fighter 1": "Bravo", "Fighter 2": "Charlie", "Result": 2, "Method": "Decision"},
            {"Date": "22/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Charlie", "Result": 1, "Method": "KO/TKO"},
        ])

    def test_event_order_does_not_change_same_day_features(self):
        original, _ = build_v2_chronological_rows(self.results)
        shuffled, _ = build_v2_chronological_rows(self.results.sample(frac=1, random_state=7))
        cols = ["fighter1", "fighter2"] + V2_FEATURES
        left = original[cols].sort_values(["fighter1", "fighter2"]).reset_index(drop=True)
        right = shuffled[cols].sort_values(["fighter1", "fighter2"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)

    def test_first_event_features_are_neutral_before_any_results(self):
        frame, _ = build_v2_chronological_rows(self.results)
        first_event = frame[frame["date"] == pd.Timestamp("2020-01-01")]
        for feature in V2_FEATURES:
            self.assertTrue((first_event[feature] == 0).all(), feature)

    def test_method_elo_form_and_opponent_quality_update_for_later_events(self):
        frame, _ = build_v2_chronological_rows(self.results)
        later = frame[frame["date"] == pd.Timestamp("2020-01-08")]
        self.assertTrue(later["recent5_diff"].abs().gt(0).any())
        self.assertTrue(later["ko_elo_diff"].abs().gt(0).any())
        later_opponent_quality = frame[frame["date"] == pd.Timestamp("2020-01-22")]
        self.assertTrue(later_opponent_quality["opponent_quality_diff"].abs().gt(0).any())


if __name__ == "__main__":
    unittest.main()
