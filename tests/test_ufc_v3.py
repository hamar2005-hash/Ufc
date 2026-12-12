import unittest
import pandas as pd

from ufc_v2 import build_v2_chronological_rows
from ufc_v3 import V3_FEATURES, add_debut_features, predict_v3_matchups


class TestUFCV3DebutHandling(unittest.TestCase):
    def setUp(self):
        self.results = pd.DataFrame([
            {"Date": "01/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Bravo", "Result": 1, "Method": "KO/TKO"},
            {"Date": "08/01/2020", "Fighter 1": "Alpha", "Fighter 2": "Charlie", "Result": 2, "Method": "Decision"},
            {"Date": "15/01/2020", "Fighter 1": "Bravo", "Fighter 2": "Charlie", "Result": 1, "Method": "Submission"},
        ])

    def test_both_debutants_flagged_before_first_event(self):
        frame, _ = build_v2_chronological_rows(self.results)
        frame = add_debut_features(frame)
        first = frame.iloc[0]
        self.assertEqual(first["debut_status_diff"], 0.0)
        self.assertEqual(first["both_debuting"], 1.0)

    def test_one_debutant_flagged_after_prior_fight(self):
        frame, _ = build_v2_chronological_rows(self.results)
        frame = add_debut_features(frame)
        later = frame[frame.date == pd.Timestamp("2020-01-08")].iloc[0]
        self.assertEqual(later["debut_status_diff"], -1.0)
        self.assertEqual(later["both_debuting"], 0.0)

    def test_v3_feature_set_removes_known_redundant_fields(self):
        self.assertNotIn("wins_diff", V3_FEATURES)
        self.assertNotIn("recent5_diff", V3_FEATURES)
        self.assertNotIn("recent10_diff", V3_FEATURES)
        self.assertIn("debut_status_diff", V3_FEATURES)
        self.assertIn("both_debuting", V3_FEATURES)


if __name__ == "__main__":
    unittest.main()
