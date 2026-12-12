import unittest
import numpy as np

from ufc_v5 import V5Calibrators


class TestV5Calibration(unittest.TestCase):
    def setUp(self):
        self.raw = np.linspace(0.1, 0.9, 120)
        self.y = (self.raw > 0.52).astype(int)

    def test_all_methods_return_bounded_probabilities(self):
        calibrators = V5Calibrators().fit(self.raw, self.y)
        for method in ("raw", "platt", "isotonic"):
            result = calibrators.predict(method, self.raw)
            self.assertEqual(result.shape, self.raw.shape)
            self.assertTrue(np.all(result > 0))
            self.assertTrue(np.all(result < 1))

    def test_calibration_requires_both_classes_and_minimum_rows(self):
        with self.assertRaises(ValueError):
            V5Calibrators().fit([0.2, 0.3], [0, 0])

    def test_unknown_method_fails_loudly(self):
        calibrators = V5Calibrators().fit(self.raw, self.y)
        with self.assertRaises(ValueError):
            calibrators.predict("magic", self.raw)


if __name__ == "__main__":
    unittest.main()
