"""Isolated V5 probability calibration challengers for the UFC V4 feature set.

The base classifier is selected using an inner chronological split, refit on
all pre-calibration data, then calibrated on a separate later period.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPSILON = 1e-6


def _safe_probability(values):
    return np.clip(np.asarray(values, dtype=float), EPSILON, 1.0 - EPSILON)


def _logit(values):
    p = _safe_probability(values)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


class V5Calibrators:
    """Fit Platt and isotonic maps on held-out chronological calibration data."""

    def __init__(self):
        self.platt = None
        self.isotonic = None

    def fit(self, raw_probabilities, targets):
        raw = _safe_probability(raw_probabilities)
        y = np.asarray(targets, dtype=int)
        if len(raw) != len(y) or len(y) < 30 or np.unique(y).size != 2:
            raise ValueError("Calibration needs at least 30 aligned fights and both winner classes.")
        logits = _logit(raw)
        self.platt = LogisticRegression(C=1e6, max_iter=2000).fit(logits, y)
        self.isotonic = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
        return self

    def predict(self, method, raw_probabilities):
        raw = _safe_probability(raw_probabilities)
        if method == "raw":
            return raw
        if method == "platt":
            if self.platt is None:
                raise RuntimeError("Platt calibrator has not been fitted.")
            return _safe_probability(self.platt.predict_proba(_logit(raw))[:, 1])
        if method == "isotonic":
            if self.isotonic is None:
                raise RuntimeError("Isotonic calibrator has not been fitted.")
            return _safe_probability(self.isotonic.predict(raw))
        raise ValueError(f"Unknown calibration method: {method}")
