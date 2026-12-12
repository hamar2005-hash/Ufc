"""Strict two-window V4.6 opponent-adjustment audit against V4."""
import json
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from ufc_v2 import _fit_calibrated
from ufc_v4 import V4_FEATURES
from ufc_v46 import V46_FEATURES, build_v46_chronological_rows

BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
HOLDOUTS = (
    ("prior_year", pd.Timestamp("2024-11-22"), pd.Timestamp("2025-11-21")),
    ("latest_year", pd.Timestamp("2025-11-22"), pd.Timestamp("2026-11-21")),
)
BOOTSTRAP_REPS = 2000
SEED = 20261216


def read_csv(name):
    response = requests.get(f"{BASE}/{name}", timeout=90)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def pack(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= 0.5).astype(int)
    confidence = np.maximum(p, 1 - p)
    bands = []
    edges = (0.50, 0.55, 0.60, 0.65, 0.70, 1.000001)
    labels = ("50-54.9%", "55-59.9%", "60-64.9%", "65-69.9%", "70%+")
    for lo, hi, label in zip(edges[:-1], edges[1:], labels):
        mask = (confidence >= lo) & (confidence < hi)
        bands.append({
            "band": label, "fights": int(mask.sum()),
            "accuracy": float((pred[mask] == y[mask]).mean()) if mask.any() else None,
            "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
        })
    return {
        "fights": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "confidence_bands": bands,
    }


def paired_ci(v46, v4, metric, seed):
    rng = np.random.default_rng(seed)
    delta = np.asarray(v46, dtype=float) - np.asarray(v4, dtype=float)
    draws = np.empty(BOOTSTRAP_REPS)
    for i in range(BOOTSTRAP_REPS):
        draws[i] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def run_fold(frame, name, start, end):
    prior = frame[frame.date < start].copy()
    holdout = frame[(frame.date >= start) & (frame.date <= end)].copy()
    dates = pd.Index(prior.date.drop_duplicates().sort_values())
    if len(holdout) < 200 or holdout.target.nunique() != 2 or len(dates) < 20:
        raise ValueError(f"{name} has insufficient holdout or training data.")
    split = max(1, min(int(len(dates) * 0.80), len(dates) - 1))
    train_end = dates[split - 1]
    train = prior[prior.date <= train_end].copy()
    calibration = prior[prior.date > train_end].copy()
    if any(part.empty or part.target.nunique() != 2 for part in (train, calibration, holdout)):
        raise ValueError(f"{name} partitions must contain both outcome classes.")

    v4_model, v4_fit_metrics = _fit_calibrated(train, calibration, holdout, V4_FEATURES)
    v46_model, v46_fit_metrics = _fit_calibrated(train, calibration, holdout, V46_FEATURES)
    y = holdout.target.to_numpy(dtype=int)
    p4 = np.clip(v4_model.predict_proba(holdout[V4_FEATURES])[:, 1], 1e-6, 1 - 1e-6)
    p46 = np.clip(v46_model.predict_proba(holdout[V46_FEATURES])[:, 1], 1e-6, 1 - 1e-6)
    acc4 = ((p4 >= 0.5) == y).astype(float)
    acc46 = ((p46 >= 0.5) == y).astype(float)
    brier4, brier46 = (p4 - y) ** 2, (p46 - y) ** 2
    ll4 = -(y * np.log(p4) + (1-y) * np.log(1-p4))
    ll46 = -(y * np.log(p46) + (1-y) * np.log(1-p46))
    return {
        "window": name,
        "actual_holdout_start": str(holdout.date.min().date()),
        "actual_holdout_end": str(holdout.date.max().date()),
        "holdout_fights": int(len(holdout)),
        "event_dates": int(holdout.date.nunique()),
        "training_end": str(train.date.max().date()),
        "calibration_end": str(calibration.date.max().date()),
        "train_fights": int(len(train)),
        "calibration_fights": int(len(calibration)),
        "metrics": {"v4": pack(y, p4), "v4_6": pack(y, p46)},
        "paired_bootstrap_95pct_ci_v46_minus_v4": {
            "accuracy": paired_ci(acc46, acc4, "accuracy", SEED + len(y)),
            "brier": paired_ci(brier46, brier4, "brier", SEED + 1 + len(y)),
            "log_loss": paired_ci(ll46, ll4, "log_loss", SEED + 2 + len(y)),
        },
        "fit_pipeline_metrics": {"v4": v4_fit_metrics, "v4_6": v46_fit_metrics},
    }


def main():
    results = read_csv("FightResults.csv")
    stats = read_csv("FightStats.csv")
    frame, _snapshot = build_v46_chronological_rows(results, stats)
    frame["date"] = pd.to_datetime(frame.date).dt.normalize()
    report = {
        "experiment": "V4.6 opponent-adjusted historical performance",
        "features_added": V46_FEATURES[len(V4_FEATURES):],
        "method": "Historical striking output is normalized against opponents' prior strike allowance/output; takedown accuracy is normalized against opponents' prior takedown defence. Adjusted bout performances enter history only after all same-date features are built.",
        "holdouts": [run_fold(frame, name, start, end) for name, start, end in HOLDOUTS],
        "guardrail": "Predictive validation only; no betting ROI or profitability claim.",
    }
    print("UFC_V46_AUDIT_JSON=" + json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
