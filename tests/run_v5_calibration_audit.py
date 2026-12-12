"""V5 calibration audit on the newest 365 days, with strict temporal isolation.

The newest holdout is not used for model selection or calibration. V5's base
model C is selected on an inner chronological split of pre-holdout training
data, refit on all training data, then calibrated on a later disjoint period.
"""
import json
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import brier_score_loss, log_loss
from ufc_v2 import _pipeline, _fit_calibrated
from ufc_v4 import V4_FEATURES, build_v4_chronological_rows
from ufc_v5 import V5Calibrators

BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
WINDOW_DAYS = 365
C_VALUES = (0.10, 0.25, 0.50, 1.0, 2.0)
BOOTSTRAP_REPS = 2000
SEED = 20261213


def read_csv(name):
    response = requests.get(f"{BASE}/{name}", timeout=90)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def metric_pack(y, probabilities):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    confidence = np.maximum(p, 1 - p)
    predicted = (p >= 0.5).astype(int)
    correct = (predicted == y).astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & ((p < high) if high < 1 else (p <= high))
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    confidence_edges = [0.50, 0.55, 0.60, 0.65, 0.70, 1.000001]
    confidence_labels = ["50-54.9%", "55-59.9%", "60-64.9%", "65-69.9%", "70%+"]
    confidence_bands = []
    for low, high, label in zip(confidence_edges[:-1], confidence_edges[1:], confidence_labels):
        mask = (confidence >= low) & (confidence < high)
        confidence_bands.append({
            "band": label, "fights": int(mask.sum()),
            "accuracy": round(float(correct[mask].mean()), 4) if mask.any() else None,
            "average_confidence": round(float(confidence[mask].mean()), 4) if mask.any() else None,
        })
    return {
        "fights": int(len(y)),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(
            0.5 * (correct[y == 1].mean() + (predicted[y == 0] == 0).mean())
        ),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece_10_bins": float(ece),
        "confidence_bands": confidence_bands,
    }


def choose_c_chronologically(train, features):
    dates = pd.Index(train.date.drop_duplicates().sort_values())
    if len(dates) < 10:
        raise ValueError("Not enough event dates for inner chronological C selection.")
    split = max(1, min(int(len(dates) * 0.80), len(dates) - 1))
    fit_end = dates[split - 1]
    inner_fit = train[train.date <= fit_end]
    inner_validation = train[train.date > fit_end]
    if inner_fit.empty or inner_validation.empty or inner_fit.target.nunique() != 2:
        raise ValueError("Inner model-selection split is invalid.")
    scores = []
    for c_value in C_VALUES:
        estimator = _pipeline(c_value).fit(inner_fit[features], inner_fit.target)
        p = np.clip(estimator.predict_proba(inner_validation[features])[:, 1], 1e-6, 1 - 1e-6)
        scores.append({
            "C": c_value,
            "log_loss": float(log_loss(inner_validation.target, p, labels=[0, 1])),
            "brier": float(brier_score_loss(inner_validation.target, p)),
        })
    chosen = min(scores, key=lambda row: (row["log_loss"], row["brier"]))["C"]
    return float(chosen), scores, str(fit_end.date()), int(len(inner_validation))


def bootstrap_difference(a, b, seed):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    delta = a - b
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPS)
    for i in range(BOOTSTRAP_REPS):
        samples[i] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def main():
    results, stats = read_csv("FightResults.csv"), read_csv("FightStats.csv")
    frame, _snapshot = build_v4_chronological_rows(results, stats)
    latest = frame.date.max().normalize()
    cutoff = latest - pd.Timedelta(days=WINDOW_DAYS)
    prior = frame[frame.date < cutoff].copy()
    recent = frame[frame.date >= cutoff].copy()
    if len(recent) < 200:
        raise ValueError(f"Recent holdout has only {len(recent)} fights; at least 200 are required.")

    dates = pd.Index(prior.date.drop_duplicates().sort_values())
    split = max(1, min(int(len(dates) * 0.80), len(dates) - 1))
    train_end = dates[split - 1]
    train = prior[prior.date <= train_end].copy()
    calibration = prior[prior.date > train_end].copy()
    if any(part.empty or part.target.nunique() != 2 for part in (train, calibration, recent)):
        raise ValueError("Train, calibration and recent holdout must each contain both classes.")

    chosen_c, c_scores, inner_fit_end, inner_validation_fights = choose_c_chronologically(train, V4_FEATURES)
    base_model = _pipeline(chosen_c).fit(train[V4_FEATURES], train.target)
    raw_cal = base_model.predict_proba(calibration[V4_FEATURES])[:, 1]
    calibrators = V5Calibrators().fit(raw_cal, calibration.target)
    raw_test = base_model.predict_proba(recent[V4_FEATURES])[:, 1]

    probabilities = {
        "v5_raw": calibrators.predict("raw", raw_test),
        "v5_platt": calibrators.predict("platt", raw_test),
        "v5_isotonic": calibrators.predict("isotonic", raw_test),
    }
    # Retain the existing V4 training/calibration pipeline as a benchmark.
    legacy_model, legacy_metrics = _fit_calibrated(train, calibration, recent, V4_FEATURES)
    probabilities["v4_existing_pipeline"] = legacy_model.predict_proba(recent[V4_FEATURES])[:, 1]

    y = recent.target.to_numpy(dtype=int)
    metrics = {name: metric_pack(y, p) for name, p in probabilities.items()}
    report = {
        "evaluation": "newest 365 days; all tuning and calibration precede the untouched holdout",
        "latest_source_event": str(latest.date()),
        "holdout_start": str(recent.date.min().date()),
        "holdout_end": str(recent.date.max().date()),
        "training_end": str(train.date.max().date()),
        "calibration_end": str(calibration.date.max().date()),
        "train_fights": int(len(train)),
        "calibration_fights": int(len(calibration)),
        "holdout_fights": int(len(recent)),
        "holdout_event_dates": int(recent.date.nunique()),
        "inner_model_selection_fit_end": inner_fit_end,
        "inner_model_selection_validation_fights": inner_validation_fights,
        "selected_C": chosen_c,
        "C_selection_scores": c_scores,
        "metrics": metrics,
        "paired_bootstrap_95pct_ci_vs_v4_existing": {
            name: {
                "brier_difference": bootstrap_difference((p - y) ** 2,
                    (probabilities["v4_existing_pipeline"] - y) ** 2, SEED + i),
                "log_loss_difference": bootstrap_difference(
                    -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1-y) * np.log(np.clip(1-p, 1e-6, 1-1e-6))),
                    -(y * np.log(np.clip(probabilities["v4_existing_pipeline"], 1e-6, 1-1e-6)) +
                      (1-y) * np.log(np.clip(1-probabilities["v4_existing_pipeline"], 1e-6, 1-1e-6))),
                    SEED + 100 + i),
            }
            for i, (name, p) in enumerate(probabilities.items()) if name != "v4_existing_pipeline"
        },
        "legacy_v4_metrics": legacy_metrics,
        "guardrail": "Calibration quality only. No betting ROI or profitability claim.",
    }
    print("UFC_V5_CALIBRATION_AUDIT_JSON=" + json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
