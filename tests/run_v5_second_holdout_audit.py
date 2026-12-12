"""Independent V5 raw-probability validation on the prior 365-day window.

This holdout (2024-11-22 through 2025-11-21) is separate from the original
V5 audit holdout (2025-11-22 through 2026-11-21). Model selection and
calibration use only fights dated before 2024-11-22.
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
HOLDOUT_START = pd.Timestamp("2024-11-22")
HOLDOUT_END = pd.Timestamp("2025-11-21")
C_VALUES = (0.10, 0.25, 0.50, 1.0, 2.0)
BOOTSTRAP_REPS = 2000
SEED = 20261214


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
    bands = []
    for low, high, label in zip(confidence_edges[:-1], confidence_edges[1:], confidence_labels):
        mask = (confidence >= low) & (confidence < high)
        bands.append({
            "band": label, "fights": int(mask.sum()),
            "accuracy": round(float(correct[mask].mean()), 4) if mask.any() else None,
            "average_confidence": round(float(confidence[mask].mean()), 4) if mask.any() else None,
        })
    return {
        "fights": int(len(y)),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(0.5 * (
            correct[y == 1].mean() + (predicted[y == 0] == 0).mean()
        )),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece_10_bins": float(ece),
        "confidence_bands": bands,
    }


def choose_c_chronologically(train):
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
        estimator = _pipeline(c_value).fit(inner_fit[V4_FEATURES], inner_fit.target)
        p = np.clip(estimator.predict_proba(inner_validation[V4_FEATURES])[:, 1], 1e-6, 1 - 1e-6)
        scores.append({
            "C": c_value,
            "log_loss": float(log_loss(inner_validation.target, p, labels=[0, 1])),
            "brier": float(brier_score_loss(inner_validation.target, p)),
        })
    chosen = min(scores, key=lambda row: (row["log_loss"], row["brier"]))["C"]
    return float(chosen), scores, str(fit_end.date()), int(len(inner_validation))


def bootstrap_difference(a, b, seed):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPS)
    for i in range(BOOTSTRAP_REPS):
        samples[i] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def main():
    results, stats = read_csv("FightResults.csv"), read_csv("FightStats.csv")
    frame, _snapshot = build_v4_chronological_rows(results, stats)
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()

    trainable = frame[frame.date < HOLDOUT_START].copy()
    holdout = frame[(frame.date >= HOLDOUT_START) & (frame.date <= HOLDOUT_END)].copy()
    if len(holdout) < 200:
        raise ValueError(f"Second holdout has only {len(holdout)} fights; at least 200 are required.")
    if holdout.empty or holdout.target.nunique() != 2:
        raise ValueError("Second holdout must contain both outcome classes.")
    if trainable.empty or trainable.target.nunique() != 2:
        raise ValueError("Pre-holdout training data must contain both outcome classes.")
    if holdout.date.max() >= pd.Timestamp("2025-11-22"):
        raise ValueError("Second holdout overlaps the original V5 holdout.")

    dates = pd.Index(trainable.date.drop_duplicates().sort_values())
    split = max(1, min(int(len(dates) * 0.80), len(dates) - 1))
    train_end = dates[split - 1]
    train = trainable[trainable.date <= train_end].copy()
    calibration = trainable[trainable.date > train_end].copy()
    if any(part.empty or part.target.nunique() != 2 for part in (train, calibration)):
        raise ValueError("Training and calibration partitions must each contain both classes.")

    chosen_c, c_scores, inner_fit_end, inner_validation_fights = choose_c_chronologically(train)
    base_model = _pipeline(chosen_c).fit(train[V4_FEATURES], train.target)
    raw_cal = base_model.predict_proba(calibration[V4_FEATURES])[:, 1]
    calibrators = V5Calibrators().fit(raw_cal, calibration.target)
    raw_test = base_model.predict_proba(holdout[V4_FEATURES])[:, 1]
    v5_raw = calibrators.predict("raw", raw_test)

    # Existing V4 pipeline is retained as the same-window benchmark.
    v4_model, v4_fit_metrics = _fit_calibrated(train, calibration, holdout, V4_FEATURES)
    v4_probability = v4_model.predict_proba(holdout[V4_FEATURES])[:, 1]
    y = holdout.target.to_numpy(dtype=int)

    raw_loss = -(y * np.log(np.clip(v5_raw, 1e-6, 1 - 1e-6)) +
                 (1 - y) * np.log(np.clip(1 - v5_raw, 1e-6, 1 - 1e-6)))
    v4_loss = -(y * np.log(np.clip(v4_probability, 1e-6, 1 - 1e-6)) +
                (1 - y) * np.log(np.clip(1 - v4_probability, 1e-6, 1 - 1e-6)))
    report = {
        "evaluation": "independent prior-year holdout; all training, C selection and calibration precede holdout",
        "holdout_start_requested": str(HOLDOUT_START.date()),
        "holdout_end_requested": str(HOLDOUT_END.date()),
        "holdout_start_actual": str(holdout.date.min().date()),
        "holdout_end_actual": str(holdout.date.max().date()),
        "holdout_fights": int(len(holdout)),
        "holdout_event_dates": int(holdout.date.nunique()),
        "training_end": str(train.date.max().date()),
        "calibration_end": str(calibration.date.max().date()),
        "train_fights": int(len(train)),
        "calibration_fights": int(len(calibration)),
        "inner_model_selection_fit_end": inner_fit_end,
        "inner_model_selection_validation_fights": inner_validation_fights,
        "selected_C": chosen_c,
        "C_selection_scores": c_scores,
        "metrics": {
            "v5_raw": metric_pack(y, v5_raw),
            "v4_existing_pipeline": metric_pack(y, v4_probability),
        },
        "paired_bootstrap_95pct_ci_v5_raw_minus_v4": {
            "brier_difference": bootstrap_difference(
                (v5_raw - y) ** 2, (v4_probability - y) ** 2, SEED),
            "log_loss_difference": bootstrap_difference(raw_loss, v4_loss, SEED + 1),
        },
        "legacy_v4_fit_metrics": v4_fit_metrics,
        "comparison_note": "This window does not overlap the original V5 holdout (2025-11-22 through 2026-11-21).",
        "guardrail": "Predictive validation only. No betting ROI or profitability claim.",
    }
    print("UFC_V5_SECOND_HOLDOUT_JSON=" + json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
