"""V4.5 hybrid experiment: V4 predictions blended with V5-style candidates.

For each untouched chronological holdout, all model fitting, calibration and
blend-weight selection happen strictly before that holdout. The blend weight
is selected on a separate validation period, never on the holdout itself.
"""
import json
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from ufc_v2 import _pipeline, _fit_calibrated
from ufc_v4 import V4_FEATURES, build_v4_chronological_rows
from ufc_v5 import V5Calibrators

BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
C_VALUES = (0.10, 0.25, 0.50, 1.0, 2.0)
BLEND_WEIGHTS = tuple(np.round(np.linspace(0.0, 1.0, 21), 2))
BOOTSTRAP_REPS = 2000
SEED = 20261215
HOLDOUTS = (
    ("prior_year", pd.Timestamp("2024-11-22"), pd.Timestamp("2025-11-21")),
    ("latest_year", pd.Timestamp("2025-11-22"), pd.Timestamp("2026-11-21")),
)


def read_csv(name):
    response = requests.get(f"{BASE}/{name}", timeout=90)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def safe_prob(p):
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = safe_prob(p)
    pred = (p >= 0.5).astype(int)
    confidence = np.maximum(p, 1 - p)
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & ((p < high) if high < 1 else (p <= high))
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return {
        "fights": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece_10_bins": float(ece),
        "confidence_bands": confidence_bands(y, p),
    }


def confidence_bands(y, p):
    confidence = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    correct = (pred == y).astype(float)
    edges = (0.50, 0.55, 0.60, 0.65, 0.70, 1.000001)
    labels = ("50-54.9%", "55-59.9%", "60-64.9%", "65-69.9%", "70%+")
    rows = []
    for low, high, label in zip(edges[:-1], edges[1:], labels):
        mask = (confidence >= low) & (confidence < high)
        rows.append({
            "band": label, "fights": int(mask.sum()),
            "accuracy": round(float(correct[mask].mean()), 4) if mask.any() else None,
            "average_confidence": round(float(confidence[mask].mean()), 4) if mask.any() else None,
        })
    return rows


def choose_c(train):
    dates = pd.Index(train.date.drop_duplicates().sort_values())
    if len(dates) < 10:
        raise ValueError("Not enough dates for inner chronological model selection.")
    split = max(1, min(int(len(dates) * 0.80), len(dates) - 1))
    fit_end = dates[split - 1]
    inner_fit = train[train.date <= fit_end]
    inner_val = train[train.date > fit_end]
    if inner_fit.empty or inner_val.empty or inner_fit.target.nunique() != 2:
        raise ValueError("Invalid inner chronological model-selection split.")
    scores = []
    for c_value in C_VALUES:
        model = _pipeline(c_value).fit(inner_fit[V4_FEATURES], inner_fit.target)
        p = safe_prob(model.predict_proba(inner_val[V4_FEATURES])[:, 1])
        scores.append({
            "C": c_value,
            "log_loss": float(log_loss(inner_val.target, p, labels=[0, 1])),
            "brier": float(brier_score_loss(inner_val.target, p)),
        })
    chosen = min(scores, key=lambda row: (row["log_loss"], row["brier"]))["C"]
    return float(chosen), scores, str(fit_end.date()), int(len(inner_val))


def choose_blend(y, v4_p, candidate_p):
    """Select V5 candidate and its weight using validation data only."""
    best = None
    for method, candidate in candidate_p.items():
        for weight in BLEND_WEIGHTS:
            blended = safe_prob((1.0 - weight) * v4_p + weight * candidate)
            score = float(log_loss(y, blended, labels=[0, 1]))
            row = {"method": method, "v5_weight": float(weight), "log_loss": score}
            if best is None or (score, weight, method) < (
                best["log_loss"], best["v5_weight"], best["method"]
            ):
                best = row
    return best


def paired_bootstrap(a, b, seed):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPS)
    for i in range(BOOTSTRAP_REPS):
        samples[i] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def run_fold(frame, name, start, end):
    prior = frame[frame.date < start].copy()
    holdout = frame[(frame.date >= start) & (frame.date <= end)].copy()
    if len(holdout) < 200 or holdout.target.nunique() != 2:
        raise ValueError(f"{name} holdout is too small or lacks both classes: {len(holdout)}")

    dates = pd.Index(prior.date.drop_duplicates().sort_values())
    if len(dates) < 30:
        raise ValueError(f"{name} has insufficient pre-holdout event dates.")
    # 70% model fit, 15% probability calibration, 15% blend selection.
    train_end_idx = max(1, min(int(len(dates) * 0.70), len(dates) - 2))
    cal_end_idx = max(train_end_idx + 1, min(int(len(dates) * 0.85), len(dates) - 1))
    train_end, cal_end = dates[train_end_idx - 1], dates[cal_end_idx - 1]
    train = prior[prior.date <= train_end].copy()
    calibration = prior[(prior.date > train_end) & (prior.date <= cal_end)].copy()
    blend_validation = prior[prior.date > cal_end].copy()
    parts = (train, calibration, blend_validation, holdout)
    if any(p.empty or p.target.nunique() != 2 for p in parts):
        raise ValueError(f"{name} partitions must each contain both outcome classes.")

    # V4 benchmark: its existing C-selection and Platt-calibration pipeline.
    v4_model, v4_validation_metrics = _fit_calibrated(
        train, calibration, blend_validation, V4_FEATURES
    )
    v4_validation_p = safe_prob(v4_model.predict_proba(blend_validation[V4_FEATURES])[:, 1])
    v4_holdout_p = safe_prob(v4_model.predict_proba(holdout[V4_FEATURES])[:, 1])

    # V5-style challenger: nested chronological C selection, then raw and
    # Platt-calibrated probabilities from a model trained only on train.
    selected_c, c_scores, inner_fit_end, inner_val_count = choose_c(train)
    v5_model = _pipeline(selected_c).fit(train[V4_FEATURES], train.target)
    raw_cal = safe_prob(v5_model.predict_proba(calibration[V4_FEATURES])[:, 1])
    calibrator = V5Calibrators().fit(raw_cal, calibration.target)
    v5_raw_validation = calibrator.predict(
        "raw", v5_model.predict_proba(blend_validation[V4_FEATURES])[:, 1]
    )
    v5_platt_validation = calibrator.predict(
        "platt", v5_model.predict_proba(blend_validation[V4_FEATURES])[:, 1]
    )
    v5_raw_holdout = calibrator.predict(
        "raw", v5_model.predict_proba(holdout[V4_FEATURES])[:, 1]
    )
    v5_platt_holdout = calibrator.predict(
        "platt", v5_model.predict_proba(holdout[V4_FEATURES])[:, 1]
    )

    selected = choose_blend(
        blend_validation.target.to_numpy(dtype=int),
        v4_validation_p,
        {"v5_raw": v5_raw_validation, "v5_platt": v5_platt_validation},
    )
    chosen_v5_holdout = v5_raw_holdout if selected["method"] == "v5_raw" else v5_platt_holdout
    hybrid_holdout_p = safe_prob(
        (1.0 - selected["v5_weight"]) * v4_holdout_p
        + selected["v5_weight"] * chosen_v5_holdout
    )
    y = holdout.target.to_numpy(dtype=int)

    probability_sets = {
        "v4_existing": v4_holdout_p,
        "v5_raw": v5_raw_holdout,
        "v5_platt": v5_platt_holdout,
        "v4_5_hybrid_selected_on_validation": hybrid_holdout_p,
    }
    result_metrics = {key: metrics(y, value) for key, value in probability_sets.items()}
    result = {
        "holdout_name": name,
        "holdout_start_actual": str(holdout.date.min().date()),
        "holdout_end_actual": str(holdout.date.max().date()),
        "holdout_fights": int(len(holdout)),
        "holdout_event_dates": int(holdout.date.nunique()),
        "training_end": str(train.date.max().date()),
        "calibration_end": str(calibration.date.max().date()),
        "blend_validation_end": str(blend_validation.date.max().date()),
        "train_fights": int(len(train)),
        "calibration_fights": int(len(calibration)),
        "blend_validation_fights": int(len(blend_validation)),
        "v5_selected_C": selected_c,
        "v5_C_selection_scores": c_scores,
        "v5_inner_model_selection_fit_end": inner_fit_end,
        "v5_inner_validation_fights": inner_val_count,
        "hybrid_choice_from_pre_holdout_validation": selected,
        "metrics": result_metrics,
        "paired_bootstrap_95pct_ci_hybrid_minus_v4": {
            "accuracy_difference": paired_bootstrap(
                ((hybrid_holdout_p >= 0.5) == y).astype(float),
                ((v4_holdout_p >= 0.5) == y).astype(float), SEED + len(y)),
            "brier_difference": paired_bootstrap(
                (hybrid_holdout_p - y) ** 2, (v4_holdout_p - y) ** 2, SEED + 1 + len(y)),
            "log_loss_difference": paired_bootstrap(
                -(y * np.log(safe_prob(hybrid_holdout_p)) +
                  (1-y) * np.log(1-safe_prob(hybrid_holdout_p))),
                -(y * np.log(safe_prob(v4_holdout_p)) +
                  (1-y) * np.log(1-safe_prob(v4_holdout_p))), SEED + 2 + len(y)),
        },
        "guardrail": "Predictive validation only. No betting ROI or profitability claim.",
    }
    return result


def main():
    results = read_csv("FightResults.csv")
    stats = read_csv("FightStats.csv")
    frame, _snapshot = build_v4_chronological_rows(results, stats)
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame.date).dt.normalize()
    report = {
        "experiment": "V4.5 hybrid: V4 plus V5 chronological selection and probability candidates",
        "features": "V4 feature set unchanged; no new fighter-stat feature engineering",
        "holdouts": [run_fold(frame, name, start, end) for name, start, end in HOLDOUTS],
        "promotion_rule": "Only consider further work if the validation-selected hybrid is consistently competitive on both untouched holdouts; bootstrap intervals are reported.",
    }
    print("UFC_V45_HYBRID_AUDIT_JSON=" + json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
