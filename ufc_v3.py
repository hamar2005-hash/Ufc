"""Isolated UFC Predictor V3 challenger.

V3 tests a leaner feature set and explicit debutant handling. It deliberately
does not use current-bout statistics as predictors.
"""
import numpy as np
import pandas as pd

from ufc_v2 import (
    BASE_FEATURES, V2_FEATURES, _chronological_split, _fit_calibrated,
    _features, _new_state, build_v2_chronological_rows, fighter_key,
)

V3_FEATURES = [
    "elo_diff",
    "experience_diff",
    "win_rate_diff",
    "streak_diff",
    "days_since_fight_diff",
    "recency_form_diff",
    "opponent_quality_diff",
    "ko_elo_diff",
    "submission_elo_diff",
    "decision_elo_diff",
    "debut_status_diff",
    "both_debuting",
]


def add_debut_features(frame):
    """Add pre-event debut indicators without using current-event outcomes."""
    result = frame.copy()
    a = pd.to_numeric(result["fighter1_experience"], errors="coerce").fillna(0)
    b = pd.to_numeric(result["fighter2_experience"], errors="coerce").fillna(0)
    result["debut_status_diff"] = (a.eq(0).astype(int) - b.eq(0).astype(int)).astype(float)
    result["both_debuting"] = (a.eq(0) & b.eq(0)).astype(float)
    return result


def train_v3_and_evaluate(results):
    base_frame, snapshot = build_v2_chronological_rows(results)
    if not {"fighter1_experience", "fighter2_experience"}.issubset(base_frame.columns):
        raise ValueError("V3 requires per-fighter pre-event experience counts.")
    frame = add_debut_features(base_frame)
    if len(frame) < 250:
        raise ValueError(f"Only {len(frame)} usable decisive fights; at least 250 are required.")
    train, cal, test = _chronological_split(frame)

    # Same event-date partitions for all comparisons. The final test is not
    # used for feature selection, regularisation or calibration.
    v2_model, v2_metrics = _fit_calibrated(train, cal, test, V2_FEATURES)
    v3_model, v3_metrics = _fit_calibrated(train, cal, test, V3_FEATURES)
    baseline_model, baseline_metrics = _fit_calibrated(train, cal, test, BASE_FEATURES)

    metrics = {
        "v2": v2_metrics,
        "v3": v3_metrics,
        "incumbent": baseline_metrics,
        "v3_beats_v2_log_loss": v3_metrics["log_loss"] < v2_metrics["log_loss"],
        "v3_beats_v2_brier": v3_metrics["brier"] < v2_metrics["brier"],
        "v3_beats_v2_balanced_accuracy": v3_metrics["balanced_accuracy"] > v2_metrics["balanced_accuracy"],
        "v3_beats_v2_accuracy": v3_metrics["accuracy"] > v2_metrics["accuracy"],
        "train_fights": int(len(train)),
        "calibration_fights": int(len(cal)),
        "test_fights": int(len(test)),
        "train_end": str(train.date.max().date()),
        "calibration_end": str(cal.date.max().date()),
        "test_start": str(test.date.min().date()),
        "test_end": str(test.date.max().date()),
        "features": V3_FEATURES,
    }
    return v3_model, metrics, snapshot, frame


def predict_v3_matchups(model, snapshot, matchups):
    rows = []
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    neutral = _features(_new_state(), today)
    for bout in matchups or []:
        f1 = str(bout.get("Fighter 1", "")).strip()
        f2 = str(bout.get("Fighter 2", "")).strip()
        if not f1 or not f2:
            continue
        key1, key2 = fighter_key(f1), fighter_key(f2)
        a, b = snapshot.get(key1, neutral), snapshot.get(key2, neutral)
        values = {name + "_diff": float(a[name] - b[name]) for name in (
            "elo", "experience", "win_rate", "streak", "days_since_fight",
            "recency_form", "opponent_quality", "ko_elo", "submission_elo",
            "decision_elo",
        )}
        values["debut_status_diff"] = float(int(a["experience"] == 0) - int(b["experience"] == 0))
        values["both_debuting"] = float(a["experience"] == 0 and b["experience"] == 0)
        probability = float(model.predict_proba(pd.DataFrame([values], columns=V3_FEATURES))[0, 1])
        rows.append({
            "Bout": f"{f1} vs {f2}",
            "Predicted winner": f1 if probability >= 0.5 else f2,
            f"{f1} win %": round(probability * 100, 1),
            f"{f2} win %": round((1 - probability) * 100, 1),
            "Confidence": round(max(probability, 1 - probability) * 100, 1),
            "Data warning": "Both fighters debuting" if a["experience"] == 0 and b["experience"] == 0
                else "One fighter debuting" if a["experience"] == 0 or b["experience"] == 0
                else "",
        })
    return pd.DataFrame(rows)
