"""Strict recent-window audit: fit only on older fights, test newest 365 days."""
import json
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss,
)

from ufc_v2 import V2_FEATURES, _fit_calibrated, fighter_key
from ufc_v3 import V3_FEATURES
from ufc_v4 import V4_FEATURES, _normalise_stats, build_v4_chronological_rows

BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
WINDOW_DAYS = 365
BOOTSTRAP_REPS = 2000
SEED = 20261212


def read_csv(name):
    response = requests.get(f"{BASE}/{name}", timeout=90)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def metric_pack(y, probabilities):
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=int)
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "fights": int(len(y)),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "brier": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
    }


def bootstrap_interval(values, statistic, rng, reps=BOOTSTRAP_REPS):
    values = np.asarray(values)
    n = len(values)
    estimates = np.empty(reps, dtype=float)
    for i in range(reps):
        sample = values[rng.integers(0, n, size=n)]
        estimates[i] = statistic(sample)
    return [float(x) for x in np.quantile(estimates, [0.025, 0.975])]


def confidence_table(y, probabilities):
    confidence = np.maximum(probabilities, 1 - probabilities)
    predicted = (probabilities >= 0.5).astype(int)
    correct = (predicted == y).astype(int)
    edges = [0.50, 0.55, 0.60, 0.65, 0.70, 1.000001]
    labels = ["50-54.9%", "55-59.9%", "60-64.9%", "65-69.9%", "70%+"]
    buckets = pd.cut(confidence, bins=edges, labels=labels, right=False, include_lowest=True)
    frame = pd.DataFrame({"band": buckets, "confidence": confidence, "correct": correct})
    output = []
    for label in labels:
        part = frame[frame.band == label]
        output.append({
            "band": label,
            "fights": int(len(part)),
            "accuracy": round(float(part.correct.mean()), 4) if len(part) else None,
            "average_confidence": round(float(part.confidence.mean()), 4) if len(part) else None,
        })
    return output


def monthly_table(test, probabilities_by_model):
    work = test[["date", "target"]].copy()
    work["month"] = work.date.dt.to_period("M").astype(str)
    for name, probabilities in probabilities_by_model.items():
        work[name + "_p"] = probabilities
        work[name + "_pred"] = (probabilities >= 0.5).astype(int)
    output = []
    for month, part in work.groupby("month", sort=True):
        row = {"month": month, "fights": int(len(part))}
        for name in probabilities_by_model:
            row[name + "_accuracy"] = round(float((part[name + "_pred"] == part.target).mean()), 4)
            row[name + "_log_loss"] = round(float(log_loss(part.target, part[name + "_p"], labels=[0, 1])), 4)
        output.append(row)
    return output


def main():
    results = read_csv("FightResults.csv")
    stats = read_csv("FightStats.csv")
    frame, _snapshot = build_v4_chronological_rows(results, stats)
    latest = frame.date.max().normalize()
    cutoff = latest - pd.Timedelta(days=WINDOW_DAYS)
    prior = frame[frame.date < cutoff].copy()
    recent = frame[frame.date >= cutoff].copy()

    if len(recent) < 200:
        raise ValueError(f"Recent holdout has only {len(recent)} fights; at least 200 are required.")
    if prior.date.nunique() < 20:
        raise ValueError("Not enough earlier event dates to train and calibrate a recent-window model.")

    # Use every pre-holdout event date: earliest 80% for fitting and latest
    # 20% for calibration. The newest 365 days remain completely untouched.
    prior_dates = pd.Index(prior.date.drop_duplicates().sort_values())
    split_at = max(1, min(int(len(prior_dates) * 0.80), len(prior_dates) - 1))
    train_end = prior_dates[split_at - 1]
    train = prior[prior.date <= train_end].copy()
    calibration = prior[prior.date > train_end].copy()
    if (train.empty or calibration.empty or train.target.nunique() != 2
            or calibration.target.nunique() != 2 or recent.target.nunique() != 2):
        raise ValueError("Train, calibration and recent holdout must each contain both winner classes.")

    features = {"v2": V2_FEATURES, "v3": V3_FEATURES, "v4": V4_FEATURES}
    models, probabilities, metrics = {}, {}, {}
    for name, columns in features.items():
        model, _calibration_metrics = _fit_calibrated(train, calibration, recent, columns)
        models[name] = model
        probabilities[name] = np.clip(model.predict_proba(recent[columns])[:, 1], 1e-6, 1 - 1e-6)
        metrics[name] = metric_pack(recent.target, probabilities[name])

    rng = np.random.default_rng(SEED)
    y = recent.target.to_numpy(dtype=int)
    p2, p3, p4 = probabilities["v2"], probabilities["v3"], probabilities["v4"]
    ll2 = -(y * np.log(p2) + (1 - y) * np.log(1 - p2))
    ll4 = -(y * np.log(p4) + (1 - y) * np.log(1 - p4))
    brier2, brier4 = (p2 - y) ** 2, (p4 - y) ** 2
    acc2, acc4 = ((p2 >= 0.5) == y).astype(float), ((p4 >= 0.5) == y).astype(float)

    stat_index = _normalise_stats(stats)
    f1_matches, f2_matches = [], []
    for row in recent.itertuples(index=False):
        f1_matches.append((row.date, fighter_key(row.fighter1)) in stat_index)
        f2_matches.append((row.date, fighter_key(row.fighter2)) in stat_index)

    report = {
        "evaluation": "strict newest-365-day holdout; no recent outcomes used for fitting, C selection or calibration",
        "latest_source_event": str(latest.date()),
        "holdout_start": str(recent.date.min().date()),
        "holdout_end": str(recent.date.max().date()),
        "cutoff_exclusive_for_training": str(cutoff.date()),
        "train_fights": int(len(train)),
        "train_end": str(train.date.max().date()),
        "calibration_fights": int(len(calibration)),
        "calibration_end": str(calibration.date.max().date()),
        "recent_test_fights": int(len(recent)),
        "recent_test_event_dates": int(recent.date.nunique()),
        "recent_fight_stats_match_rate_fighter1": round(float(np.mean(f1_matches)), 4),
        "recent_fight_stats_match_rate_fighter2": round(float(np.mean(f2_matches)), 4),
        "metrics": metrics,
        "v4_minus_v2_paired_bootstrap_95pct_ci": {
            "accuracy_difference": bootstrap_interval(acc4 - acc2, np.mean, rng),
            "log_loss_difference": bootstrap_interval(ll4 - ll2, np.mean, rng),
            "brier_difference": bootstrap_interval(brier4 - brier2, np.mean, rng),
        },
        "v4_minus_v3_paired_bootstrap_95pct_ci": {
            "accuracy_difference": bootstrap_interval(acc4 - ((p3 >= 0.5) == y).astype(float), np.mean, rng),
            "log_loss_difference": bootstrap_interval(
                ll4 - (-(y * np.log(p3) + (1 - y) * np.log(1 - p3))), np.mean, rng
            ),
            "brier_difference": bootstrap_interval(brier4 - (p3 - y) ** 2, np.mean, rng),
        },
        "v4_confidence_bands": confidence_table(y, p4),
        "monthly_comparison": monthly_table(recent, probabilities),
        "interpretation_guardrail": "Predictive performance only; this is not a betting ROI or profitability test.",
    }
    print("UFC_V4_RECENT_AUDIT_JSON=" + json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
