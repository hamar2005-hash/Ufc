"""Isolated UFC Predictor V4: pre-fight historical performance features.

FightStats from a bout are only added to fighter history after all bouts on
that event date have been featurised. No same-bout or same-card leakage.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ufc_v2 import (
    V2_FEATURES, _chronological_split, _fit_calibrated,
    build_v2_chronological_rows, fighter_key,
)
from ufc_v3 import V3_FEATURES, add_debut_features

STAT_COLUMNS = [
    "Knockdowns", "Sig Strikes Landed", "Sig Strikes Attempted",
    "Sig Strikes Absorbed", "Takedowns", "Takedown Attempts",
    "Got Taken Down", "Submission Attempts", "Clinch Strikes",
    "Ground Strikes", "Time",
]
STAT_METRICS = [
    "sig_landed_per_min", "sig_absorbed_per_min", "sig_accuracy",
    "sig_differential_per_min", "knockdowns_per_15",
    "takedown_attempts_per_15", "takedown_accuracy",
    "takedown_defence", "submission_attempts_per_15",
    "clinch_strikes_per_15", "ground_strikes_per_15",
]
V4_STAT_FEATURES = [name + "_diff" for name in STAT_METRICS]
V4_FEATURES = V3_FEATURES + V4_STAT_FEATURES
HALF_LIFE_DAYS = 730
MAX_HISTORY = 30


def _date_column(series):
    return pd.to_datetime(series, format="mixed", dayfirst=True, errors="coerce").dt.normalize()


def _number(row, column):
    value = pd.to_numeric(row.get(column, np.nan), errors="coerce")
    return float(value) if pd.notna(value) else 0.0


def _stat_record(row, opponent_row):
    seconds = max(60.0, _number(row, "Time"))
    minutes = seconds / 60.0
    landed = _number(row, "Sig Strikes Landed")
    attempted = _number(row, "Sig Strikes Attempted")
    absorbed = _number(row, "Sig Strikes Absorbed")
    td_attempts = _number(row, "Takedown Attempts")
    td_landed = _number(row, "Takedowns")
    got_taken_down = _number(row, "Got Taken Down")
    opponent_td_attempts = _number(opponent_row, "Takedown Attempts") if opponent_row is not None else 0.0
    # If the opponent attempted no takedowns, defence is undefined rather than
    # automatically perfect. A neutral 0.5 prior is used until evidence exists.
    td_defence = (1.0 - min(1.0, got_taken_down / opponent_td_attempts)
                  if opponent_td_attempts > 0 else 0.5)
    return {
        "sig_landed_per_min": landed / minutes,
        "sig_absorbed_per_min": absorbed / minutes,
        "sig_accuracy": landed / attempted if attempted > 0 else 0.0,
        "sig_differential_per_min": (landed - absorbed) / minutes,
        "knockdowns_per_15": _number(row, "Knockdowns") / minutes * 15.0,
        "takedown_attempts_per_15": td_attempts / minutes * 15.0,
        "takedown_accuracy": td_landed / td_attempts if td_attempts > 0 else 0.0,
        "takedown_defence": td_defence,
        "submission_attempts_per_15": _number(row, "Submission Attempts") / minutes * 15.0,
        "clinch_strikes_per_15": _number(row, "Clinch Strikes") / minutes * 15.0,
        "ground_strikes_per_15": _number(row, "Ground Strikes") / minutes * 15.0,
    }


def _history_mean(history, day):
    if not history:
        return {name: (0.5 if name in ("sig_accuracy", "takedown_accuracy", "takedown_defence") else 0.0)
                for name in STAT_METRICS}
    weights = np.array([
        0.5 ** (max(0, (day - entry[0]).days) / HALF_LIFE_DAYS)
        for entry in history
    ], dtype=float)
    result = {}
    for name in STAT_METRICS:
        result[name] = float(np.average([entry[1][name] for entry in history], weights=weights))
    return result


def _normalise_stats(stats):
    required = {"Date", "Name"}
    if not required.issubset(stats.columns):
        raise ValueError(f"FightStats missing required columns: {sorted(required - set(stats.columns))}")
    missing_metrics = set(STAT_COLUMNS) - set(stats.columns)
    if missing_metrics:
        raise ValueError(f"FightStats missing performance columns: {sorted(missing_metrics)}")
    frame = stats.copy()
    frame["_date"] = _date_column(frame["Date"])
    frame["_fighter"] = frame["Name"].fillna("").map(fighter_key)
    frame = frame[frame["_date"].notna() & frame["_fighter"].ne("")].copy()
    keys = ["_date", "_fighter"]
    duplicates = frame.duplicated(keys, keep=False)
    if duplicates.any():
        examples = frame.loc[duplicates, keys].head(5).to_dict("records")
        raise ValueError(f"Ambiguous duplicate FightStats date/name keys: {examples}")
    for column in STAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return {(row["_date"], row["_fighter"]): row for _, row in frame.iterrows()}


def build_v4_chronological_rows(results, fight_stats):
    """Build pre-event V4 rows and final historical stat snapshots."""
    base, base_snapshot = build_v2_chronological_rows(results)
    stats_map = _normalise_stats(fight_stats)
    histories = defaultdict(lambda: deque(maxlen=MAX_HISTORY))
    output = []

    for day, group in base.groupby("date", sort=True):
        pending = []
        # All features for every bout on the date are calculated before any
        # FightStats from that date are appended to fighter histories.
        for _, bout in group.iterrows():
            a, b = fighter_key(bout["fighter1"]), fighter_key(bout["fighter2"])
            stat_a = stats_map.get((day, a))
            stat_b = stats_map.get((day, b))
            hist_a, hist_b = _history_mean(histories[a], day), _history_mean(histories[b], day)
            row = bout.to_dict()
            for name in STAT_METRICS:
                row[name + "_diff"] = hist_a[name] - hist_b[name]
            output.append(row)
            pending.append((a, b, stat_a, stat_b))

        for a, b, stat_a, stat_b in pending:
            if stat_a is not None:
                histories[a].append((day, _stat_record(stat_a, stat_b)))
            if stat_b is not None:
                histories[b].append((day, _stat_record(stat_b, stat_a)))

    frame = add_debut_features(pd.DataFrame(output))
    stat_snapshot = {fighter: _history_mean(history, pd.Timestamp.utcnow().tz_localize(None).normalize())
                     for fighter, history in histories.items()}
    return frame.reset_index(drop=True), {"base": base_snapshot, "stats": stat_snapshot}


def train_v4_and_evaluate(results, fight_stats):
    frame, snapshot = build_v4_chronological_rows(results, fight_stats)
    if len(frame) < 250:
        raise ValueError(f"Only {len(frame)} usable decisive fights; at least 250 are required.")
    train, cal, test = _chronological_split(frame)
    # Same event-date partitions and calibration procedure for all generations.
    _, v2_metrics = _fit_calibrated(train, cal, test, V2_FEATURES)
    _, v3_metrics = _fit_calibrated(train, cal, test, V3_FEATURES)
    model, v4_metrics = _fit_calibrated(train, cal, test, V4_FEATURES)
    stats_matched = sum((day, fighter_key(name)) in _normalise_stats(fight_stats)
                        for day, name in zip(
                            pd.to_datetime(results["Date"], format="mixed", dayfirst=True, errors="coerce").dt.normalize(),
                            results["Fighter 1"]))
    metrics = {
        "incumbent_v2": v2_metrics,
        "v3": v3_metrics,
        "v4": v4_metrics,
        "v4_beats_v2_log_loss": v4_metrics["log_loss"] < v2_metrics["log_loss"],
        "v4_beats_v2_brier": v4_metrics["brier"] < v2_metrics["brier"],
        "v4_beats_v2_balanced_accuracy": v4_metrics["balanced_accuracy"] > v2_metrics["balanced_accuracy"],
        "v4_beats_v3_log_loss": v4_metrics["log_loss"] < v3_metrics["log_loss"],
        "v4_beats_v3_brier": v4_metrics["brier"] < v3_metrics["brier"],
        "v4_beats_v3_balanced_accuracy": v4_metrics["balanced_accuracy"] > v3_metrics["balanced_accuracy"],
        "train_fights": int(len(train)),
        "calibration_fights": int(len(cal)),
        "test_fights": int(len(test)),
        "train_end": str(train.date.max().date()),
        "calibration_end": str(cal.date.max().date()),
        "test_start": str(test.date.min().date()),
        "test_end": str(test.date.max().date()),
        "features": V4_FEATURES,
        "stat_history_fighters": int(len(snapshot["stats"])),
        "fight_stats_rows_matched_to_fighter1": int(stats_matched),
    }
    return model, metrics, snapshot, frame


def predict_v4_matchups(model, snapshot, matchups):
    from ufc_v2 import _features, _new_state
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    neutral_base = _features(_new_state(), today)
    neutral_stats = _history_mean([], today)
    rows = []
    for bout in matchups or []:
        f1, f2 = str(bout.get("Fighter 1", "")).strip(), str(bout.get("Fighter 2", "")).strip()
        if not f1 or not f2:
            continue
        k1, k2 = fighter_key(f1), fighter_key(f2)
        a = snapshot["base"].get(k1, neutral_base)
        b = snapshot["base"].get(k2, neutral_base)
        sa = snapshot["stats"].get(k1, neutral_stats)
        sb = snapshot["stats"].get(k2, neutral_stats)
        values = {name + "_diff": float(a[name] - b[name]) for name in (
            "elo", "experience", "win_rate", "streak", "days_since_fight",
            "recency_form", "opponent_quality", "ko_elo", "submission_elo", "decision_elo",
        )}
        values["debut_status_diff"] = float(int(a["experience"] == 0) - int(b["experience"] == 0))
        values["both_debuting"] = float(a["experience"] == 0 and b["experience"] == 0)
        for name in STAT_METRICS:
            values[name + "_diff"] = float(sa[name] - sb[name])
        probability = float(model.predict_proba(pd.DataFrame([values], columns=V4_FEATURES))[0, 1])
        rows.append({
            "Bout": f"{f1} vs {f2}",
            "Predicted winner": f1 if probability >= 0.5 else f2,
            f"{f1} win %": round(probability * 100, 1),
            f"{f2} win %": round((1 - probability) * 100, 1),
            "Confidence": round(max(probability, 1 - probability) * 100, 1),
            "Data warning": "Limited performance history" if k1 not in snapshot["stats"] or k2 not in snapshot["stats"] else "",
        })
    return pd.DataFrame(rows)
