"""V4.6 experiment: opponent-adjusted historical striking and takedown performance."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ufc_v2 import fighter_key, _fit_calibrated
from ufc_v4 import (
    V4_FEATURES, STAT_METRICS, HALF_LIFE_DAYS, MAX_HISTORY,
    _normalise_stats, _stat_record, _history_mean, build_v4_chronological_rows,
)

V46_ADJUSTED_METRICS = [
    "opp_adj_sig_landed_per_min",
    "opp_adj_sig_differential_per_min",
    "opp_adj_takedown_accuracy",
]
V46_FEATURES = V4_FEATURES + [name + "_diff" for name in V46_ADJUSTED_METRICS]
# Cold-start references are neutral: when an opponent has no prior stats,
# their adjustment multiplier is exactly one.
DEFAULT_LEAGUE = {
    "sig_landed_per_min": 2.5,
    "sig_absorbed_per_min": 2.5,
    "takedown_accuracy": 0.30,
}


def _weighted_mean(history, metric, day, neutral=0.0):
    if not history:
        return float(neutral)
    weights = np.asarray([
        0.5 ** (max(0, (day - item[0]).days) / HALF_LIFE_DAYS)
        for item in history
    ], dtype=float)
    values = [item[1][metric] for item in history]
    return float(np.average(values, weights=weights))


def build_v46_chronological_rows(results, fight_stats):
    """Append opponent-adjusted pre-fight history without same-event leakage."""
    v4_frame, snapshot = build_v4_chronological_rows(results, fight_stats)
    stats_map = _normalise_stats(fight_stats)
    raw_history = defaultdict(lambda: deque(maxlen=MAX_HISTORY))
    adjusted_history = defaultdict(lambda: deque(maxlen=MAX_HISTORY))
    league_values = defaultdict(list)
    adjusted_rows = []

    # Use the exact valid, ordered fight rows represented by V4.
    source = results.copy()
    source["date"] = pd.to_datetime(
        source["Date"], format="mixed", dayfirst=True, errors="coerce"
    ).dt.normalize()
    source["result"] = pd.to_numeric(source["Result"], errors="coerce")
    source["f1"] = source["Fighter 1"].fillna("").map(fighter_key)
    source["f2"] = source["Fighter 2"].fillna("").map(fighter_key)
    source = source.dropna(subset=["date", "result"])
    source = source[
        source["result"].isin([1, 2]) & source["f1"].ne("")
        & source["f2"].ne("") & source["f1"].ne(source["f2"])
    ].sort_values("date", kind="stable")

    if len(source) != len(v4_frame):
        raise ValueError("V4.6 source rows do not align with V4 chronological rows.")

    for day, group in source.groupby("date", sort=True):
        pending = []
        for _, fight in group.iterrows():
            a, b = fight["f1"], fight["f2"]
            row_a = stats_map.get((day, a))
            row_b = stats_map.get((day, b))
            prior_a = _weighted_mean(raw_history[a], "sig_landed_per_min", day, DEFAULT_LEAGUE["sig_landed_per_min"])
            prior_b = _weighted_mean(raw_history[b], "sig_landed_per_min", day, DEFAULT_LEAGUE["sig_landed_per_min"])
            allowed_a = _weighted_mean(raw_history[a], "sig_absorbed_per_min", day, DEFAULT_LEAGUE["sig_absorbed_per_min"])
            allowed_b = _weighted_mean(raw_history[b], "sig_absorbed_per_min", day, DEFAULT_LEAGUE["sig_absorbed_per_min"])
            td_acc_a = _weighted_mean(raw_history[a], "takedown_accuracy", day, DEFAULT_LEAGUE["takedown_accuracy"])
            td_acc_b = _weighted_mean(raw_history[b], "takedown_accuracy", day, DEFAULT_LEAGUE["takedown_accuracy"])
            td_def_a = _weighted_mean(raw_history[a], "takedown_defence", day, 0.5)
            td_def_b = _weighted_mean(raw_history[b], "takedown_defence", day, 0.5)

            league_landed = float(np.mean(league_values["sig_landed_per_min"])) if league_values["sig_landed_per_min"] else DEFAULT_LEAGUE["sig_landed_per_min"]
            league_absorbed = float(np.mean(league_values["sig_absorbed_per_min"])) if league_values["sig_absorbed_per_min"] else DEFAULT_LEAGUE["sig_absorbed_per_min"]
            league_td = float(np.mean(league_values["takedown_accuracy"])) if league_values["takedown_accuracy"] else DEFAULT_LEAGUE["takedown_accuracy"]

            def adjusted(stat_row, opponent_landed, opponent_allowed, opponent_td_def):
                if stat_row is None:
                    return {
                        "opp_adj_sig_landed_per_min": 0.0,
                        "opp_adj_sig_differential_per_min": 0.0,
                        "opp_adj_takedown_accuracy": 0.0,
                    }
                raw = _stat_record(stat_row, None)
                # Higher opponent allowance means an easier striking matchup.
                # Scale observed output back to the league-average allowance.
                landed_factor = league_absorbed / max(opponent_allowed, 0.25)
                absorbed_factor = league_landed / max(opponent_landed, 0.25)
                adj_landed = raw["sig_landed_per_min"] * landed_factor
                adj_absorbed = raw["sig_absorbed_per_min"] * absorbed_factor
                # A high opponent takedown-defence rate makes successful
                # takedowns harder; normalize to the prior league success rate.
                opponent_vulnerability = max(0.05, 1.0 - opponent_td_def)
                adj_td = raw["takedown_accuracy"] * league_td / opponent_vulnerability
                return {
                    "opp_adj_sig_landed_per_min": float(adj_landed),
                    "opp_adj_sig_differential_per_min": float(adj_landed - adj_absorbed),
                    "opp_adj_takedown_accuracy": float(np.clip(adj_td, 0.0, 1.0)),
                }

            # Current-bout features use only adjusted performances from
            # earlier event dates. Current FightStats are held for later.
            hist_adj_a = {
                metric: _weighted_mean(adjusted_history[a], metric, day, 0.0)
                for metric in V46_ADJUSTED_METRICS
            }
            hist_adj_b = {
                metric: _weighted_mean(adjusted_history[b], metric, day, 0.0)
                for metric in V46_ADJUSTED_METRICS
            }
            adjusted_rows.append({
                name + "_diff": float(hist_adj_a[name] - hist_adj_b[name])
                for name in V46_ADJUSTED_METRICS
            })
            adj_a = adjusted(row_a, prior_b, allowed_b, td_def_b)
            adj_b = adjusted(row_b, prior_a, allowed_a, td_def_a)
            pending.append((a, b, row_a, row_b, adj_a, adj_b))

        # No stats from this event date enter features for another bout on
        # the same card. Update histories only after all event rows are made.
        for a, b, row_a, row_b, adj_a, adj_b in pending:
            for fighter, own, opponent in ((a, row_a, row_b), (b, row_b, row_a)):
                if own is None:
                    continue
                raw = _stat_record(own, opponent)
                raw_history[fighter].append((day, raw))
                for metric in ("sig_landed_per_min", "sig_absorbed_per_min", "takedown_accuracy"):
                    league_values[metric].append(float(raw[metric]))
                adj = adj_a if fighter == a else adj_b
                adjusted_history[fighter].append((day, adj))

    # Rows were generated before current-event FightStats were added.
    frame = v4_frame.copy()
    adjusted_frame = pd.DataFrame(adjusted_rows)
    for column in adjusted_frame:
        frame[column] = adjusted_frame[column].to_numpy()
    final_snapshot = {}
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    for fighter in set(snapshot["stats"]) | set(adjusted_history):
        history = adjusted_history[fighter]
        final_snapshot[fighter] = {
            metric: _weighted_mean(history, metric, today, 0.0)
            for metric in V46_ADJUSTED_METRICS
        }
    return frame.reset_index(drop=True), {
        "base": snapshot["base"], "stats": snapshot["stats"],
        "opponent_adjusted": final_snapshot,
    }


def evaluate_v46_holdout(train, calibration, holdout):
    """Fit V4 and V4.6 on identical pre-holdout partitions."""
    model_v4, metrics_v4 = _fit_calibrated(train, calibration, holdout, V4_FEATURES)
    model_v46, metrics_v46 = _fit_calibrated(train, calibration, holdout, V46_FEATURES)
    return model_v4, model_v46, metrics_v4, metrics_v46


def predict_v46_matchups(model, snapshot, matchups):
    from ufc_v2 import _features, _new_state
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    neutral_base = _features(_new_state(), today)
    neutral_stats = {name: 0.0 for name in V46_ADJUSTED_METRICS}
    rows = []
    for bout in matchups or []:
        f1 = str(bout.get("Fighter 1", "")).strip()
        f2 = str(bout.get("Fighter 2", "")).strip()
        if not f1 or not f2:
            continue
        k1, k2 = fighter_key(f1), fighter_key(f2)
        a = snapshot["base"].get(k1, neutral_base)
        b = snapshot["base"].get(k2, neutral_base)
        sa = snapshot["stats"].get(k1, {})
        sb = snapshot["stats"].get(k2, {})
        values = {name + "_diff": float(a[name] - b[name]) for name in (
            "elo", "experience", "win_rate", "streak", "days_since_fight",
            "recency_form", "opponent_quality", "ko_elo", "submission_elo", "decision_elo",
        )}
        values["debut_status_diff"] = float(int(a["experience"] == 0) - int(b["experience"] == 0))
        values["both_debuting"] = float(a["experience"] == 0 and b["experience"] == 0)
        for name in STAT_METRICS:
            values[name + "_diff"] = float(sa.get(name, 0.0) - sb.get(name, 0.0))
        oa = snapshot["opponent_adjusted"].get(k1, neutral_stats)
        ob = snapshot["opponent_adjusted"].get(k2, neutral_stats)
        for name in V46_ADJUSTED_METRICS:
            values[name + "_diff"] = float(oa[name] - ob[name])
        probability = float(model.predict_proba(pd.DataFrame([values], columns=V46_FEATURES))[0, 1])
        rows.append({
            "Bout": f"{f1} vs {f2}",
            "Predicted winner": f1 if probability >= 0.5 else f2,
            f"{f1} win %": round(probability * 100, 1),
            f"{f2} win %": round((1 - probability) * 100, 1),
            "Confidence": round(max(probability, 1 - probability) * 100, 1),
            "Data warning": "Limited performance history" if k1 not in snapshot["opponent_adjusted"] or k2 not in snapshot["opponent_adjusted"] else "",
        })
    return pd.DataFrame(rows)
