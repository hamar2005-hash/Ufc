"""Experimental UFC Predictor V2.

Adds opponent-quality, recency-weighted form and method-specific Elo features.
This module is intentionally separate from the live model until it passes
chronological out-of-sample evaluation.
"""
from collections import defaultdict, deque
import unicodedata

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

METHODS = ("KO/TKO", "Submission", "Decision")
V2_FEATURES = [
    "elo_diff", "wins_diff", "losses_diff", "experience_diff",
    "win_rate_diff", "recent5_diff", "recent10_diff",
    "streak_diff", "days_since_fight_diff",
    "recency_form_diff", "opponent_quality_diff",
    "ko_elo_diff", "submission_elo_diff", "decision_elo_diff",
]
BASE_FEATURES = [
    "elo_diff", "wins_diff", "losses_diff", "experience_diff",
    "win_rate_diff", "recent5_diff", "recent10_diff",
    "streak_diff", "days_since_fight_diff",
]


def fighter_key(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    value = "".join(ch for ch in value if ch.isalnum() or ch.isspace())
    return " ".join(value.split())


def method_group(value):
    if pd.isna(value):
        return None
    value = str(value).strip().lower()
    if any(x in value for x in ("ko", "tko", "technical knockout", "doctor stoppage")):
        return "KO/TKO"
    if any(x in value for x in ("submission", "choke", "kimura", "armbar", "heel hook", "guillotine")):
        return "Submission"
    if any(x in value for x in ("decision", "unanimous", "split", "majority")):
        return "Decision"
    return None


def _new_state():
    return {
        "elo": 1500.0, "wins": 0, "losses": 0, "streak": 0,
        "recent": deque(maxlen=10), "dates": deque(maxlen=30),
        "opponent_elo_sum": 0.0, "opponent_count": 0,
        "method_elo": {method: 1500.0 for method in METHODS},
    }


def _features(state, day):
    total = state["wins"] + state["losses"]
    days_since = (day - state["dates"][-1]).days if state["dates"] else 730
    # Exponential half-life weighting makes recent results matter more without
    # discarding older fights abruptly. All entries pre-date the current event.
    weighted = [(result, date) for result, date in state["recent"]]
    if weighted:
        weights = np.array([0.5 ** (max(0, (day - date).days) / 365.0) for _, date in weighted])
        recency_form = float(np.average([result for result, _ in weighted], weights=weights))
    else:
        recency_form = 0.5
    return {
        "elo": state["elo"], "wins": state["wins"], "losses": state["losses"],
        "experience": total, "win_rate": state["wins"] / max(1, total),
        "recent5": float(np.mean([x[0] for x in list(state["recent"])[-5:]])) if state["recent"] else 0.5,
        "recent10": float(np.mean([x[0] for x in state["recent"]])) if state["recent"] else 0.5,
        "streak": state["streak"], "days_since_fight": min(days_since, 730),
        "recency_form": recency_form,
        "opponent_quality": state["opponent_elo_sum"] / state["opponent_count"] if state["opponent_count"] else 1500.0,
        "ko_elo": state["method_elo"]["KO/TKO"],
        "submission_elo": state["method_elo"]["Submission"],
        "decision_elo": state["method_elo"]["Decision"],
    }


def build_v2_chronological_rows(results):
    required = {"Date", "Fighter 1", "Fighter 2", "Result"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"Results data missing columns: {sorted(missing)}")
    df = results.copy()
    df["date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True, errors="coerce").dt.normalize()
    df["result"] = pd.to_numeric(df["Result"], errors="coerce")
    df["f1"] = df["Fighter 1"].fillna("").map(fighter_key)
    df["f2"] = df["Fighter 2"].fillna("").map(fighter_key)
    method_col = next((c for c in ("Method", "method") if c in df.columns), None)
    df["method_group"] = df[method_col].map(method_group) if method_col else None
    df = df.dropna(subset=["date", "result"])
    df = df[df["result"].isin([1, 2]) & df["f1"].ne("") & df["f2"].ne("") & df["f1"].ne(df["f2"])]
    df = df.sort_values("date", kind="stable")

    states = defaultdict(_new_state)
    rows = []
    for day, group in df.groupby("date", sort=True):
        pending = []
        # Crucial: every bout on an event date is featurised before ANY state
        # is updated. Fight order within a card cannot leak results into features.
        for _, fight in group.iterrows():
            a, b = fight["f1"], fight["f2"]
            sa, sb = _features(states[a], day), _features(states[b], day)
            row = {
                "date": day,
                "target": int(fight["result"] == 1),
                "fighter1": fight["Fighter 1"], "fighter2": fight["Fighter 2"],
                "fighter1_experience": int(sa["experience"]),
                "fighter2_experience": int(sb["experience"]),
            }
            for name in (
                "elo", "wins", "losses", "experience", "win_rate", "recent5",
                "recent10", "streak", "days_since_fight", "recency_form",
                "opponent_quality", "ko_elo", "submission_elo", "decision_elo",
            ):
                row[name + "_diff"] = float(sa[name] - sb[name])
            rows.append(row)
            pending.append((a, b, int(fight["result"]), fight["method_group"], sa["elo"], sb["elo"]))

        elo_deltas = defaultdict(float)
        method_deltas = defaultdict(lambda: defaultdict(float))
        for a, b, result, method, rating_a, rating_b in pending:
            actual_a = 1 if result == 1 else 0
            expected_a = 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
            delta = 32 * (actual_a - expected_a)
            elo_deltas[a] += delta
            elo_deltas[b] -= delta
            if method in METHODS:
                ma = states[a]["method_elo"][method]
                mb = states[b]["method_elo"][method]
                expected_method_a = 1 / (1 + 10 ** ((mb - ma) / 400))
                md = 24 * (actual_a - expected_method_a)
                method_deltas[a][method] += md
                method_deltas[b][method] -= md
            # Update records only after all features for this event have been made.
            for fighter, opponent, won in ((a, b, actual_a), (b, a, 1 - actual_a)):
                state = states[fighter]
                state["wins"] += int(won)
                state["losses"] += int(not won)
                state["streak"] = max(0, state["streak"]) + 1 if won else min(0, state["streak"]) - 1
                state["recent"].append((won, day))
                state["dates"].append(day)
                state["opponent_elo_sum"] += states[opponent]["elo"]
                state["opponent_count"] += 1
        for fighter, delta in elo_deltas.items():
            states[fighter]["elo"] += delta
        for fighter, methods in method_deltas.items():
            for method, delta in methods.items():
                states[fighter]["method_elo"][method] += delta

    frame = pd.DataFrame(rows)
    snapshot_day = pd.Timestamp.utcnow().tz_localize(None).normalize()
    snapshot = {name: _features(state, snapshot_day) for name, state in states.items()}
    return frame.reset_index(drop=True), snapshot


def _pipeline(c_value):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2500, class_weight="balanced", C=c_value)),
    ])


def _chronological_split(frame):
    dates = pd.Index(frame["date"].drop_duplicates().sort_values())
    if len(dates) < 10:
        raise ValueError("At least 10 distinct event dates are required.")
    train_end = max(1, int(len(dates) * 0.70))
    cal_end = min(max(train_end + 1, int(len(dates) * 0.80)), len(dates) - 1)
    train_cut, cal_cut = dates[train_end - 1], dates[cal_end - 1]
    train = frame[frame.date <= train_cut].copy()
    cal = frame[(frame.date > train_cut) & (frame.date <= cal_cut)].copy()
    test = frame[frame.date > cal_cut].copy()
    if any(part.empty or part.target.nunique() < 2 for part in (train, cal, test)):
        raise ValueError("Chronological split needs both winner classes in train, calibration and test.")
    return train, cal, test


def _fit_calibrated(train, cal, test, features):
    candidates, scores = [], []
    for c_value in (0.10, 0.25, 0.50, 1.0, 2.0):
        estimator = _pipeline(c_value).fit(train[features], train.target)
        probabilities = np.clip(estimator.predict_proba(cal[features])[:, 1], 1e-6, 1 - 1e-6)
        scores.append({
            "C": c_value,
            "brier": float(brier_score_loss(cal.target, probabilities)),
            "log_loss": float(log_loss(cal.target, probabilities, labels=[0, 1])),
        })
        candidates.append(estimator)
    incumbent = next(i for i, score in enumerate(scores) if score["C"] == 0.50)
    best = min(range(len(scores)), key=lambda i: (scores[i]["brier"], scores[i]["log_loss"]))
    chosen = best if (scores[best]["brier"] < scores[incumbent]["brier"]
                      and scores[best]["log_loss"] < scores[incumbent]["log_loss"]) else incumbent
    estimator = candidates[chosen]
    raw_cal = np.clip(estimator.predict_proba(cal[features])[:, 1], 1e-6, 1 - 1e-6)
    logits = np.log(raw_cal / (1 - raw_cal)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(logits, cal.target)

    class CalibratedModel:
        def __init__(self, base, probability_calibrator, feature_names):
            self.base = base
            self.calibrator = probability_calibrator
            self.feature_names = feature_names
        def predict_proba(self, X):
            raw = np.clip(self.base.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            logit = np.log(raw / (1 - raw)).reshape(-1, 1)
            p = self.calibrator.predict_proba(logit)[:, 1]
            return np.column_stack([1 - p, p])

    model = CalibratedModel(estimator, calibrator, features)
    probs = model.predict_proba(test[features])[:, 1]
    pred = (probs >= 0.5).astype(int)
    baseline = DummyClassifier(strategy="prior").fit(train[features], train.target)
    base_probs = baseline.predict_proba(test[features])[:, 1]
    return model, {
        "accuracy": float(accuracy_score(test.target, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(test.target, pred)),
        "log_loss": float(log_loss(test.target, probs, labels=[0, 1])),
        "brier": float(brier_score_loss(test.target, probs)),
        "baseline_log_loss": float(log_loss(test.target, base_probs, labels=[0, 1])),
        "baseline_brier": float(brier_score_loss(test.target, base_probs)),
        "test_fights": int(len(test)),
        "test_start": str(test.date.min().date()),
        "test_end": str(test.date.max().date()),
        "selected_c": float(scores[chosen]["C"]),
        "candidate_comparison": scores,
    }


def train_v2_and_evaluate(results):
    frame, snapshot = build_v2_chronological_rows(results)
    if len(frame) < 250:
        raise ValueError(f"Only {len(frame)} usable decisive fights; at least 250 are required.")
    train, cal, test = _chronological_split(frame)
    # Re-evaluate the incumbent's nine features on exactly the same date split.
    incumbent, incumbent_metrics = _fit_calibrated(train, cal, test, BASE_FEATURES)
    challenger, challenger_metrics = _fit_calibrated(train, cal, test, V2_FEATURES)
    metrics = {
        "incumbent": incumbent_metrics,
        "v2": challenger_metrics,
        "improved_log_loss": challenger_metrics["log_loss"] < incumbent_metrics["log_loss"],
        "improved_brier": challenger_metrics["brier"] < incumbent_metrics["brier"],
        "improved_balanced_accuracy": challenger_metrics["balanced_accuracy"] > incumbent_metrics["balanced_accuracy"],
        "train_fights": int(len(train)),
        "calibration_fights": int(len(cal)),
        "test_fights": int(len(test)),
        "train_end": str(train.date.max().date()),
        "calibration_end": str(cal.date.max().date()),
    }
    return challenger, metrics, snapshot, frame


def predict_v2_matchups(model, snapshot, matchups):
    rows = []
    neutral = _features(_new_state(), pd.Timestamp.utcnow().tz_localize(None).normalize())
    for bout in matchups or []:
        f1, f2 = str(bout.get("Fighter 1", "")).strip(), str(bout.get("Fighter 2", "")).strip()
        if not f1 or not f2:
            continue
        a = snapshot.get(fighter_key(f1), neutral)
        b = snapshot.get(fighter_key(f2), neutral)
        values = {name + "_diff": float(a[name] - b[name]) for name in (
            "elo", "wins", "losses", "experience", "win_rate", "recent5",
            "recent10", "streak", "days_since_fight", "recency_form",
            "opponent_quality", "ko_elo", "submission_elo", "decision_elo",
        )}
        probability = float(model.predict_proba(pd.DataFrame([values], columns=V2_FEATURES))[0, 1])
        rows.append({
            "Bout": f"{f1} vs {f2}",
            "Predicted winner": f1 if probability >= 0.5 else f2,
            f"{f1} win %": round(probability * 100, 1),
            f"{f2} win %": round((1 - probability) * 100, 1),
            "Confidence": round(max(probability, 1 - probability) * 100, 1),
            "Data warning": "Limited history" if fighter_key(f1) not in snapshot or fighter_key(f2) not in snapshot else "",
        })
    return pd.DataFrame(rows)
