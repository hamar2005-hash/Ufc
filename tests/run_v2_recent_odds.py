"""Recent-period and historical-moneyline evaluation for UFC Predictor V2.

This is an offline research check only. It does not change the live model.
"""
import json
import re
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_v2 import (
    BASE_FEATURES,
    V2_FEATURES,
    _fit_calibrated,
    build_v2_chronological_rows,
    fighter_key,
)

RESULTS_URL = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data/FightResults.csv"
ODDS_URL = "https://raw.githubusercontent.com/andrew-couch/UFC_Data/main/Data/moneyline.csv"


def download_csv(url):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def parse_card_date(value):
    match = re.search(r"([A-Za-z]{3} \d{1,2}(?:st|nd|rd|th)? \d{4})", str(value))
    if not match:
        return pd.NaT
    cleaned = re.sub(r"(?<=\d)(st|nd|rd|th)", "", match.group(1))
    return pd.to_datetime(cleaned, format="%b %d %Y", errors="coerce")


def american_to_decimal(value):
    try:
        odds = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return np.nan
    if odds == 0:
        return np.nan
    return 1 + (100 / abs(odds) if odds < 0 else odds / 100)


def make_odds_lookup(odds):
    required = {"Card", "fighter_a", "fighter_a_odds", "fighter_b", "fighter_b_odds"}
    missing = required - set(odds.columns)
    if missing:
        raise ValueError(f"Moneyline data missing columns: {sorted(missing)}")
    data = odds.copy()
    # The upstream moneyline file also contains non-UFC promotions. Keep only
    # UFC-branded cards before matching results to avoid cross-promotion noise.
    data = data[data["Card"].astype(str).str.contains(r"\\bUFC\\b", case=False, regex=True)].copy()
    data["date"] = data["Card"].map(parse_card_date)
    data["a_key"] = data["fighter_a"].map(fighter_key)
    data["b_key"] = data["fighter_b"].map(fighter_key)
    data["a_decimal"] = data["fighter_a_odds"].map(american_to_decimal)
    data["b_decimal"] = data["fighter_b_odds"].map(american_to_decimal)
    data = data.dropna(subset=["date", "a_decimal", "b_decimal"])
    lookup = {}
    for row in data.itertuples(index=False):
        if not row.a_key or not row.b_key or row.a_key == row.b_key:
            continue
        key = (row.date.normalize(), *sorted((row.a_key, row.b_key)))
        # Keep the first valid listing for a bout. The source does not expose
        # a consistent timestamp/book field in this file.
        if key not in lookup:
            lookup[key] = {
                row.a_key: row.a_decimal,
                row.b_key: row.b_decimal,
            }
    return lookup, data


def recent_train_cal_test(frame, recent_days=365):
    latest = frame["date"].max()
    recent_start = latest - pd.Timedelta(days=recent_days)
    test = frame[frame.date > recent_start].copy()
    prior = frame[frame.date <= recent_start].copy()
    dates = pd.Index(prior.date.drop_duplicates().sort_values())
    if len(dates) < 20 or test.empty:
        raise ValueError("Not enough historical dates for a one-year recent holdout.")
    cut = max(1, min(len(dates) - 1, int(len(dates) * 0.85)))
    train_end = dates[cut - 1]
    train = prior[prior.date <= train_end].copy()
    cal = prior[prior.date > train_end].copy()
    for name, part in (("train", train), ("calibration", cal), ("recent test", test)):
        if part.empty or part.target.nunique() < 2:
            raise ValueError(f"Recent evaluation has insufficient classes in {name}.")
    return train, cal, test, recent_start


def confidence_table(y_true, probabilities):
    confidence = np.maximum(probabilities, 1 - probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    bins = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.000001]
    labels = ["50-55%", "55-60%", "60-65%", "65-70%", "70-80%", "80-90%", "90-100%"]
    bucket = pd.cut(confidence, bins=bins, labels=labels, right=False, include_lowest=True)
    rows = []
    for label in labels:
        mask = bucket == label
        if int(mask.sum()) == 0:
            continue
        rows.append({
            "confidence_band": label,
            "fights": int(mask.sum()),
            "mean_confidence": round(float(confidence[mask].mean()), 4),
            "accuracy": round(float((predictions[mask] == y_true[mask]).mean()), 4),
        })
    return rows


def odds_evaluation(test, probabilities, odds_lookup):
    rows = []
    for row, probability in zip(test.itertuples(index=False), probabilities):
        key = (pd.Timestamp(row.date).normalize(), *sorted((fighter_key(row.fighter1), fighter_key(row.fighter2))))
        prices = odds_lookup.get(key)
        if not prices:
            continue
        f1_key, f2_key = fighter_key(row.fighter1), fighter_key(row.fighter2)
        if f1_key not in prices or f2_key not in prices:
            continue
        d1, d2 = prices[f1_key], prices[f2_key]
        raw1, raw2 = 1 / d1, 1 / d2
        market_p1 = raw1 / (raw1 + raw2)
        model_p1 = float(probability)
        rows.append({
            "target": int(row.target),
            "model_p1": model_p1,
            "market_p1": market_p1,
            "d1": d1,
            "d2": d2,
        })
    if not rows:
        return {"matched_fights": 0, "note": "No exact event-date and fighter-name matches."}
    matched = pd.DataFrame(rows)
    model_fav_correct = (
        ((matched.model_p1 >= 0.5) & (matched.target == 1))
        | ((matched.model_p1 < 0.5) & (matched.target == 0))
    )
    market_fav_correct = (
        ((matched.market_p1 >= 0.5) & (matched.target == 1))
        | ((matched.market_p1 < 0.5) & (matched.target == 0))
    )
    report = {
        "matched_fights": int(len(matched)),
        "model_accuracy_on_odds_matched": round(float(model_fav_correct.mean()), 4),
        "market_favourite_accuracy": round(float(market_fav_correct.mean()), 4),
        "model_vs_market_mean_probability_edge": round(float(np.mean(
            np.where(matched.model_p1 >= 0.5,
                     matched.model_p1 - matched.market_p1,
                     (1 - matched.model_p1) - (1 - matched.market_p1))
        )), 4),
        "edge_threshold_bets": {},
    }
    for threshold in (0.03, 0.05, 0.10):
        edges = np.where(
            matched.model_p1 >= 0.5,
            matched.model_p1 - matched.market_p1,
            (1 - matched.model_p1) - (1 - matched.market_p1),
        )
        chosen_decimal = np.where(matched.model_p1 >= 0.5, matched.d1, matched.d2)
        won = np.where(matched.model_p1 >= 0.5, matched.target == 1, matched.target == 0)
        selected = edges >= threshold
        count = int(selected.sum())
        if count:
            returns = np.where(won[selected], chosen_decimal[selected] - 1, -1.0)
            report["edge_threshold_bets"][f"{int(threshold * 100)}pct"] = {
                "bets": count,
                "win_rate": round(float(np.mean(won[selected])), 4),
                "flat_stake_roi": round(float(np.mean(returns)), 4),
            }
        else:
            report["edge_threshold_bets"][f"{int(threshold * 100)}pct"] = {
                "bets": 0, "win_rate": None, "flat_stake_roi": None,
            }
    return report



def historical_odds_period_evaluation(frame, odds_lookup, odds_valid, period_days=365):
    """Evaluate a one-year holdout ending at the last available odds date."""
    odds_end = odds_valid["date"].max().normalize()
    odds_start = odds_end - pd.Timedelta(days=period_days)
    test = frame[(frame.date > odds_start) & (frame.date <= odds_end)].copy()
    prior = frame[frame.date <= odds_start].copy()
    dates = pd.Index(prior.date.drop_duplicates().sort_values())
    if len(dates) < 20 or test.empty:
        return {"note": "Insufficient pre-odds history for a separate odds-period holdout."}
    cut = max(1, min(len(dates) - 1, int(len(dates) * 0.85)))
    train_end = dates[cut - 1]
    train = prior[prior.date <= train_end].copy()
    cal = prior[prior.date > train_end].copy()
    if any(part.empty or part.target.nunique() < 2 for part in (train, cal, test)):
        return {"note": "Insufficient outcome classes for the historical odds-period holdout."}

    _base_model, base_metrics = _fit_calibrated(train, cal, test, BASE_FEATURES)
    v2_model, v2_metrics = _fit_calibrated(train, cal, test, V2_FEATURES)
    probabilities = v2_model.predict_proba(test[V2_FEATURES])[:, 1]
    return {
        "period_start": str(test.date.min().date()),
        "period_end": str(test.date.max().date()),
        "train_end": str(train.date.max().date()),
        "calibration_start": str(cal.date.min().date()),
        "calibration_end": str(cal.date.max().date()),
        "train_fights": int(len(train)),
        "calibration_fights": int(len(cal)),
        "test_fights": int(len(test)),
        "baseline_metrics": base_metrics,
        "v2_metrics": v2_metrics,
        "v2_confidence_bands": confidence_table(test.target.to_numpy(), probabilities),
        "odds_comparison": odds_evaluation(test, probabilities, odds_lookup),
    }

def main():
    results = download_csv(RESULTS_URL)
    odds = download_csv(ODDS_URL)
    frame, _snapshot = build_v2_chronological_rows(results)
    train, cal, test, recent_start = recent_train_cal_test(frame)

    base_model, base_metrics = _fit_calibrated(train, cal, test, BASE_FEATURES)
    v2_model, v2_metrics = _fit_calibrated(train, cal, test, V2_FEATURES)
    v2_probabilities = v2_model.predict_proba(test[V2_FEATURES])[:, 1]
    base_probabilities = base_model.predict_proba(test[BASE_FEATURES])[:, 1]

    odds_lookup, odds_valid = make_odds_lookup(odds)
    odds_report = odds_evaluation(test, v2_probabilities, odds_lookup)

    output = {
        "results_source": RESULTS_URL,
        "odds_source": ODDS_URL,
        "recent_window_days": 365,
        "recent_test_start": str(test.date.min().date()),
        "recent_test_end": str(test.date.max().date()),
        "train_end": str(train.date.max().date()),
        "calibration_start": str(cal.date.min().date()),
        "calibration_end": str(cal.date.max().date()),
        "train_fights": int(len(train)),
        "calibration_fights": int(len(cal)),
        "recent_test_fights": int(len(test)),
        "baseline_recent_metrics": base_metrics,
        "v2_recent_metrics": v2_metrics,
        "v2_confidence_bands": confidence_table(test.target.to_numpy(), v2_probabilities),
        "odds_file_rows": int(len(odds)),
        "odds_rows_with_valid_date_and_prices": int(len(odds_valid)),
        "odds_date_min": str(odds_valid.date.min().date()) if len(odds_valid) else None,
        "odds_date_max": str(odds_valid.date.max().date()) if len(odds_valid) else None,
        "odds_comparison_recent_12m": odds_report,
        "historical_odds_overlap_evaluation": historical_odds_period_evaluation(
            frame, odds_lookup, odds_valid
        ),
    }
    print("UFC_V2_RECENT_ODDS_JSON=" + json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
