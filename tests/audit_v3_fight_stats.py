"""Inspect whether historical fight-stat rows can safely support V3 features.

This is a source audit only. It does not train a model or use same-bout stats
as predictors. Same-event statistics are labels/history updates, never inputs.
"""
import json
from io import StringIO

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
RESULTS_URL = f"{BASE}/FightResults.csv"
STATS_URL = f"{BASE}/FightStats.csv"

def get_csv(url):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))

def key(value):
    import unicodedata
    value = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    value = "".join(ch for ch in value if ch.isalnum() or ch.isspace())
    return " ".join(value.split())

def main():
    results, stats = get_csv(RESULTS_URL), get_csv(STATS_URL)
    required = {"Date", "Fighter 1", "Fighter 2", "Result"}
    if not required.issubset(results.columns):
        raise ValueError(f"Results source missing: {sorted(required - set(results.columns))}")
    if not {"Date", "Name"}.issubset(stats.columns):
        raise ValueError("FightStats must contain Date and Name to be chronologically joined.")

    rdate = pd.to_datetime(results["Date"], format="mixed", dayfirst=True, errors="coerce").dt.normalize()
    sdate = pd.to_datetime(stats["Date"], format="mixed", dayfirst=True, errors="coerce").dt.normalize()
    valid_results = results[rdate.notna()].copy()
    valid_results["_date"] = rdate[rdate.notna()]
    s = stats.copy()
    s["_date"] = sdate
    s["_fighter"] = s["Name"].map(key)
    s = s[s["_date"].notna() & s["_fighter"].ne("")]
    counts = s.groupby(["_date", "_fighter"]).size()
    unique_keys = set(counts[counts == 1].index.tolist())

    expected = []
    for _, row in valid_results.iterrows():
        day = row["_date"]
        expected.extend([(day, key(row["Fighter 1"])), (day, key(row["Fighter 2"]))])
    expected = [(d, f) for d, f in expected if f]
    matched = sum((d, f) in unique_keys for d, f in expected)
    duplicate_keys = int((counts > 1).sum())

    performance_candidates = [
        "Knockdowns", "Sig Strikes Landed", "Sig Strikes Attempted",
        "Sig Strikes Absorbed", "Takedowns", "Takedown Attempts",
        "Submission Attempts", "Clinch Strikes", "Ground Strikes",
        "Time", "Round",
    ]
    report = {
        "results_rows": int(len(results)),
        "fight_stats_rows": int(len(stats)),
        "fight_stats_columns": list(stats.columns),
        "stats_date_min": str(s["_date"].min().date()) if len(s) else None,
        "stats_date_max": str(s["_date"].max().date()) if len(s) else None,
        "valid_stats_date_name_keys": int(len(counts)),
        "duplicate_date_name_keys": duplicate_keys,
        "expected_result_fighter_rows": int(len(expected)),
        "uniquely_matched_fighter_rows": int(matched),
        "unique_match_rate": round(matched / max(1, len(expected)), 4),
        "available_performance_columns": [c for c in performance_candidates if c in stats.columns],
        "numeric_nonblank_counts": {
            c: int(pd.to_numeric(stats[c], errors="coerce").notna().sum())
            for c in performance_candidates if c in stats.columns
        },
        "note": "A same-bout stat row may only update fighter history after that event. It must never be joined as a predictor for its own bout.",
    }
    print("UFC_V3_FIGHT_STATS_AUDIT_JSON=" + json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
