"""Data and feature audit for the isolated UFC V2 challenger.

This is diagnostic only: it does not change model features or select a winner.
All subgroup predictions use the same chronological train/calibration/test split.
"""
import json
import sys
from collections import Counter
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_v2 import BASE_FEATURES, V2_FEATURES, _chronological_split, _fit_calibrated, build_v2_chronological_rows, fighter_key

DATA_URL = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data/FightResults.csv"


def download_results():
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def source_audit(raw):
    required = {"Date", "Fighter 1", "Fighter 2", "Result"}
    missing = sorted(required - set(raw.columns))
    if missing:
        return {"missing_required_columns": missing}
    dates = pd.to_datetime(raw["Date"], format="mixed", dayfirst=True, errors="coerce").dt.normalize()
    f1 = raw["Fighter 1"].fillna("").map(fighter_key)
    f2 = raw["Fighter 2"].fillna("").map(fighter_key)
    result = pd.to_numeric(raw["Result"], errors="coerce")
    pairs = pd.DataFrame({"date": dates, "pair": [tuple(sorted(pair)) for pair in zip(f1, f2)]})
    valid = dates.notna() & result.isin([1, 2]) & f1.ne("") & f2.ne("") & f1.ne(f2)
    appearances = pd.concat([
        pd.DataFrame({"date": dates, "fighter": f1}),
        pd.DataFrame({"date": dates, "fighter": f2}),
    ])
    appearances = appearances[appearances.date.notna() & appearances.fighter.ne("")]
    repeats = appearances.groupby(["date", "fighter"]).size()
    method_col = next((c for c in ("Method", "method") if c in raw.columns), None)
    division_col = next((c for c in ("Weight Class", "weight_class", "Division", "division") if c in raw.columns), None)
    return {
        "source_rows": int(len(raw)),
        "columns": list(raw.columns),
        "invalid_dates": int(dates.isna().sum()),
        "invalid_or_non_decisive_results": int((~result.isin([1, 2])).sum()),
        "blank_fighter_names": int((f1.eq("") | f2.eq("")).sum()),
        "self_matchups": int((f1 == f2).sum()),
        "duplicate_date_and_fighter_pair_rows": int(pairs.duplicated().sum()),
        "same_day_repeat_fighter_appearances": int((repeats > 1).sum()),
        "usable_decisive_rows": int(valid.sum()),
        "date_min": str(dates[valid].min().date()) if valid.any() else None,
        "date_max": str(dates[valid].max().date()) if valid.any() else None,
        "method_column": method_col,
        "method_nonblank_rows": int(raw[method_col].notna().sum()) if method_col else 0,
        "division_column": division_col,
        "division_nonblank_rows": int(raw[division_col].notna().sum()) if division_col else 0,
    }


def experience_metadata(frame):
    """Count each fighter's prior UFC bouts using pre-event state only."""
    counts = Counter()
    metadata = {}
    for day, group in frame.groupby("date", sort=True):
        pending = []
        for idx, row in group.iterrows():
            a, b = fighter_key(row.fighter1), fighter_key(row.fighter2)
            ea, eb = counts[a], counts[b]
            if ea == 0 and eb == 0:
                bucket = "both debuting"
            elif ea == 0 or eb == 0:
                bucket = "one debuting"
            else:
                bucket = "both experienced"
            metadata[idx] = {
                "fighter1_prior_bouts": ea,
                "fighter2_prior_bouts": eb,
                "experience_group": bucket,
            }
            pending.append((a, b))
        for a, b in pending:
            counts[a] += 1
            counts[b] += 1
    return pd.DataFrame.from_dict(metadata, orient="index").reindex(frame.index)


def group_metrics(name, group, probabilities):
    if len(group) < 25:
        return None
    y = group.target.to_numpy()
    p = np.clip(probabilities.loc[group.index].to_numpy(), 1e-6, 1 - 1e-6)
    return {
        "group": str(name),
        "fights": int(len(group)),
        "accuracy": round(float(accuracy_score(y, p >= 0.5)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 5),
    }


def main():
    raw = download_results()
    frame, _snapshot = build_v2_chronological_rows(raw)
    train, cal, test = _chronological_split(frame)
    model, model_metrics = _fit_calibrated(train, cal, test, V2_FEATURES)
    probabilities = pd.Series(model.predict_proba(test[V2_FEATURES])[:, 1], index=test.index)

    feature_report = {}
    for feature in V2_FEATURES:
        values = pd.to_numeric(train[feature], errors="coerce")
        feature_report[feature] = {
            "missing_train": int(values.isna().sum()),
            "unique_train_values": int(values.nunique(dropna=True)),
            "std_train": round(float(values.std()), 6) if values.notna().any() else None,
            "target_correlation_train": round(float(values.corr(train.target)), 5)
                if values.nunique(dropna=True) > 1 else None,
        }

    corr = train[V2_FEATURES].corr().abs()
    redundant_pairs = []
    for i, left in enumerate(V2_FEATURES):
        for right in V2_FEATURES[i + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value) and value >= 0.90:
                redundant_pairs.append({"feature_a": left, "feature_b": right, "abs_correlation": round(float(value), 4)})

    metadata = experience_metadata(frame)
    test_meta = test.join(metadata)
    experience_groups = []
    for name, group in test_meta.groupby("experience_group"):
        report = group_metrics(name, group, probabilities)
        if report:
            experience_groups.append(report)

    temporal_groups = []
    test_dates = pd.Index(test.date.drop_duplicates().sort_values())
    date_chunks = np.array_split(test_dates.to_numpy(), 4)
    for number, chunk in enumerate(date_chunks, start=1):
        if len(chunk) == 0:
            continue
        group = test[test.date.isin(chunk)]
        report = group_metrics(f"chronological_period_{number}", group, probabilities)
        if report:
            report["start"] = str(group.date.min().date())
            report["end"] = str(group.date.max().date())
            temporal_groups.append(report)

    output = {
        "source": DATA_URL,
        "source_audit": source_audit(raw),
        "model_test": {
            "train_fights": int(len(train)),
            "calibration_fights": int(len(cal)),
            "test_fights": int(len(test)),
            "test_start": str(test.date.min().date()),
            "test_end": str(test.date.max().date()),
            **model_metrics,
        },
        "feature_audit_train_only": feature_report,
        "highly_correlated_feature_pairs_abs_ge_0_90": redundant_pairs,
        "test_accuracy_by_fighter_experience": experience_groups,
        "test_accuracy_by_chronological_period": temporal_groups,
        "interpretation_note": "Diagnostics only. Do not select features from the final test set; use a new untouched holdout after any model changes.",
    }
    print("UFC_V2_DATA_AUDIT_JSON=" + json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
