"""Chronological UFC V4 challenger backtest using historical FightStats."""
import json
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import requests

from ufc_v4 import train_v4_and_evaluate

BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
def read_csv(name):
    response = requests.get(f"{BASE}/{name}", timeout=90)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))

def main():
    results = read_csv("FightResults.csv")
    stats = read_csv("FightStats.csv")
    _model, metrics, _snapshot, _frame = train_v4_and_evaluate(results, stats)
    print("UFC_V4_BACKTEST_JSON=" + json.dumps(metrics, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
