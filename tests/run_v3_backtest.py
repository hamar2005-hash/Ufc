"""Chronological V3 challenger backtest."""
import json
import sys
from pathlib import Path

# When invoked as `python tests/run_v3_backtest.py`, Python puts tests/ on
# sys.path rather than the repository root. Add the project root explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from io import StringIO
import pandas as pd
import requests

from ufc_v3 import train_v3_and_evaluate

URL = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data/FightResults.csv"

def main():
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    results = pd.read_csv(StringIO(response.text))
    _model, metrics, _snapshot, _frame = train_v3_and_evaluate(results)
    print("UFC_V3_BACKTEST_JSON=" + json.dumps(metrics, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
