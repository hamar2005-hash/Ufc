"""Run a chronological V2-vs-baseline backtest on the public UFC results CSV."""
import json
import sys
from pathlib import Path
from io import StringIO

import pandas as pd
import requests

# The script is executed from tests/, so add the repository root to the
# import path before importing the project module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_v2 import train_v2_and_evaluate

DATA_URL = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data/FightResults.csv"

response = requests.get(DATA_URL, timeout=60)
response.raise_for_status()
results = pd.read_csv(StringIO(response.text))

model, metrics, snapshot, frame = train_v2_and_evaluate(results)
print("UFC_V2_BACKTEST_JSON=" + json.dumps({
    "source": DATA_URL,
    "source_rows": int(len(results)),
    "usable_decisive_fights": int(len(frame)),
    **metrics,
}, indent=2, sort_keys=True))
