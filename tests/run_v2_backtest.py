"""Run a chronological V2-vs-baseline backtest on the public UFC results CSV."""
import json
import pandas as pd
import requests

from ufc_v2 import train_v2_and_evaluate

DATA_URL = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data/FightResults.csv"

response = requests.get(DATA_URL, timeout=60)
response.raise_for_status()
from io import StringIO
results = pd.read_csv(StringIO(response.text))

model, metrics, snapshot, frame = train_v2_and_evaluate(results)
print("UFC_V2_BACKTEST_JSON=" + json.dumps({
    "source": DATA_URL,
    "source_rows": int(len(results)),
    "usable_decisive_fights": int(len(frame)),
    **metrics,
}, indent=2, sort_keys=True))
