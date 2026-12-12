# UFC Predictor V2 experiment

This branch contains an isolated challenger model. It does not replace or alter
the live app's current model.

## What is new

- Opponent-quality history: average pre-bout Elo of previous opponents.
- Recency-weighted form with a 365-day exponential half-life.
- Separate Elo ratings for KO/TKO, submission and decision outcomes.
- Event-date isolation: every bout on a card is featurised before any result
  from that date updates fighter state.
- A chronological train/calibration/test comparison against the existing
  nine-feature model on exactly the same date partitions.

## Run the tests

Install the packages in `requirements.txt`, then run:

```bash
python -m unittest discover -s tests -v
```

## Run an experiment

The historical results CSV must contain `Date`, `Fighter 1`, `Fighter 2`
and `Result`; a `Method` column is used for method-specific Elo.

```python
import pandas as pd
from ufc_v2 import train_v2_and_evaluate

results = pd.read_csv("data/FightResults.csv")
model, metrics, snapshot, frame = train_v2_and_evaluate(results)
print(metrics)
```

The V2 model should only be promoted after its untouched test-period log loss,
Brier score and balanced accuracy are compared with the incumbent. Accuracy
alone is not sufficient. No claimed improvement is assumed by this branch.
