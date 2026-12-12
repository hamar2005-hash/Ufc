# UFC Predictor V4 experiment

V4 is an isolated challenger on `ufc-predictor-v2`. It does not alter the live
app or promote V2/V3/V4.

## New historical performance features

V4 adds pre-fight, recency-weighted fighter history for:
- significant strikes landed and absorbed per minute
- significant-strike accuracy and differential per minute
- knockdowns per 15 minutes
- takedown attempts per 15 minutes, accuracy and defence
- submission attempts, clinch strikes and ground strikes per 15 minutes

A two-year exponential half-life and a bounded recent history reduce the
influence of very old performances. Rate denominators use recorded fight time.
Undefined accuracy/defence rates receive neutral priors rather than being
treated as perfect performance.

## Leakage controls

FightStats is joined on normalized event date and fighter name. Duplicate
date/name keys fail loudly. All bouts on an event date are featurised before
any statistics from that date are added to fighter histories. Same-bout stats
can only update the fighter's history for later events.

## Evaluation

V2, V3 and V4 are compared on identical chronological train/calibration/test
event-date partitions. The final test period is not used to select features,
regularisation or calibration. Report accuracy, balanced accuracy, Brier score
and log loss. A small accuracy gain is insufficient if probability quality
gets worse.

This remains a research model, not evidence of a profitable betting edge.
