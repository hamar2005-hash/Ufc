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

## Strict recent-window audit

CI also runs `tests/run_v4_recent_audit.py`. It reserves the newest 365 days
of available decisive fights as a separate holdout. Training and calibration
use only earlier event dates; the older test partition from the historical
split is discarded. V2, V3 and V4 are fit and calibrated on the same earlier
data, then compared on the same recent fights.

The report includes paired bootstrap 95% intervals for V4's accuracy,
log-loss and Brier-score differences versus V2 and V3, confidence-band sample
sizes and accuracy, monthly comparisons, and recent FightStats match rates.
The recent holdout must contain at least 200 fights. These are predictive
metrics only and do not establish betting profitability.

## V4.5 hybrid experiment

`tests/run_v45_hybrid_audit.py` evaluates a V4.5 challenger without
changing V4's feature set or app integration. It tests V4's existing
calibrated probabilities against V5-style raw and Platt-calibrated candidates,
using V5's inner chronological regularisation selection. A blend weight and
candidate method are selected only on a separate pre-holdout validation
period. The chosen blend is then evaluated on two non-overlapping untouched
365-day periods: 2024-11-22 to 2025-11-21 and 2025-11-22 to 2026-11-21.

Each fold has separate chronological model-fit, calibration, blend-selection
and holdout periods. The report includes accuracy, balanced accuracy, Brier,
log loss, calibration error, confidence bands and paired bootstrap intervals
for the hybrid versus V4. Isotonic is excluded because prior V5 tests did not
show a reliable benefit. No new fighter-stat features are added; V4's
striking/grappling feature set remains unchanged.

V4.5 is an isolated experiment. It is not promoted or connected to the app,
and results do not establish betting profitability.

## V4.6 opponent-adjusted performance experiment

`ufc_v46.py` adds three historical features to V4: opponent-adjusted significant
strikes landed per minute, opponent-adjusted significant-strike differential,
and opponent-adjusted takedown accuracy. Each prior performance is normalized
against the opponent's pre-fight strike allowance/output or takedown defence.
The league reference values are updated only from earlier event dates. Current
bout statistics are added to adjusted histories only after all bouts on the
same event date have been featurised.

`tests/run_v46_audit.py` compares V4 and V4.6 on the same two untouched
chronological windows used in the V4.5 experiment. Each model receives identical
training and calibration partitions within a window. Paired bootstrap intervals
are reported for accuracy, Brier score and log loss. The experiment remains
isolated from the app and does not establish betting profitability.
