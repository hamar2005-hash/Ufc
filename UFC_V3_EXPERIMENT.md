# UFC Predictor V3 experiment

V3 is an isolated challenger on `ufc-predictor-v2`. It does not replace the live
app, the incumbent model, or the V2 experiment.

## First experiment: lean features and debutant handling

V3 removes fields identified as highly redundant in the V2 training-only audit:
- wins difference (strongly correlated with total experience)
- recent-5 and recent-10 form (strongly correlated with recency-weighted form)

It retains Elo, experience, win rate, streak, layoff, recency-weighted form,
opponent quality and method-specific Elo. It adds two pre-event indicators:
- signed debut-status difference (fighter 1 debuting minus fighter 2 debuting)
- both fighters debuting

All comparisons use identical chronological train/calibration/test event-date
partitions. The final test is not used for feature selection or calibration.

## Fight-statistics source audit

The workflow inspects the UFC-Almanac FightStats feed for date/name join quality,
duplicate keys, available performance columns and coverage. This is diagnostic
only. Same-bout statistics can update a fighter's history after the event, but
must never be used to predict that same bout.

## Promotion rule

V3 remains experimental unless it improves the untouched chronological results
against V2 on proper probability metrics (Brier and log loss), with accuracy and
balanced accuracy reported alongside them. A small accuracy gain alone is not
enough. Negative or unproven betting returns mean it is not a real-money betting
system.
