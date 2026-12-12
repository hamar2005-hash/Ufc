# UFC Predictor V5 calibration experiment

V5 is an isolated calibration challenger on `ufc-predictor-v2`. It does not
modify V4 features, the live app, the production model or deployment.

## Hypothesis

V4's recent-window results were promising, but its confidence bands showed
some overconfidence and non-monotonic accuracy. V5 tests whether probability
calibration improves reliability without adding more features.

## Methods

The V4 feature set is held fixed. The newest 365 days are reserved as a final
chronological holdout. Earlier data is divided into a model-training period
and a later calibration period.

The base model's regularisation C is selected using an inner chronological
split of the training period only. The selected model is then refit on all
training-period fights. Platt scaling (logistic calibration) and isotonic
regression are fitted only on the later calibration period. The recent
holdout is not used for C selection, calibration fitting or model choice.

The report compares:
- V4's existing training/calibration pipeline
- V5 raw probabilities (no additional calibration)
- V5 Platt scaling
- V5 isotonic regression

## Evaluation

Report accuracy, balanced accuracy, Brier score, log loss, 10-bin expected
calibration error, and confidence-band sample sizes/accuracy. Paired
bootstrap intervals compare Brier and log-loss differences with the existing
V4 pipeline. Calibration is judged on unseen recent fights, not on the
calibration data used to fit the mapping.

Isotonic calibration can overfit smaller calibration samples, so it is not
assumed to be superior. A method should only be considered for later
promotion if it improves probability quality on the untouched holdout and
does not materially damage discrimination or confidence ordering.

This is a predictive calibration experiment, not a betting ROI test. V5 is
not integrated into the app and is not promoted by this work.

## Independent second holdout

A second validation is run on the adjacent prior-year period, 2024-11-22
through 2025-11-21. This period does not overlap the original V5 holdout
(2025-11-22 through 2026-11-21). For this second test, model training,
chronological regularisation selection and probability calibration all use
only fights dated before 2024-11-22.

The primary comparison is V5 raw probabilities against the existing V4
pipeline on exactly the same second holdout. It reports accuracy, balanced
accuracy, Brier score, log loss, 10-bin expected calibration error,
confidence-band results and paired bootstrap intervals for Brier/log-loss
differences. This is an independent temporal validation, not an ROI test.
V5 remains isolated and is not promoted or integrated into the app.
