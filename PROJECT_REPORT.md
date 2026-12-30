# Predictive Maintenance for Industrial Equipment

## Objective
Explore whether historical equipment sensor readings can forecast future sensor values and identify failure conditions, with the aim of supporting maintenance planning.

## Data and preparation
The schema contains date, device, failure and metric1–metric9. The included sample is synthetic; the original dataset and actual results are not included. Parse timestamps, convert sensor values to numeric, remove invalid and duplicate records, and sort within each device. Create three lagged readings per metric without crossing device boundaries. Do not use future time-to-failure as an input: it would leak future information.

## Models
Random Forest Regression predicts metric1 from prior sensor values. Random Forest Classification predicts the target row's failure label using earlier readings, with balanced class weights. This is supervised classification, not an unsupervised anomaly detector. An optional LSTM uses a ten-observation window to forecast metric1 for one device; scaling is fitted on the training portion only.

## Validation and evaluation
Use chronological holdout and expanding-window cross-validation on training timestamps. Regression metrics: MAE, RMSE and R². Classification metrics: precision, recall, F1 and TN/FP/FN/TP counts. False negatives represent missed failures; false positives represent false alarms. Inspect output files after running the code; no measured scores are asserted here.

## Challenges and limitations
Failure events may be rare; device histories must remain separate; temporal leakage must be avoided. The dataset does not specify sensor units, maintenance logs or a warning horizon. The sample is synthetic and cannot establish real-world effectiveness. The forecast is one observed step ahead, not a fixed-duration or multi-step forecast.

## Future improvements
Use real equipment data, define a warning horizon, evaluate on unseen devices, compare with a naive persistence baseline, tune decision thresholds on validation data, and integrate maintenance logs.

## Interview summary
I built a time-aware predictive maintenance pipeline using sensor histories. I cleaned records, generated device-specific lag features, and trained Random Forest regression and classification models. I used chronological validation and evaluated forecast errors and failure detection separately. I also included an optional LSTM experiment. I would verify performance on real equipment data before deployment.
