# AI-Based Predictive Maintenance for Industrial Equipment

A Python machine-learning portfolio project for forecasting sensor readings and classifying potential equipment failures from historical measurements.

## Project workflow
1. Load CSV; validate required columns, parse timestamps and numeric sensor values, remove invalid and duplicate rows.
2. Sort observations per device and create 1–3 observation lag features for nine metrics.
3. Forecast `metric1` using a Random Forest Regressor; classify the next observed failure label using a balanced Random Forest Classifier.
4. Use chronological holdout and expanding-window TimeSeriesSplit on training timestamps.
5. Evaluate regression with RMSE, MAE and R²; evaluate classification with precision, recall, F1 and confusion counts.
6. Optionally train an LSTM on one device's `metric1` sequence.

## Dataset
`data/sample.csv` is **synthetic demonstration data**, not the original industrial dataset. Replace it with your own licensed CSV using the same columns: `date,device,failure,metric1,...,metric9`. Failure must be 0 or 1. Sensor units and meanings are not specified. Timestamps must be parseable; each device/timestamp pair must be unique after exact duplicates are removed. At least 8 distinct timestamps must remain after lagging. Lag means previous observed row, not necessarily a fixed time interval.

## Setup (Windows terminal)
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py --data data/sample.csv
```
For your own file: `python main.py --data data/your_dataset.csv`.

Optional LSTM (requires a TensorFlow-supported Python environment):
```bash
python -m pip install -r requirements-lstm.txt
python lstm_forecast.py --data data/sample.csv --device Device_1
```

## Outputs
The scripts write to `outputs/`: prepared data, cross-validation metrics, holdout metrics, predictions, classification report, forecast and classification-count plots; optional LSTM plot. Outputs are ignored by Git by default; selectively add verified results if appropriate. Run `main.py` before interpreting results. No real-world performance is claimed.

## Interpretation and limitations
The forecast is one observation ahead using actual historical readings, not a multi-step future rollout. The classifier predicts the failure label at the target observation using only earlier sensor readings; this is supervised failure classification, not unsupervised anomaly detection. A failure label may not represent an advance maintenance warning without a defined horizon. No maintenance logs or sensor units are supplied. The LSTM is a separate single-device experiment. Rare failures may make fold metrics unstable; zero-division scores are reported as zero. Results on synthetic data do not establish industrial readiness. The optional LSTM uses a training-only scaler and chronological validation.

## Project files
- `main.py`: preprocessing, regression, classification, validation and plots
- `lstm_forecast.py`: optional neural-network forecast
- `data/sample.csv`: synthetic example
- `PROJECT_REPORT.md`: project report and interview notes
- `requirements*.txt`: dependencies

## Future work
Define an actionable warning horizon, obtain maintenance logs, validate on unseen equipment and real data, tune thresholds on validation data, and monitor drift before deployment.
