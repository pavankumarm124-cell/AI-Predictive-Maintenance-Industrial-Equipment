"""Predictive maintenance demo. Run: python main.py --data data/sample.csv"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import TimeSeriesSplit

METRICS = [f'metric{i}' for i in range(1, 10)]

def prepare(path):
    df = pd.read_csv(path)
    required = ['date', 'device', 'failure'] + METRICS
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df[required].copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce', utc=True)
    for c in ['failure'] + METRICS:
        df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=required)
    df = df[df['failure'].isin([0, 1])].copy()
    df['failure'] = df['failure'].astype(int)
    df['device'] = df['device'].astype(str)
    df = df.drop_duplicates().sort_values(['device', 'date'])
    if df.duplicated(['device', 'date']).any():
        raise ValueError('Conflicting records for the same device and timestamp; resolve before training.')
    # Lags are per device, never across devices. Target is next observed row.
    g = df.groupby('device', sort=False)
    features = []
    for c in METRICS:
        for lag in (1, 2, 3):
            name = f'{c}_lag{lag}'
            df[name] = g[c].shift(lag)
            features.append(name)
    df = df.dropna(subset=features).sort_values(['date', 'device']).reset_index(drop=True)
    if df.empty:
        raise ValueError('Not enough valid observations per device after cleaning and lagging.')
    return df, features

def evaluate(train, test, features, out=None):
    Xtr, Xte = train[features], test[features]
    reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    reg.fit(Xtr, train['metric1'])
    pred = reg.predict(Xte)
    truth = test['metric1'].to_numpy()
    rmse = float(np.sqrt(mean_squared_error(truth, pred)))
    mae = float(mean_absolute_error(truth, pred))
    r2 = float(r2_score(truth, pred)) if len(truth) > 1 else float('nan')
    # Label is failure at the target row; all features are earlier readings.
    clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    clf.fit(Xtr, train['failure'])
    cls = clf.predict(Xte)
    cm = confusion_matrix(test['failure'], cls, labels=[0, 1])
    report = classification_report(test['failure'], cls, labels=[0, 1], output_dict=True, zero_division=0)
    scores = {'rmse': rmse, 'mae': mae, 'r2': r2, 'precision': report['1']['precision'],
              'recall': report['1']['recall'], 'f1': report['1']['f1-score'],
              'tn': int(cm[0,0]), 'fp': int(cm[0,1]), 'fn': int(cm[1,0]), 'tp': int(cm[1,1])}
    if out:
        pd.DataFrame([scores]).to_csv(out/'test_metrics.csv', index=False)
        pd.DataFrame({'date': test['date'].astype(str), 'device': test['device'],
                      'actual_metric1': truth, 'predicted_metric1': pred,
                      'actual_failure': test['failure'], 'predicted_failure': cls}).to_csv(out/'predictions.csv', index=False)
        (out/'classification_report.txt').write_text(classification_report(test['failure'], cls, labels=[0,1], zero_division=0), encoding='utf-8')
        # Plot one device to avoid connecting unrelated equipment readings.
        device = test['device'].iloc[0]
        mask = (test['device'] == device).to_numpy()
        plt.figure(figsize=(10, 4)); plt.plot(test.loc[mask, 'date'], truth[mask], label='Actual'); plt.plot(test.loc[mask, 'date'], pred[mask], label='Predicted'); plt.title(f'metric1 forecast: {device}'); plt.xlabel('Time'); plt.ylabel('metric1'); plt.legend(); plt.tight_layout(); plt.savefig(out/'forecast.png'); plt.close()
        plt.figure(figsize=(7, 4)); plt.bar(['TN','FP','FN','TP'], cm.ravel()); plt.title('Failure prediction counts'); plt.ylabel('Observations'); plt.tight_layout(); plt.savefig(out/'classification_counts.png'); plt.close()
    return scores

def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', default='data/sample.csv'); p.add_argument('--output', default='outputs'); args = p.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    df, features = prepare(args.data)
    # Split unique timestamps so equal-time records never cross a boundary.
    times = df['date'].drop_duplicates().sort_values().to_numpy()
    if len(times) < 8:
        raise ValueError('Need at least 8 distinct timestamps after lagging for this demo.')
    cut = max(1, int(len(times)*0.8)); train_times, test_times = times[:cut], times[cut:]
    train = df[df['date'].isin(train_times)]; test = df[df['date'].isin(test_times)]
    df.to_csv(out/'prepared_data.csv', index=False)
    n_splits = min(3, len(train_times)-1)
    rows = []
    for fold, (a,b) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(train_times), 1):
        tr = train[train['date'].isin(train_times[a])]; va = train[train['date'].isin(train_times[b])]
        rows.append({'fold': fold, **evaluate(tr, va, features)})
    pd.DataFrame(rows).to_csv(out/'cross_validation.csv', index=False)
    scores = evaluate(train, test, features, out)
    print('Holdout results:', scores)
    print('Outputs:', out.resolve())
    print('Failure label is at the target row; this is a one-observation-ahead task, not a guaranteed warning.')
if __name__ == '__main__': main()
