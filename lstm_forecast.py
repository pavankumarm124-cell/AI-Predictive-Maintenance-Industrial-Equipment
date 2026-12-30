"""Optional LSTM one-step forecast for one device. Install requirements-lstm.txt."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from main import prepare

def main():
    from tensorflow.keras import Sequential, Input
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.utils import set_random_seed
    p=argparse.ArgumentParser(); p.add_argument('--data', default='data/sample.csv'); p.add_argument('--device', default=None); p.add_argument('--output', default='outputs'); a=p.parse_args()
    set_random_seed(42)
    df,_=prepare(a.data)
    device=a.device or df['device'].iloc[0]
    s=df[df['device']==device].sort_values('date')
    values=s[['metric1']].to_numpy(); n=len(values); window=10
    if n<50: raise ValueError('Need at least 50 prepared observations for selected device.')
    cut=int(n*.8); val=int(cut*.8)
    scaler=MinMaxScaler().fit(values[:val]); scaled=scaler.transform(values)
    X=np.array([scaled[i-window:i] for i in range(window,n)])
    y=np.array([scaled[i] for i in range(window,n)])
    v=val-window; t=cut-window
    model=Sequential([Input(shape=(window,1)),LSTM(32),Dense(1)])
    model.compile(optimizer='adam',loss='mse')
    model.fit(X[:v],y[:v],validation_data=(X[v:t],y[v:t]),epochs=20,batch_size=16,shuffle=False,callbacks=[EarlyStopping(patience=3,restore_best_weights=True)],verbose=1)
    pred=scaler.inverse_transform(model.predict(X[t:],verbose=0)).ravel()
    truth=values[cut:].ravel()
    print('Device:',device,'RMSE:',np.sqrt(mean_squared_error(truth,pred)),'MAE:',mean_absolute_error(truth,pred),'R2:',r2_score(truth,pred))
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    plt.figure(figsize=(10,4)); plt.plot(s['date'].iloc[cut:],truth,label='Actual'); plt.plot(s['date'].iloc[cut:],pred,label='Predicted'); plt.title('LSTM metric1 forecast'); plt.legend(); plt.tight_layout(); plt.savefig(out/'lstm_forecast.png'); plt.close()
if __name__=='__main__': main()
