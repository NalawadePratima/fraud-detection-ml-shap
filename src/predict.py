from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from datetime import datetime

app = FastAPI()
MODEL = joblib.load('models/lgbm_fraud.pkl')
clf = MODEL['model']
FEATURES = MODEL['features']
THRESH = MODEL['threshold']

class Txn(BaseModel):
    transaction_id: str
    user_id: str
    amount: float
    tx_time: str
    merchant_id: str
    device_id: str = None
    ip: str = None
    country: str = None
    entry_channel: str = None

@app.post('/score')
def score(txn: Txn):
    # minimal featurization; in prod use feature store or online aggregator
    t = datetime.fromisoformat(txn.tx_time)
    row = {
        'amount': txn.amount,
        'hour': t.hour,
        'is_weekend': int(t.weekday() in (5,6)),
        'time_since_prev': 3600.0,
        'user_amt_mean': txn.amount,
        'user_amt_std': 0.0,
        'user_txn_count': 1,
        'merchant_fraud_rate': 0.0
    }
    X = pd.DataFrame([row])[FEATURES].fillna(0)
    proba = float(clf.predict_proba(X)[:,1])
    decision = 1 if proba >= THRESH else 0
    return {'transaction_id': txn.transaction_id, 'fraud_proba': proba, 'decision_block': bool(decision), 'threshold': THRESH}