from ingestion import load_transactions
from featurize import featurize
import joblib
import lightgbm as lgb
import numpy as np
import os

DATA = 'data/transactions_sample.csv'
MODEL_DIR = 'models'

os.makedirs(MODEL_DIR, exist_ok=True)

def train_and_save():
    df = load_transactions(DATA)
    df, features = featurize(df)
    df = df.sort_values('tx_time')
    cut_idx = int(0.8*len(df))
    train_df = df.iloc[:cut_idx]
    test_df  = df.iloc[cut_idx:]

    X_train = train_df[features].fillna(0)
    y_train = train_df['is_fraud']
    X_test = test_df[features].fillna(0)
    y_test = test_df['is_fraud']

    clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, class_weight='balanced', random_state=42)
    clf.fit(X_train, y_train, eval_set=[(X_test,y_test)], early_stopping_rounds=30, verbose=50)

    # choose threshold by cost
    y_proba = clf.predict_proba(X_test)[:,1]
    cost_fp = 5.0
    cost_fn = 200.0
    best_t, best_cost = None, float('inf')
    for t in np.linspace(0,1,101):
        preds = (y_proba >= t).astype(int)
        fp = ((preds == 1) & (y_test == 0)).sum()
        fn = ((preds == 0) & (y_test == 1)).sum()
        cost = fp*cost_fp + fn*cost_fn
        if cost < best_cost:
            best_cost, best_t = cost, t
    joblib.dump({'model':clf, 'features':features, 'threshold':float(best_t)}, os.path.join(MODEL_DIR,'lgbm_fraud.pkl'))
    print('Saved model with threshold', best_t)

if __name__ == '__main__':
    train_and_save()