#EDA -> Featurize -> Train -> Evaluate -> SHAP
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import precision_recall_curve, auc, classification_report
import joblib
import shap
import os
import matplotlib.pyplot as plt

DATA = 'data/transactions_sample.csv'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

print('Loading', DATA)
df = pd.read_csv(DATA, parse_dates=['tx_time'])
print(df.shape)
print(df.is_fraud.mean())

# Basic EDA
print(df.head())
print(df.groupby('is_fraud').size())

# Basic feature engineering
df['hour'] = df['tx_time'].dt.hour
df['dayofweek'] = df['tx_time'].dt.dayofweek
df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)

# user-level rolling features (approximate using groupby transform)
df = df.sort_values(['user_id','tx_time'])
df['time_since_prev'] = df.groupby('user_id')['tx_time'].diff().dt.total_seconds().fillna(999999)

# simple aggregation features
agg = df.groupby('user_id')['amount'].agg(['mean','std','count']).rename(columns={'mean':'user_amt_mean','std':'user_amt_std','count':'user_txn_count'})
df = df.merge(agg, left_on='user_id', right_index=True)

# high-cardinality encoding: merchant txn rate
merchant_rate = df.groupby('merchant_id')['is_fraud'].mean().rename('merchant_fraud_rate')
df = df.merge(merchant_rate, left_on='merchant_id', right_index=True)

features = ['amount','hour','is_weekend','time_since_prev','user_amt_mean','user_amt_std','user_txn_count','merchant_fraud_rate']
X = df[features].fillna(0)
y = df['is_fraud']

# temporal split: keep latest 20% as test
df = df.sort_values('tx_time')
cut_idx = int(0.8*len(df))
train_df = df.iloc[:cut_idx]
test_df  = df.iloc[cut_idx:]

X_train = train_df[features].fillna(0)
y_train = train_df['is_fraud']
X_test = test_df[features].fillna(0)
y_test = test_df['is_fraud']

print('Train size', X_train.shape, 'Test size', X_test.shape)

clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, class_weight='balanced', random_state=42)
#clf.fit(X_train, y_train, eval_set=[(X_test,y_test)], early_stopping_rounds=30, verbose=50)
from lightgbm import early_stopping, log_evaluation

clf.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    callbacks=[early_stopping(30), log_evaluation(50)]
)

# predictions
y_proba = clf.predict_proba(X_test)[:,1]
precision, recall, thresh = precision_recall_curve(y_test, y_proba)
auprc = auc(recall, precision)
print('AUPRC', auprc)

# choose threshold by business cost (example costs)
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
print('Best threshold', best_t, 'expected cost', best_cost)

# Save model + metadata
joblib.dump({'model':clf, 'features':features, 'threshold':float(best_t)}, os.path.join(MODEL_DIR,'lgbm_fraud.pkl'))
print('Saved model to', MODEL_DIR)

# Compute SHAP values for test data
explainer = shap.TreeExplainer(clf)
shap_vals = explainer.shap_values(X_test)

# Handle LightGBM binary classifier output (list of arrays)
if isinstance(shap_vals, list) and len(shap_vals) == 2:
    shap_values_positive = shap_vals[1]  # take positive class
else:
    shap_values_positive = shap_vals

# Save first 5 rows of SHAP values to CSV
pd.DataFrame(shap_values_positive, columns=features) \
    .head() \
    .to_csv(os.path.join(MODEL_DIR, 'shap_sample.csv'), index=False)

print("Computed & saved SHAP sample")

# Create and save SHAP summary plot (PNG instead of interactive pop-up)
plt.figure()
shap.summary_plot(shap_values_positive, X_test, feature_names=features, show=False)
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'shap_summary.png'), dpi=300)
plt.close()

print("Saved SHAP summary plot to shap_summary.png")

