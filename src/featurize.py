import pandas as pd

def featurize(df):
    df = df.copy()
    df['hour'] = df['tx_time'].dt.hour
    df['dayofweek'] = df['tx_time'].dt.dayofweek
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)
    df = df.sort_values(['user_id','tx_time'])
    df['time_since_prev'] = df.groupby('user_id')['tx_time'].diff().dt.total_seconds().fillna(999999)
    agg = df.groupby('user_id')['amount'].agg(['mean','std','count']).rename(columns={'mean':'user_amt_mean','std':'user_amt_std','count':'user_txn_count'})
    df = df.merge(agg, left_on='user_id', right_index=True)
    merchant_rate = df.groupby('merchant_id')['is_fraud'].mean().rename('merchant_fraud_rate')
    df = df.merge(merchant_rate, left_on='merchant_id', right_index=True)
    features = ['amount','hour','is_weekend','time_since_prev','user_amt_mean','user_amt_std','user_txn_count','merchant_fraud_rate']
    return df, features