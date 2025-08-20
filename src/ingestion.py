# simple ingestion utility
import pandas as pd

def load_transactions(path='data/transactions_sample.csv'):
    df = pd.read_csv(path, parse_dates=['tx_time'])
    return df