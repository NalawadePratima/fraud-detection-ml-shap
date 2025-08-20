import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

RND = 42
np.random.seed(RND)
random.seed(RND)

N_USERS = 2000
N_MERCHANTS = 300
N_TXNS = 200000

user_ids = [f'user_{i}' for i in range(N_USERS)]
merchant_ids = [f'merchant_{i}' for i in range(N_MERCHANTS)]

start = datetime.now() - timedelta(days=60)

rows = []
for i in range(N_TXNS):
    tx_time = start + timedelta(seconds=int(np.random.exponential(scale=300))) + timedelta(seconds=i)
    user = random.choice(user_ids)
    merchant = random.choice(merchant_ids)
    amount = max(1.0, float(np.random.lognormal(mean=3.0, sigma=1.2)))
    # introduce some heavy hitters
    if random.random() < 0.001:
        amount *= 50
    device_id = f'device_{random.randint(0, N_USERS*2)}'
    ip = f'10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}'
    country = random.choice(['IN','US','GB','NG','RU','CN','BR'])
    entry_channel = random.choice(['web','app'])
    
    # simple fraud rule simulation
    is_fraud = 0
    # high amount + new device + foreign country
    if amount > 1000 and random.random() < 0.6:
        is_fraud = 1
    # burst of txns from same user in a short time
    if random.random() < 0.0008:
        is_fraud = 1
    # random noise
    if random.random() < 0.0005:
        is_fraud = 1

    rows.append({
        'transaction_id': f'tx_{i}',
        'user_id': user,
        'merchant_id': merchant,
        'amount': round(amount,2),
        'tx_time': tx_time.isoformat(),
        'device_id': device_id,
        'ip': ip,
        'country': country,
        'entry_channel': entry_channel,
        'is_fraud': is_fraud
    })

# shuffle and save
random.shuffle(rows)
df = pd.DataFrame(rows)
df.to_csv('data/transactions_sample.csv', index=False)
print('Wrote data/transactions_sample.csv', df.shape)