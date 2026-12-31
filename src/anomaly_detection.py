import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/raw/PS_20174392719_1491204439457_log.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/transaction_anomalies.csv"

q1 = None
q3 = None
count = 0

# First pass: calculate amount quartiles
amounts = []

for chunk in pd.read_csv(INPUT_FILE, usecols=["amount"], chunksize=200_000):
    amounts.append(chunk["amount"])

all_amounts = pd.concat(amounts)

q1 = all_amounts.quantile(0.25)
q3 = all_amounts.quantile(0.75)

iqr = q3 - q1
upper_limit = q3 + 1.5 * iqr

# Second pass: extract unusual transactions
first_write = True

for chunk in pd.read_csv(INPUT_FILE, chunksize=200_000):
    anomalies = chunk[chunk["amount"] > upper_limit].copy()

    if not anomalies.empty:
        anomalies["anomaly_reason"] = "Amount above IQR upper limit"
        anomalies.to_csv(
            OUTPUT_FILE,
            mode="w" if first_write else "a",
            header=first_write,
            index=False
        )
        first_write = False
        count += len(anomalies)

if first_write:
    pd.DataFrame().to_csv(OUTPUT_FILE, index=False)

print("Transaction anomaly analysis completed!")
print("IQR upper limit:", round(upper_limit, 2))
print("Unusual transactions:", count)
print("Saved:", OUTPUT_FILE)