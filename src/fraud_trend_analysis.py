
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/raw/PS_20174392719_1491204439457_log.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/fraud_trends.csv"

results = []

for chunk in pd.read_csv(INPUT_FILE, chunksize=200_000):
    summary = chunk.groupby("step").agg(
        total_transactions=("amount", "count"),
        total_amount=("amount", "sum"),
        fraud_transactions=("isFraud", "sum"),
        fraud_amount=("amount", lambda x: x[chunk.loc[x.index, "isFraud"] == 1].sum())
    )
    results.append(summary)

final = pd.concat(results).groupby(level=0).sum()

final["fraud_rate_percent"] = (
    final["fraud_transactions"] / final["total_transactions"] * 100
)

final = final.reset_index().sort_values("step")

final.to_csv(OUTPUT_FILE, index=False)

print("Fraud trend analysis completed!")
print(final.head(10))
print("Saved:", OUTPUT_FILE)
