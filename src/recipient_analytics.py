import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data/raw/PS_20174392719_1491204439457_log.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/recipient_risk_analysis.csv"

chunks = []

for chunk in pd.read_csv(RAW_FILE, chunksize=200_000):
    summary = chunk.groupby("nameDest").agg(
        total_transactions=("amount", "count"),
        total_received=("amount", "sum"),
        average_transaction=("amount", "mean"),
        fraud_transactions=("isFraud", "sum")
    )
    chunks.append(summary)

result = pd.concat(chunks).groupby(level=0).sum()

result["average_transaction"] = (
    result["total_received"] / result["total_transactions"]
)

result["fraud_rate_percent"] = (
    result["fraud_transactions"] / result["total_transactions"] * 100
)

result["risk_category"] = "Normal Review"

result.loc[
    result["fraud_transactions"] > 0, "risk_category"
] = "Fraud History"

result.loc[
    result["total_transactions"] >= result["total_transactions"].quantile(0.95),
    "risk_category"
] = "High Transaction Volume"

result = result.sort_values(
    by=["fraud_transactions", "total_received"],
    ascending=False
)

result.to_csv(OUTPUT_FILE)

print("Recipient risk analysis completed!")
print(f"Output saved: {OUTPUT_FILE}")
print(result.head(10))