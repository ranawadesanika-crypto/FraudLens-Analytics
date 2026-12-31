
import pandas as pd
from pathlib import Path

FILE = Path("data/raw/PS_20174392719_1491204439457_log.csv")
OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FILE)

# 1. Overall fraud statistics
total = len(df)
fraud = int(df["isFraud"].sum())

print("\n===== FRAUD OVERVIEW =====")
print("Total transactions:", f"{total:,}")
print("Fraudulent transactions:", f"{fraud:,}")
print("Fraud percentage:", round(fraud / total * 100, 4), "%")

# 2. Fraud by transaction type
print("\n===== FRAUD BY TYPE =====")
print(df.groupby("type")["isFraud"].agg(
    total_transactions="count",
    fraud_cases="sum"
).sort_values("fraud_cases", ascending=False))

# 3. Fraud amount analysis
print("\n===== FRAUD AMOUNT ANALYSIS =====")
print(df.groupby("isFraud")["amount"].agg(
    ["count", "mean", "median", "max"]
))

# 4. Fraud by transaction hour
df["hour"] = df["step"] % 24

print("\n===== FRAUD BY HOUR =====")
print(df[df["isFraud"] == 1].groupby("hour").size())

# 5. Export suspicious transactions
suspicious = df[df["isFraud"] == 1].copy()
suspicious.to_csv(OUTPUT / "historical_fraud_transactions.csv", index=False)

print("\nAnalysis completed!")
print("Fraud records exported successfully.")
