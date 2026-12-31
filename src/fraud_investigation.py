
import pandas as pd
from pathlib import Path

FILE = Path("data/raw/PS_20174392719_1491204439457_log.csv")
OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FILE)

# Create transaction-level investigation indicators
df["balance_error_orig"] = (
    df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
).abs()

df["balance_error_dest"] = (
    df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
).abs()

df["origin_balance_zero"] = (
    df["oldbalanceOrg"] == 0
).astype(int)

df["destination_balance_zero"] = (
    df["oldbalanceDest"] == 0
).astype(int)

# Analyse fraud by transaction type
type_analysis = df.groupby("type").agg(
    total_transactions=("isFraud", "count"),
    fraud_cases=("isFraud", "sum"),
    average_amount=("amount", "mean")
)

type_analysis["fraud_rate_percent"] = (
    type_analysis["fraud_cases"] /
    type_analysis["total_transactions"] * 100
)

# Investigate balance inconsistencies
fraud_balance = df.groupby("isFraud").agg(
    avg_origin_balance_error=("balance_error_orig", "mean"),
    avg_destination_balance_error=("balance_error_dest", "mean")
)

# Export reports
type_analysis.to_csv(OUTPUT / "fraud_by_transaction_type.csv")
fraud_balance.to_csv(OUTPUT / "balance_investigation.csv")

print("\n===== FRAUD BY TRANSACTION TYPE =====")
print(type_analysis)

print("\n===== BALANCE INVESTIGATION =====")
print(fraud_balance)

print("\nInvestigation reports exported successfully!")

