
import pandas as pd
from pathlib import Path

FILE = Path("data/raw/PS_20174392719_1491204439457_log.csv")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading transaction data...")

df = pd.read_csv(FILE)

# Origin customer analysis
customer = df.groupby("nameOrig").agg(
    total_transactions=("amount", "count"),
    total_amount=("amount", "sum"),
    average_amount=("amount", "mean"),
    fraud_transactions=("isFraud", "sum")
).reset_index()

customer["fraud_rate"] = (
    customer["fraud_transactions"] /
    customer["total_transactions"]
)

customer["customer_risk_category"] = "Normal"

customer.loc[
    customer["fraud_transactions"] > 0,
    "customer_risk_category"
] = "Fraud History"

customer.loc[
    customer["total_amount"] >
    customer["total_amount"].quantile(0.99),
    "customer_risk_category"
] = "High Transaction Volume"

# Export results
customer.sort_values(
    "total_amount", ascending=False
).to_csv(OUT / "customer_behaviour_analysis.csv", index=False)

print("\nCUSTOMER ANALYTICS COMPLETED")
print("Customers analysed:", len(customer))
print("\nRisk categories:")
print(customer["customer_risk_category"].value_counts())
print("\nSaved: data/processed/customer_behaviour_analysis.csv")
