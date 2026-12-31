
import pandas as pd
from pathlib import Path

FILE = Path("data/processed/fraud_detection_results.csv")

df = pd.read_csv(FILE)

print("\n========== FRAUDLENS REPORT ==========")

total = len(df)
actual_fraud = df["isFraud"].sum()
predicted_fraud = df["predicted_fraud"].sum()

print("Transactions tested:", total)
print("Actual fraud cases:", actual_fraud)
print("Predicted fraud cases:", predicted_fraud)

print("\n===== DETECTION PERFORMANCE =====")

true_positive = (
    (df["isFraud"] == 1) &
    (df["predicted_fraud"] == 1)
).sum()

false_positive = (
    (df["isFraud"] == 0) &
    (df["predicted_fraud"] == 1)
).sum()

false_negative = (
    (df["isFraud"] == 1) &
    (df["predicted_fraud"] == 0)
).sum()

print("Correct fraud alerts:", true_positive)
print("False alerts:", false_positive)
print("Missed fraud:", false_negative)

print("\n===== HIGH RISK TRANSACTIONS =====")

high_risk = df[df["fraud_risk_score"] >= 70]

print("High-risk transactions:", len(high_risk))
print(high_risk.head(10).to_string(index=False))

high_risk.to_csv(
    "data/processed/high_risk_transactions.csv",
    index=False
)

print("\nReport generated successfully!")
