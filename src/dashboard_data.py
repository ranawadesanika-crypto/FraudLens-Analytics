
import pandas as pd
from pathlib import Path

DATA = Path("data/processed/fraud_detection_results.csv")
OUT = Path("data/exports")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

# KPI summary
summary = pd.DataFrame({
    "Metric": [
        "Transactions Analysed",
        "Actual Fraud Cases",
        "Predicted Fraud Cases",
        "High Risk Transactions",
        "Average Risk Score"
    ],
    "Value": [
        len(df),
        int(df["isFraud"].sum()),
        int(df["predicted_fraud"].sum()),
        int((df["fraud_risk_score"] >= 70).sum()),
        round(df["fraud_risk_score"].mean(), 2)
    ]
})

summary.to_csv(OUT / "fraud_kpi_summary.csv", index=False)

# Fraud by transaction type
type_report = df.groupby("type").agg(
    transactions=("type", "count"),
    actual_fraud=("isFraud", "sum"),
    predicted_fraud=("predicted_fraud", "sum"),
    average_risk=("fraud_risk_score", "mean")
).reset_index()

type_report.to_csv(OUT / "fraud_type_dashboard.csv", index=False)

# Risk categories
df["risk_category"] = pd.cut(
    df["fraud_risk_score"],
    bins=[-1, 30, 70, 100],
    labels=["Low", "Medium", "High"]
)

risk_report = df["risk_category"].value_counts().reset_index()
risk_report.columns = ["Risk Category", "Transactions"]
risk_report.to_csv(OUT / "risk_distribution.csv", index=False)

print("Dashboard data generated successfully!")
print(summary)
