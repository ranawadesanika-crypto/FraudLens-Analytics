
import pandas as pd
from pathlib import Path

FILE = Path("data/processed/fraud_detection_results.csv")
OUTPUT = Path("data/processed/fraud_alerts.csv")

df = pd.read_csv(FILE)

# Generate investigation priority
df["alert_priority"] = "Low"

df.loc[
    df["fraud_risk_score"] >= 70,
    "alert_priority"
] = "High"

df.loc[
    (df["fraud_risk_score"] >= 30) &
    (df["fraud_risk_score"] < 70),
    "alert_priority"
] = "Medium"

# Explain alert status
df["alert_reason"] = "Routine monitoring"

df.loc[
    df["fraud_risk_score"] >= 70,
    "alert_reason"
] = "High model-predicted fraud risk"

df.loc[
    (df["fraud_risk_score"] >= 30) &
    (df["fraud_risk_score"] < 70),
    "alert_reason"
] = "Elevated model-predicted fraud risk"

alerts = df[df["alert_priority"] != "Low"].copy()

alerts.to_csv(OUTPUT, index=False)

print("FRAUD ALERTS GENERATED")
print("Total alerts:", len(alerts))
print("\nPriority breakdown:")
print(alerts["alert_priority"].value_counts())
print("\nSaved:", OUTPUT)
