
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score
)

FILE = Path("data/processed/fraud_detection_results.csv")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

df = pd.read_csv(FILE)

actual = df["isFraud"]
predicted = df["predicted_fraud"]
scores = df["fraud_risk_score"] / 100

tn, fp, fn, tp = confusion_matrix(
    actual, predicted, labels=[0, 1]
).ravel()

metrics = {
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "PR-AUC",
        "True Positives",
        "False Positives",
        "False Negatives",
        "True Negatives"
    ],
    "Value": [
        accuracy_score(actual, predicted),
        precision_score(actual, predicted, zero_division=0),
        recall_score(actual, predicted, zero_division=0),
        f1_score(actual, predicted, zero_division=0),
        average_precision_score(actual, scores),
        tp, fp, fn, tn
    ]
}

report = pd.DataFrame(metrics)
report.to_csv(OUT / "model_performance.csv", index=False)

print("\n===== FRAUDLENS MODEL EVALUATION =====")
print(report.to_string(index=False))
print("\nReport saved: reports/model_performance.csv")
