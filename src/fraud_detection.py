from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split


BASE = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE / "data" / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

OUTPUT_DIR = BASE / "data" / "processed"

RESULT_PATH = OUTPUT_DIR / "fraud_detection_results.csv"
REPORT_PATH = OUTPUT_DIR / "model_performance_report.txt"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# LOAD DATASET
# ==================================================

print("Loading transaction dataset...", flush=True)

df = pd.read_csv(DATA_PATH)

required_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ==================================================
# STRATIFIED SAMPLING
# ==================================================

print("Preparing balanced training sample...", flush=True)

sample = (
    df.groupby(
        "isFraud",
        group_keys=False
    )
    .sample(
        n=min(
            50000,
            df["isFraud"].value_counts().min()
        ),
        random_state=42
    )
)

base_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

X = sample[base_features].copy()

X["balance_change_orig"] = (
    X["oldbalanceOrg"]
    - X["newbalanceOrig"]
)

X["balance_change_dest"] = (
    X["newbalanceDest"]
    - X["oldbalanceDest"]
)

X["hour"] = X["step"] % 24

X = X.replace(
    [np.inf, -np.inf],
    np.nan
).fillna(0)

y = sample["isFraud"]


# ==================================================
# TRAIN AND TEST SPLIT
# ==================================================

print("Preparing training and testing data...", flush=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==================================================
# MODEL TRAINING
# ==================================================

model = HistGradientBoostingClassifier(
    max_iter=100,
    max_leaf_nodes=15,
    learning_rate=0.1,
    random_state=42
)

print("Training fraud detection model...", flush=True)

model.fit(X_train, y_train)


# ==================================================
# MODEL EVALUATION
# ==================================================

print("Evaluating model...", flush=True)

fraud_index = list(model.classes_).index(1)

probabilities = model.predict_proba(
    X_test
)[:, fraud_index]

predictions = model.predict(X_test)

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

pr_auc = average_precision_score(
    y_test,
    probabilities
)

matrix = confusion_matrix(
    y_test,
    predictions
)

print("\nMODEL PERFORMANCE")
print(report)
print(f"PR-AUC: {pr_auc:.6f}")
print("Confusion Matrix:")
print(matrix)


# ==================================================
# GENERATE ANALYTICS RESULTS
# ==================================================

results = df.loc[X_test.index].copy()

results["balance_change_orig"] = (
    results["oldbalanceOrg"]
    - results["newbalanceOrig"]
)

results["balance_change_dest"] = (
    results["newbalanceDest"]
    - results["oldbalanceDest"]
)

results["hour"] = results["step"] % 24

# Standard probability scale: 0 to 1

results["risk_score"] = probabilities

results["fraud_probability"] = probabilities

results["predicted_fraud"] = predictions

# Standard FraudLens risk thresholds

results["risk_level"] = np.select(
    [
        probabilities >= 0.80,
        probabilities >= 0.40
    ],
    [
        "HIGH",
        "MEDIUM"
    ],
    default="LOW"
)


# ==================================================
# SAVE RESULTS
# ==================================================

results.to_csv(
    RESULT_PATH,
    index=False
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write("FRAUDLENS MODEL PERFORMANCE\n")
    file.write("=" * 50 + "\n\n")

    file.write(
        f"Training records: {len(X_train):,}\n"
    )

    file.write(
        f"Testing records: {len(X_test):,}\n"
    )

    file.write(
        f"PR-AUC: {pr_auc:.6f}\n\n"
    )

    file.write("Classification Report\n")
    file.write(report)

    file.write("\nConfusion Matrix\n")
    file.write(str(matrix))


print("\nBatch fraud detection completed!")
print(f"Results saved: {RESULT_PATH}")
print(f"Performance report: {REPORT_PATH}")
print(f"Transactions exported: {len(results):,}")