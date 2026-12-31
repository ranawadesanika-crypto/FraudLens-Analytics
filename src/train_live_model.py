import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier

DATA = Path("data/raw/PS_20174392719_1491204439457_log.csv")
MODEL_PATH = Path("models/fraud_model.joblib")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

base_features = [
    "step", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest"
]

rng = np.random.default_rng(42)
samples = {0: pd.DataFrame(), 1: pd.DataFrame()}

print("Loading training samples...", flush=True)

for chunk in pd.read_csv(
    DATA,
    usecols=base_features + ["isFraud"],
    chunksize=200000
):
    chunk["random_key"] = rng.random(len(chunk))

    for label in [0, 1]:
        group = chunk[chunk["isFraud"] == label]

        samples[label] = (
            pd.concat([samples[label], group])
            .nlargest(50000, "random_key")
        )

sample = pd.concat(samples.values())

X = sample[base_features].copy()

X["balance_change_orig"] = (
    X["oldbalanceOrg"] - X["newbalanceOrig"]
)

X["balance_change_dest"] = (
    X["newbalanceDest"] - X["oldbalanceDest"]
)

X["hour"] = X["step"] % 24

X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
y = sample["isFraud"]

print("Training model...", flush=True)

model = HistGradientBoostingClassifier(
    max_iter=100,
    max_leaf_nodes=15,
    learning_rate=0.1,
    random_state=42
)

model.fit(X, y)

joblib.dump(
    {"model": model, "features": list(X.columns)},
    MODEL_PATH
)

print("Live prediction model saved successfully!")