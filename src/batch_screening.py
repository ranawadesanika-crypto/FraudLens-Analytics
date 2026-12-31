import numpy as np
import pandas as pd


def screen_transactions(df, bundle):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if not isinstance(bundle, dict):
        raise TypeError("Model bundle must be a dictionary.")

    model = bundle["model"]
    features = list(bundle["features"])

    required = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    result = df.copy()

    if result.empty:
        result["risk_score"] = pd.Series(dtype=float)
        result["fraud_probability"] = pd.Series(dtype=float)
        result["fraud_risk_score"] = pd.Series(dtype=float)
        result["predicted_fraud"] = pd.Series(dtype=int)
        result["risk_level"] = pd.Series(dtype=str)
        return result

    numeric = result[required].apply(
        pd.to_numeric,
        errors="coerce"
    )

    result["balance_change_orig"] = (
        numeric["oldbalanceOrg"]
        - numeric["newbalanceOrig"]
    )

    result["balance_change_dest"] = (
        numeric["newbalanceDest"]
        - numeric["oldbalanceDest"]
    )

    result["hour"] = numeric["step"] % 24

    model_input = numeric.copy()

    model_input["balance_change_orig"] = (
        result["balance_change_orig"]
    )

    model_input["balance_change_dest"] = (
        result["balance_change_dest"]
    )

    model_input["hour"] = result["hour"]

    missing_features = [
        col for col in features
        if col not in model_input.columns
    ]

    if missing_features:
        raise ValueError(
            f"Unsupported trained features: {missing_features}"
        )

    model_input = (
        model_input[features]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Fraud class 1 not found: {classes}"
        )

    fraud_index = classes.index(1)

    scores = model.predict_proba(
        model_input
    )[:, fraud_index]

    predictions = model.predict(model_input)

    # Standard probability scale: 0–1

    result["risk_score"] = scores
    result["fraud_probability"] = scores

    # Legacy compatibility: percentage scale 0–100

    result["fraud_risk_score"] = (
        scores * 100
    ).round(2)

    result["predicted_fraud"] = predictions.astype(int)

    # Standard FraudLens thresholds

    result["risk_level"] = np.select(
        [
            scores >= 0.80,
            scores >= 0.40
        ],
        [
            "HIGH",
            "MEDIUM"
        ],
        default="LOW"
    )

    return result