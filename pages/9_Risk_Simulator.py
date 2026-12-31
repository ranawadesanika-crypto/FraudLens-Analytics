from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Risk Simulator | FraudLens",
    layout="wide"
)

from assets.theme import apply_theme
apply_theme('screening')

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "models" / "fraud_model.joblib"


@st.cache_resource
def load_model(modified):

    artifact = joblib.load(MODEL_PATH)

    if isinstance(artifact, dict):

        model = artifact["model"]
        features = artifact.get("features")

    else:

        model = artifact
        features = None

    if features is None and hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)

    if features is None:
        raise ValueError(
            "Trained model feature names are unavailable."
        )

    return model, list(features)


def prepare_features(row, features):

    df = pd.DataFrame([row])

    df["balance_change_orig"] = (
        df["oldbalanceOrg"]
        - df["newbalanceOrig"]
    )

    df["balance_change_dest"] = (
        df["newbalanceDest"]
        - df["oldbalanceDest"]
    )

    df["hour"] = df["step"] % 24

    missing = [
        col for col in features
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Unsupported model features: {missing}"
        )

    df = df.loc[:, features]

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    return df


def score_transaction(row, model, features):

    x = prepare_features(row, features)

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Model does not support probability predictions."
        )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Fraud class 1 not found: {classes}"
        )

    fraud_index = classes.index(1)

    probability = float(
        model.predict_proba(x)[0, fraud_index]
    )

    prediction = int(model.predict(x)[0])

    if not 0 <= probability <= 1:
        raise ValueError(
            "Invalid model probability."
        )

    return probability, prediction


def get_risk_level(probability):

    if probability >= 0.80:
        return "HIGH"

    if probability >= 0.40:
        return "MEDIUM"

    return "LOW"


st.title("Fraud Risk Simulator")

st.caption(
    "Simulate transactions using the trained "
    "FraudLens detection model."
)

if not MODEL_PATH.exists():

    st.error(
        f"Trained model not found: {MODEL_PATH}"
    )

    st.stop()

try:

    model, features = load_model(
        MODEL_PATH.stat().st_mtime
    )

except Exception as error:

    st.error(f"Model loading failed: {error}")

    st.stop()


# ==================================================
# TRANSACTION INPUT
# ==================================================

with st.form("simulation"):

    a, b = st.columns(2)

    with a:

        transaction_type = st.selectbox(
            "Transaction Type",
            [
                "TRANSFER",
                "CASH_OUT",
                "PAYMENT",
                "CASH_IN",
                "DEBIT"
            ]
        )

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=10000.0,
            step=1000.0
        )

        old_org = st.number_input(
            "Sender Previous Balance",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

        new_org = st.number_input(
            "Sender Updated Balance",
            min_value=0.0,
            value=40000.0,
            step=1000.0
        )

    with b:

        step = st.number_input(
            "Transaction Step",
            min_value=0,
            value=1
        )

        old_dest = st.number_input(
            "Receiver Previous Balance",
            min_value=0.0,
            value=1000.0,
            step=1000.0
        )

        new_dest = st.number_input(
            "Receiver Updated Balance",
            min_value=0.0,
            value=11000.0,
            step=1000.0
        )

    submitted = st.form_submit_button(
        "Simulate Risk",
        use_container_width=True
    )


# ==================================================
# SIMULATION RESULTS
# ==================================================

if submitted:

    row = {
        "step": step,
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest
    }

    try:

        probability, prediction = score_transaction(
            row,
            model,
            features
        )

        risk = get_risk_level(probability)

        st.divider()
        st.subheader("Simulation Result")

        a, b, c = st.columns(3)

        a.metric(
            "Fraud Probability",
            f"{probability:.2%}"
        )

        b.metric(
            "Model Prediction",
            "Fraud" if prediction == 1 else "Legitimate"
        )

        c.metric(
            "Risk Level",
            risk
        )

        st.progress(probability)

        st.caption(
            "Low: below 40% | "
            "Medium: 40% to below 80% | "
            "High: 80% and above"
        )

        st.info(
            "The current trained model does not use "
            "transaction type as an input feature. "
            "Changing only the transaction type will "
            "not change the prediction."
        )

        # ==========================================
        # AMOUNT SENSITIVITY ANALYSIS
        # ==========================================

        st.divider()
        st.subheader("Amount Sensitivity Analysis")

        scenarios = []

        for multiplier in [0.5, 1.0, 1.5, 2.0, 3.0]:

            scenario = row.copy()

            scenario["amount"] = amount * multiplier

            scenario_probability, scenario_prediction = (
                score_transaction(
                    scenario,
                    model,
                    features
                )
            )

            scenarios.append({
                "Multiplier": multiplier,
                "Amount": amount * multiplier,
                "Fraud Probability": scenario_probability,
                "Risk Level": get_risk_level(
                    scenario_probability
                ),
                "Prediction": (
                    "Fraud"
                    if scenario_prediction == 1
                    else "Legitimate"
                )
            })

        results = pd.DataFrame(scenarios)

        st.line_chart(
            results.set_index("Amount")[
                "Fraud Probability"
            ]
        , color='#B91C3B')

        display = results.copy()

        display["Amount"] = display["Amount"].map(
            lambda value: f"{value:,.2f}"
        )

        display["Fraud Probability"] = (
            display["Fraud Probability"].map(
                lambda value: f"{value:.2%}"
            )
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Only the transaction amount changes "
            "during sensitivity analysis. Balances "
            "remain constant, so these are hypothetical "
            "diagnostic scenarios."
        )

        st.download_button(
            "Download Simulation Results",
            results.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "fraud_risk_simulation.csv",
            "text/csv",
            use_container_width=True
        )

    except Exception as error:

        st.error(f"Simulation failed: {error}")

        st.info(
            "Check the saved model artifact and "
            "trained feature compatibility."
        )
