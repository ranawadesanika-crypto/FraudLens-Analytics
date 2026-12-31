import pandas as pd
import streamlit as st

from assets.theme import apply_theme

from src.prediction_history import (
    initialize_database,
    search_prediction_history,
    get_history_filter_options,
    get_prediction_statistics,
)


st.set_page_config(
    page_title="Prediction Explorer",
    layout="wide"
)

apply_theme('model')

st.title("Prediction Explorer")

st.caption(
    "Search, filter and investigate saved fraud predictions."
)

initialize_database()


# =========================================================
# OVERVIEW
# =========================================================

statistics = get_prediction_statistics()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Screenings",
    f"{statistics['total_screenings']:,}"
)

col2.metric(
    "Transactions Screened",
    f"{statistics['total_transactions']:,}"
)

col3.metric(
    "Fraud Predictions",
    f"{statistics['fraud_detected']:,}"
)

col4.metric(
    "High Risk Transactions",
    f"{statistics['high_risk_transactions']:,}"
)


# =========================================================
# FILTERS
# =========================================================

st.divider()

st.subheader("Investigation Filters")

options = get_history_filter_options()

col1, col2, col3 = st.columns(3)

with col1:

    transaction_id = st.text_input(
        "History Record ID",
        placeholder="Example: 125"
    )

with col2:

    risk_level = st.selectbox(
        "Risk Level",
        ["All"] + options["risk_levels"]
    )

with col3:

    screening_type = st.selectbox(
        "Screening Type",
        ["All"] + options["screening_types"]
    )


col1, col2, col3 = st.columns(3)

with col1:

    minimum_amount = st.number_input(
        "Minimum Amount",
        min_value=0.0,
        value=0.0
    )

with col2:

    maximum_amount = st.number_input(
        "Maximum Amount (0 = No Limit)",
        min_value=0.0,
        value=0.0
    )

with col3:

    record_limit = st.selectbox(
        "Maximum Records",
        [100, 500, 1000, 5000],
        index=2
    )


if transaction_id.strip() and not transaction_id.strip().isdigit():

    st.error("Enter a valid numeric history record ID.")

    st.stop()


if maximum_amount > 0 and maximum_amount < minimum_amount:

    st.error(
        "Maximum amount must be greater than minimum amount."
    )

    st.stop()


# =========================================================
# SEARCH RESULTS
# =========================================================

results = search_prediction_history(
    transaction_id=(
        int(transaction_id)
        if transaction_id.strip()
        else None
    ),
    risk_level=risk_level,
    minimum_amount=minimum_amount,
    maximum_amount=(
        maximum_amount
        if maximum_amount > 0
        else None
    ),
    screening_type=screening_type,
    limit=record_limit
)

st.divider()

st.subheader("Matching Predictions")

st.caption(
    f"Showing {len(results):,} records, up to the selected limit."
)


if results.empty:

    st.info("No predictions match the selected filters.")

    st.stop()


sort_column = st.selectbox(
    "Sort Results By",
    [
        "id",
        "fraud_risk_score",
        "amount",
        "screening_time"
    ]
)

results = results.sort_values(
    sort_column,
    ascending=False
)

st.dataframe(
    results,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# RECORD INSPECTOR
# =========================================================

st.divider()

st.subheader("Individual Prediction Inspector")

selected_id = st.selectbox(
    "Select History Record",
    results["id"].tolist()
)

record = results[
    results["id"] == selected_id
].iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Transaction Amount",
    f"{record['amount']:,.2f}"
)

col2.metric(
    "Fraud Risk Score",
    f"{record['fraud_risk_score']:.4f}"
)

col3.metric(
    "Risk Level",
    str(record["risk_level"])
)

details = pd.DataFrame({
    "Field": [
        "History Record ID",
        "Screening ID",
        "Screening Time",
        "Screening Type",
        "Transaction Step",
        "Sender Previous Balance",
        "Sender Updated Balance",
        "Recipient Previous Balance",
        "Recipient Updated Balance",
        "Predicted Fraud"
    ],
    "Value": [
        record["id"],
        record["screening_id"],
        record["screening_time"],
        record["screening_type"],
        record["transaction_step"],
        record["sender_previous_balance"],
        record["sender_updated_balance"],
        record["recipient_previous_balance"],
        record["recipient_updated_balance"],
        record["predicted_fraud"]
    ]
})

st.dataframe(
    details,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# EXPORT
# =========================================================

st.divider()

st.download_button(
    "Download Filtered Predictions",
    data=results.to_csv(index=False).encode("utf-8-sig"),
    file_name="FraudLens_Prediction_History.csv",
    mime="text/csv",
    use_container_width=True
)
