import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Transaction Forensics | FraudLens",
    layout="wide"
)

from assets.theme import apply_theme
apply_theme('investigation')

st.title("Transaction Forensics")
st.caption("Investigate suspicious transactions and connected accounts.")

DATA_PATH = Path("data/processed/fraud_detection_results.csv")


@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


uploaded_file = st.file_uploader(
    "Upload investigation records (optional)",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = load_data()

if df.empty:
    st.warning("No transaction records available.")
    st.stop()

# Standardize column names
df.columns = df.columns.str.strip()

# Risk score detection
score_columns = [
    "risk_score",
    "fraud_probability",
    "fraud_score",
    "probability"
]

score_col = next(
    (col for col in score_columns if col in df.columns),
    None
)

if score_col:
    df[score_col] = pd.to_numeric(
        df[score_col],
        errors="coerce"
    )

# Transaction identifier
id_columns = [
    "transaction_id",
    "transaction_index",
    "id"
]

id_col = next(
    (col for col in id_columns if col in df.columns),
    None
)

# Account columns
account_columns = [
    col for col in ["nameOrig", "nameDest"]
    if col in df.columns
]

st.subheader("Search Investigation")

search_mode = st.radio(
    "Search by",
    ["Transaction ID", "Account", "Amount"],
    horizontal=True
)

result = pd.DataFrame()

if search_mode == "Transaction ID":
    if id_col:
        transaction_id = st.text_input("Enter transaction ID")

        if transaction_id:
            result = df[
                df[id_col].astype(str).str.lower()
                == transaction_id.strip().lower()
            ]
    else:
        st.info("Transaction ID column is unavailable.")

elif search_mode == "Account":
    if account_columns:
        account_id = st.text_input("Enter account ID")

        if account_id:
            mask = pd.Series(False, index=df.index)

            for col in account_columns:
                mask |= (
                    df[col].astype(str).str.lower()
                    == account_id.strip().lower()
                )

            result = df[mask]
    else:
        st.info("Account identifiers are unavailable.")

else:
    if "amount" in df.columns:
        min_amount = st.number_input(
            "Minimum amount",
            min_value=0.0,
            value=0.0
        )

        max_amount = st.number_input(
            "Maximum amount",
            min_value=min_amount,
            value=max(min_amount, 1000000.0)
        )

        amount = pd.to_numeric(
            df["amount"],
            errors="coerce"
        )

        result = df[
            amount.between(min_amount, max_amount)
        ]
    else:
        st.info("Amount column is unavailable.")

if result.empty:
    st.info("Enter search criteria to investigate transactions.")
    st.stop()

st.divider()
st.subheader("Investigation Overview")

total_amount = (
    pd.to_numeric(result["amount"], errors="coerce").sum()
    if "amount" in result.columns
    else 0
)

high_risk = (
    result[score_col].ge(0.8).sum()
    if score_col
    else 0
)

c1, c2, c3 = st.columns(3)

c1.metric("Matching Transactions", f"{len(result):,}")
c2.metric("Total Transaction Value", f"{total_amount:,.2f}")
c3.metric("High-Risk Transactions", f"{high_risk:,}")

if "type" in result.columns:
    st.subheader("Transaction Types")

    st.bar_chart(
        result["type"].value_counts()
    , color='#A65312')

if "step" in result.columns and "amount" in result.columns:
    st.subheader("Transaction Timeline")

    timeline = (
        result.assign(
            amount=pd.to_numeric(
                result["amount"],
                errors="coerce"
            )
        )
        .groupby("step")["amount"]
        .sum()
        .sort_index()
    )

    st.line_chart(timeline, color='#A65312')

if score_col:
    st.subheader("Risk Distribution")

    risk_data = result.copy()

    risk_data["risk_category"] = pd.cut(
        risk_data[score_col],
        bins=[-0.001, 0.4, 0.8, 1.0],
        labels=["Low", "Medium", "High"]
    )

    st.bar_chart(
        risk_data["risk_category"]
        .value_counts()
        .reindex(["Low", "Medium", "High"])
        .fillna(0)
    , color='#A65312')

if account_columns:
    st.subheader("Connected Accounts")

    accounts = pd.concat(
        [result[col] for col in account_columns],
        ignore_index=True
    )

    accounts = accounts.dropna()

    st.dataframe(
        accounts.value_counts()
        .head(20)
        .rename("Transaction Count")
        .reset_index(),
        use_container_width=True,
        hide_index=True
    )

st.subheader("Matching Transaction Records")

st.dataframe(
    result.head(500),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Export Investigation Evidence",
    result.to_csv(index=False).encode("utf-8"),
    file_name="forensic_investigation.csv",
    mime="text/csv"
)
