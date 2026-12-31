from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Data Quality | FraudLens",
    layout="wide"
)

from assets.theme import apply_theme
apply_theme('quality')

BASE = Path(__file__).resolve().parent.parent

RESULT_PATH = BASE / "data" / "processed" / "fraud_detection_results.csv"
RAW_PATH = BASE / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"

BALANCE_COLUMNS = [
    "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest"
]

RAW_REQUIRED_COLUMNS = ["step", "type", *BALANCE_COLUMNS]
PROCESSED_REQUIRED_COLUMNS = [
    "type", "amount", "isFraud", "fraud_risk_score", "predicted_fraud"
]


@st.cache_data(show_spinner="Loading dataset...")
def load_data(path, limit, modified):
    return pd.read_csv(path, nrows=limit)


@st.cache_data
def convert_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


st.title("Data Quality & Monitoring")
st.caption(
    "Monitor transaction integrity, missing values, "
    "duplicate records and balance consistency."
)

source = st.radio(
    "Select Dataset",
    ["Processed Results", "Raw Transactions"],
    horizontal=True
)

limit = st.selectbox(
    "Maximum Records",
    [10000, 50000, 100000, 250000],
    index=2
)

path = RESULT_PATH if source == "Processed Results" else RAW_PATH

REQUIRED_COLUMNS = (
    PROCESSED_REQUIRED_COLUMNS
    if source == "Processed Results"
    else RAW_REQUIRED_COLUMNS
)


if not path.exists():
    st.error(f"Dataset not found: {path}")
    st.stop()

try:
    df = load_data(str(path), limit, path.stat().st_mtime)
except Exception as error:
    st.error(f"Dataset loading failed: {error}")
    st.stop()

if df.empty:
    st.warning("Dataset contains no records.")
    st.stop()


# ==================================================
# DATA QUALITY CALCULATIONS
# ==================================================

total = len(df)
missing_cells = int(df.isna().sum().sum())
duplicate_rows = int(df.duplicated().sum())

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

invalid_mask = pd.Series(False, index=df.index)
negative_mask = pd.Series(False, index=df.index)

numeric_columns = [
    col for col in REQUIRED_COLUMNS
    if col != "type" and col in df.columns
]

for col in numeric_columns:
    values = pd.to_numeric(df[col], errors="coerce")

    invalid_mask |= (
        df[col].notna()
        & (values.isna() | ~np.isfinite(values))
    )

    negative_mask |= values.lt(0).fillna(False)

invalid_records = int(invalid_mask.sum())
negative_records = int(negative_mask.sum())

# Sample-based diagnostic score
completeness = 1 - missing_cells / max(df.size, 1)
uniqueness = 1 - duplicate_rows / total
validity = 1 - invalid_records / total
numeric_validity = 1 - negative_records / total

quality_score = (
    completeness * 0.35
    + uniqueness * 0.25
    + validity * 0.20
    + numeric_validity * 0.20
) * 100

if missing_columns:
    quality_score *= (
        (len(REQUIRED_COLUMNS) - len(missing_columns))
        / len(REQUIRED_COLUMNS)
    )

quality_score = max(0, min(100, quality_score))


# ==================================================
# EXECUTIVE QUALITY METRICS
# ==================================================

a, b, c, d = st.columns(4)

a.metric("Records Scanned", f"{total:,}")
b.metric("Missing Cells", f"{missing_cells:,}")
c.metric("Duplicate Rows", f"{duplicate_rows:,}")
d.metric("Quality Score", f"{quality_score:.2f}%")

st.progress(quality_score / 100)

st.caption(
    "Sample-based diagnostic score using completeness, "
    "uniqueness and numeric validity. "
    "Not a regulatory compliance measure."
)

st.divider()


# ==================================================
# DATA INTEGRITY CHECKS
# ==================================================

st.subheader("Data Integrity Checks")

checks = pd.DataFrame([
    {
        "Check": "Required columns",
        "Status": "PASS" if not missing_columns else "FAIL",
        "Issues": len(missing_columns)
    },
    {
        "Check": "Missing values",
        "Status": "PASS" if missing_cells == 0 else "WARNING",
        "Issues": missing_cells
    },
    {
        "Check": "Duplicate rows",
        "Status": "PASS" if duplicate_rows == 0 else "WARNING",
        "Issues": duplicate_rows
    },
    {
        "Check": "Invalid numeric values",
        "Status": "PASS" if invalid_records == 0 else "WARNING",
        "Issues": invalid_records
    },
    {
        "Check": "Negative numeric values",
        "Status": "PASS" if negative_records == 0 else "WARNING",
        "Issues": negative_records
    }
])

st.dataframe(
    checks,
    use_container_width=True,
    hide_index=True
)

if missing_columns:
    st.error(
        "Missing required columns for the selected dataset: "
        + ", ".join(missing_columns)
    )


# ==================================================
# COLUMN LEVEL QUALITY
# ==================================================

st.divider()
st.subheader("Column-Level Quality")

column_quality = pd.DataFrame({
    "Column": df.columns,
    "Data Type": [str(df[col].dtype) for col in df.columns],
    "Missing": df.isna().sum().values,
    "Missing %": df.isna().mean().values * 100,
    "Unique Values": df.nunique().values
})

st.dataframe(
    column_quality,
    use_container_width=True,
    hide_index=True
)

st.subheader("Missing Values by Column")

missing = df.isna().sum()
missing = missing[missing > 0]

if missing.empty:
    st.success("No missing values detected in the selected sample.")
else:
    st.bar_chart(missing, color='#16805B')


# ==================================================
# TRANSACTION BALANCE CONSISTENCY
# ==================================================

st.divider()
st.subheader("Transaction Balance Consistency")

if all(col in df.columns for col in BALANCE_COLUMNS + ["type"]):

    balance = df[BALANCE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    transaction_type = df["type"].astype(str).str.upper()

    eligible = (
        transaction_type.isin(["TRANSFER", "CASH_OUT"])
        & balance.notna().all(axis=1)
        & (balance["oldbalanceOrg"] >= balance["amount"])
    )

    expected_sender = (
        balance["oldbalanceOrg"] - balance["amount"]
    )

    expected_receiver = (
        balance["oldbalanceDest"] + balance["amount"]
    )

    sender_mismatch = eligible & ~np.isclose(
        balance["newbalanceOrig"],
        expected_sender,
        rtol=0,
        atol=0.02
    )

    receiver_mismatch = eligible & ~np.isclose(
        balance["newbalanceDest"],
        expected_receiver,
        rtol=0,
        atol=0.02
    )

    combined_mismatch = sender_mismatch | receiver_mismatch

    a, b, c = st.columns(3)

    a.metric("Eligible Transactions", f"{eligible.sum():,}")
    b.metric("Sender Balance Mismatches", f"{sender_mismatch.sum():,}")
    c.metric("Receiver Balance Mismatches", f"{receiver_mismatch.sum():,}")

    st.caption(
        "Diagnostic checks are limited to TRANSFER and CASH_OUT "
        "transactions with sufficient sender balance. "
        "A mismatch is a review signal, not proof of fraud."
    )

    if combined_mismatch.any():
        st.dataframe(
            df.loc[combined_mismatch].head(100),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.success("No balance mismatches found among eligible records.")

else:
    if source == "Processed Results":
        st.info("Balance checks are available only for Raw Transactions because processed results do not retain the original balance columns.")
    else:
        st.warning("Balance checks require all transaction balance columns.")


# ==================================================
# TRANSACTION AMOUNT OUTLIERS
# ==================================================

st.divider()
st.subheader("Transaction Amount Monitoring")

if "amount" in df.columns:

    amount = pd.to_numeric(df["amount"], errors="coerce")
    valid_amount = amount[np.isfinite(amount)]

    if not valid_amount.empty:

        q1 = valid_amount.quantile(0.25)
        q3 = valid_amount.quantile(0.75)
        iqr = q3 - q1

        upper_threshold = q3 + 1.5 * iqr

        outlier_mask = amount > upper_threshold
        outliers = df.loc[outlier_mask]

        a, b, c = st.columns(3)

        a.metric("Average Amount", f"{valid_amount.mean():,.2f}")
        b.metric("Median Amount", f"{valid_amount.median():,.2f}")
        c.metric("Statistical Outliers", f"{len(outliers):,}")

        st.caption(
            f"IQR upper threshold: {upper_threshold:,.2f}. "
            "Statistical outliers are not automatically fraudulent."
        )

        if not outliers.empty:
            st.dataframe(
                outliers.head(100),
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("No valid transaction amounts available.")

else:
    st.info("Amount column is unavailable.")


# ==================================================
# DATA PREVIEW AND EXPORT
# ==================================================

st.divider()
st.subheader("Data Preview")

st.dataframe(
    df.head(100),
    use_container_width=True,
    hide_index=True
)

summary = pd.DataFrame([
    {
        "Dataset": source,
        "Records Scanned": total,
        "Missing Cells": missing_cells,
        "Duplicate Rows": duplicate_rows,
        "Invalid Numeric Records": invalid_records,
        "Negative Numeric Records": negative_records,
        "Missing Required Columns": len(missing_columns),
        "Quality Score": round(quality_score, 2)
    }
])

a, b = st.columns(2)

with a:
    st.download_button(
        "Download Quality Summary",
        convert_csv(summary),
        "fraudlens_quality_summary.csv",
        "text/csv",
        use_container_width=True
    )

with b:
    st.download_button(
        "Download Column Quality Report",
        convert_csv(column_quality),
        "fraudlens_column_quality.csv",
        "text/csv",
        use_container_width=True
    )

st.info(
    f"Monitoring completed on {total:,} selected records. "
    "The entire dataset has not necessarily been scanned."
)
