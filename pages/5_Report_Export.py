from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Report Export Center | FraudLens",
    layout="wide"
)

from assets.theme import apply_theme
apply_theme('operations')

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "fraud_detection_results.csv"

st.title("Report Export Center")
st.caption(
    "Generate executive, transaction and fraud investigation reports."
)


@st.cache_data(show_spinner="Loading transaction results...")
def load_data(path, modified):
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner="Preparing CSV report...")
def convert_csv(dataframe):
    return dataframe.to_csv(
        index=False
    ).encode("utf-8-sig")


def download_report(label, dataframe, filename, key):
    st.download_button(
        label,
        data=convert_csv(dataframe),
        file_name=filename,
        mime="text/csv",
        key=key,
        use_container_width=True
    )


def preview(dataframe):
    st.dataframe(
        dataframe.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Preview shows the first 100 records. "
        "The export contains all matching records."
    )


uploaded = st.file_uploader(
    "Upload transaction results (optional)",
    type=["csv"]
)

try:
    if uploaded is not None:
        df = pd.read_csv(uploaded, low_memory=False)

    elif DATA_PATH.exists():
        df = load_data(
            str(DATA_PATH),
            DATA_PATH.stat().st_mtime_ns
        ).copy()

    else:
        st.warning("Transaction results file not found.")
        st.stop()

except Exception as error:
    st.error(f"Unable to load transaction data: {error}")
    st.stop()


if df.empty:
    st.warning("No transaction records available.")
    st.stop()


# =========================================================
# DATA CONFIGURATION
# =========================================================

column_lookup = {
    str(column).strip().lower(): column
    for column in df.columns
}


def find_column(candidates):
    for candidate in candidates:
        if candidate.lower() in column_lookup:
            return column_lookup[candidate.lower()]

    return None


score_col = find_column([
    "fraud_probability",
    "risk_score",
    "fraud_score",
    "probability",
    "prediction_probability"
])

risk_col = find_column([
    "risk_level",
    "risk_category",
    "risk"
])

type_col = find_column([
    "type",
    "transaction_type"
])

amount_col = find_column([
    "amount",
    "transaction_amount"
])

step_col = find_column([
    "step",
    "time_step"
])


scores = None

if score_col is not None:
    scores = pd.to_numeric(
        df[score_col],
        errors="coerce"
    )

    scores = scores.where(scores.between(0, 1))

valid_scores = (
    scores is not None
    and scores.notna().any()
)

timestamp = datetime.now().strftime("%Y%m%d_%H%M")


# =========================================================
# EXPORT OVERVIEW
# =========================================================

st.subheader("Export Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Available Records", f"{len(df):,}")
c2.metric("Available Columns", f"{len(df.columns):,}")

c3.metric(
    "Valid Probability Records",
    f"{int(scores.notna().sum()):,}"
    if valid_scores else "Unavailable"
)


# =========================================================
# CUSTOM REPORT
# =========================================================

st.divider()
st.subheader("Custom Transaction Report")

filtered = df.copy()

left, right = st.columns(2)

with left:
    if risk_col is not None:
        risk_values = sorted(
            df[risk_col].dropna().astype(str).unique()
        )

        selected_risks = st.multiselect(
            "Risk Levels",
            risk_values,
            default=risk_values
        )

        filtered = filtered[
            filtered[risk_col]
            .astype(str)
            .isin(selected_risks)
        ]

with right:
    if type_col is not None:
        type_values = sorted(
            df[type_col].dropna().astype(str).unique()
        )

        selected_types = st.multiselect(
            "Transaction Types",
            type_values,
            default=type_values
        )

        filtered = filtered[
            filtered[type_col]
            .astype(str)
            .isin(selected_types)
        ]


selected_columns = st.multiselect(
    "Columns for Export",
    df.columns.tolist(),
    default=df.columns.tolist()
)

c1, c2 = st.columns(2)

c1.metric("Matching Records", f"{len(filtered):,}")
c2.metric("Selected Columns", len(selected_columns))

if selected_columns and not filtered.empty:
    custom_report = filtered[selected_columns]

    preview(custom_report)

    download_report(
        "Download Custom Report",
        custom_report,
        f"fraud_custom_report_{timestamp}.csv",
        "custom_report"
    )

elif not selected_columns:
    st.warning("Select at least one export column.")

else:
    st.info("No records match the selected filters.")


# =========================================================
# PROBABILITY-BASED REPORTS
# =========================================================

if valid_scores:

    st.divider()
    st.subheader("Fraud Analytics Reports")

    threshold = st.slider(
        "High-Risk Probability Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.80,
        step=0.01
    )

    valid_mask = scores.notna()
    risk_df = df.loc[valid_mask].copy()

    risk_df["fraud_probability_score"] = scores.loc[
        valid_mask
    ]

    risk_df["high_risk"] = (
        risk_df["fraud_probability_score"] >= threshold
    )

    total = len(risk_df)
    high_count = int(risk_df["high_risk"].sum())

    exposure = None

    if amount_col is not None:
        risk_df[amount_col] = pd.to_numeric(
            risk_df[amount_col],
            errors="coerce"
        )

        high_amounts = risk_df.loc[
            risk_df["high_risk"],
            amount_col
        ]

        if high_amounts.notna().any():
            exposure = high_amounts.sum()

    summary = pd.DataFrame({
        "Metric": [
            "Total Source Records",
            "Valid Probability Records",
            "Excluded Probability Records",
            "High-Risk Transactions",
            "High-Risk Rate",
            "Potential Risk Exposure",
            "Average Fraud Probability",
            "Risk Threshold"
        ],
        "Value": [
            len(df),
            total,
            len(df) - total,
            high_count,
            high_count / total,
            exposure if exposure is not None else "N/A",
            risk_df["fraud_probability_score"].mean(),
            threshold
        ]
    })

    tab1, tab2, tab3, tab4 = st.tabs([
        "Executive Summary",
        "High-Risk Transactions",
        "Transaction Type",
        "Risk Trend"
    ])

    with tab1:
        st.subheader("Executive Summary")

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        download_report(
            "Download Executive Summary",
            summary,
            f"executive_summary_{timestamp}.csv",
            "executive_summary"
        )

    with tab2:
        high_risk_df = risk_df[
            risk_df["high_risk"]
        ].sort_values(
            "fraud_probability_score",
            ascending=False
        )

        st.metric(
            "High-Risk Transactions",
            f"{len(high_risk_df):,}"
        )

        if not high_risk_df.empty:
            preview(high_risk_df)

            download_report(
                "Download High-Risk Transactions",
                high_risk_df,
                f"high_risk_transactions_{timestamp}.csv",
                "high_risk_report"
            )

        else:
            st.info("No transactions match this threshold.")

    with tab3:
        if type_col is not None:
            type_report = risk_df.groupby(
                type_col
            ).agg(
                transactions=("high_risk", "size"),
                high_risk_transactions=("high_risk", "sum"),
                average_probability=(
                    "fraud_probability_score",
                    "mean"
                )
            ).reset_index()

            type_report["high_risk_rate"] = (
                type_report["high_risk_transactions"]
                / type_report["transactions"]
            )

            st.dataframe(
                type_report,
                use_container_width=True,
                hide_index=True
            )

            download_report(
                "Download Transaction Type Report",
                type_report,
                f"transaction_types_{timestamp}.csv",
                "type_report"
            )

        else:
            st.info("Transaction-type column unavailable.")

    with tab4:
        if step_col is not None:
            risk_df[step_col] = pd.to_numeric(
                risk_df[step_col],
                errors="coerce"
            )

            trend_report = risk_df.groupby(
                step_col
            ).agg(
                transactions=("high_risk", "size"),
                high_risk_transactions=("high_risk", "sum"),
                average_probability=(
                    "fraud_probability_score",
                    "mean"
                )
            ).reset_index().sort_values(step_col)

            if not trend_report.empty:
                preview(trend_report)

                download_report(
                    "Download Risk Trend Report",
                    trend_report,
                    f"risk_trends_{timestamp}.csv",
                    "trend_report"
                )

            else:
                st.info("No valid time-step values available.")

        else:
            st.info("Time-step column unavailable.")

else:
    st.info(
        "Probability-based reports are unavailable because "
        "no valid fraud probability column was detected."
    )


# =========================================================
# FULL DATASET EXPORT
# =========================================================

st.divider()
st.subheader("Complete Prediction Dataset")

st.metric("Available Records", f"{len(df):,}")

download_report(
    "Download Complete Dataset",
    df,
    f"complete_predictions_{timestamp}.csv",
    "complete_dataset"
)

st.caption(
    "High-risk predictions are investigation indicators, "
    "not confirmed fraud. Export sensitive account data "
    "only through authorized channels."
)
