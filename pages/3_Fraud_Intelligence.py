import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from assets.theme import apply_theme


st.set_page_config(
    page_title="Fraud Intelligence | FraudLens",
    layout="wide"
)

apply_theme('intelligence')

ROOT = Path(__file__).resolve().parent.parent

ALERT_DB = ROOT / "database" / "fraud_alerts.db"
HISTORY_DB = ROOT / "database" / "prediction_history.db"
DATA_PATH = (
    ROOT / "data" / "processed"
    / "fraud_detection_results.csv"
)

st.title("Fraud Intelligence")
st.caption(
    "Transaction risk patterns, alert monitoring "
    "and investigation performance analytics."
)


# ============================================================
# DATA UTILITIES
# ============================================================

@st.cache_data
def load_predictions(path, modified_time):
    return pd.read_csv(path, low_memory=False)


def load_table(db_path, table_name):
    if not db_path.exists():
        return pd.DataFrame()

    allowed_tables = {
        "fraud_alerts",
        "investigation_notes",
        "prediction_history"
    }

    if table_name not in allowed_tables:
        raise ValueError("Unsupported database table.")

    with sqlite3.connect(db_path) as conn:

        exists = conn.execute("""
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
        """, (table_name,)).fetchone()

        if not exists:
            return pd.DataFrame()

        return pd.read_sql_query(
            f'SELECT * FROM "{table_name}"',
            conn
        )


def download_csv(label, df, filename, key):
    if not df.empty:
        st.download_button(
            label,
            df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            key=key
        )


def normalize_status(series):
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )


def load_safe_table(path, table):
    try:
        return load_table(path, table)
    except (sqlite3.Error, OSError) as error:
        st.error(f"Unable to load {table}: {error}")
        return pd.DataFrame()


tabs = st.tabs([
    "Transaction Intelligence",
    "Alert Intelligence",
    "Screening History",
    "Export Center"
])


# ============================================================
# TRANSACTION INTELLIGENCE
# ============================================================

with tabs[0]:

    uploaded = st.file_uploader(
        "Upload prediction data (optional)",
        type=["csv"]
    )

    try:

        if uploaded is not None:
            df = pd.read_csv(uploaded, low_memory=False)

        elif DATA_PATH.exists():
            df = load_predictions(
                str(DATA_PATH),
                DATA_PATH.stat().st_mtime
            ).copy()

        else:
            df = pd.DataFrame()

    except Exception as error:
        st.error(f"Unable to read prediction data: {error}")
        df = pd.DataFrame()

    if df.empty:

        st.info("No transaction prediction data available.")

    else:

        df.columns = df.columns.str.strip()

        score_col = next(
            (
                column for column in [
                    "risk_score",
                    "fraud_probability",
                    "fraud_risk_score",
                    "fraud_score",
                    "probability"
                ]
                if column in df.columns
            ),
            None
        )

        if score_col is None:

            st.error("Fraud probability column not found.")

        else:

            scores = pd.to_numeric(
                df[score_col],
                errors="coerce"
            )

            if score_col == "fraud_risk_score":
                scores = scores.where(
                    scores <= 1,
                    scores / 100
                )

            original_count = len(df)

            df["normalized_risk_score"] = scores

            df = df[
                df["normalized_risk_score"].between(0, 1)
            ].copy()

            invalid_count = original_count - len(df)

            if invalid_count:
                st.warning(
                    f"{invalid_count:,} records excluded "
                    "because their risk scores were invalid."
                )

            if df.empty:

                st.info("No valid risk scores available.")

            else:

                threshold = st.slider(
                    "High-risk probability threshold",
                    0.0,
                    1.0,
                    0.80,
                    0.01
                )

                df["high_risk"] = (
                    df["normalized_risk_score"] >= threshold
                )

                if "amount" in df.columns:
                    df["amount"] = pd.to_numeric(
                        df["amount"],
                        errors="coerce"
                    )

                total = len(df)
                high_risk = int(df["high_risk"].sum())

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Transactions", f"{total:,}")
                c2.metric("High-Risk Records", f"{high_risk:,}")
                c3.metric(
                    "High-Risk Rate",
                    f"{high_risk / total:.2%}"
                )

                if (
                    "amount" in df.columns
                    and df["amount"].notna().any()
                ):

                    exposure = df.loc[
                        df["high_risk"], "amount"
                    ].sum()

                    c4.metric(
                        "Potential Risk Exposure",
                        f"{exposure:,.2f}"
                    )

                else:
                    c4.metric("Potential Risk Exposure", "N/A")

                # TRANSACTION TYPE

                if "type" in df.columns:

                    st.subheader("Risk by Transaction Type")

                    type_summary = df.groupby("type").agg(
                        transactions=("high_risk", "size"),
                        high_risk_transactions=(
                            "high_risk", "sum"
                        ),
                        average_risk=(
                            "normalized_risk_score", "mean"
                        )
                    )

                    type_summary["high_risk_rate"] = (
                        type_summary["high_risk_transactions"]
                        / type_summary["transactions"]
                    )

                    type_summary = type_summary.sort_values(
                        "high_risk_rate",
                        ascending=False
                    )

                    st.dataframe(
                        type_summary,
                        use_container_width=True
                    )

                    st.bar_chart(
                        type_summary["high_risk_rate"]
                    , color='#7544B5')

                # RISK TREND

                if "step" in df.columns:

                    df["step"] = pd.to_numeric(
                        df["step"],
                        errors="coerce"
                    )

                    trend = df.groupby("step").agg(
                        average_risk=(
                            "normalized_risk_score", "mean"
                        ),
                        high_risk_rate=("high_risk", "mean")
                    ).sort_index()

                    if not trend.empty:
                        st.subheader("Risk Trend")
                        st.line_chart(trend, color='#7544B5')

                # AMOUNT ANALYSIS

                if "amount" in df.columns:

                    st.subheader("Risk by Transaction Amount")

                    df["amount_segment"] = pd.cut(
                        df["amount"],
                        bins=[
                            0, 1000, 10000,
                            100000, 1000000, float("inf")
                        ],
                        labels=[
                            "1K and below",
                            "1Kâ€“10K",
                            "10Kâ€“100K",
                            "100Kâ€“1M",
                            "Above 1M"
                        ],
                        include_lowest=True
                    )

                    amount_summary = df.groupby(
                        "amount_segment",
                        observed=True
                    ).agg(
                        transactions=("high_risk", "size"),
                        high_risk_rate=("high_risk", "mean"),
                        average_risk=(
                            "normalized_risk_score", "mean"
                        )
                    )

                    st.dataframe(
                        amount_summary,
                        use_container_width=True
                    )

                # ACCOUNT ANALYSIS

                account_columns = {
                    "nameOrig": "Origin",
                    "nameDest": "Destination"
                }

                for column, label in account_columns.items():

                    if column in df.columns:

                        st.subheader(
                            f"High-Risk {label} Accounts"
                        )

                        account_summary = (
                            df[df["high_risk"]]
                            .groupby(column)
                            .size()
                            .sort_values(ascending=False)
                            .head(20)
                            .rename("High-Risk Transactions")
                        )

                        if account_summary.empty:
                            st.info("No high-risk accounts found.")
                        else:
                            st.dataframe(
                                account_summary,
                                use_container_width=True
                            )

                # HIGHEST RISK RECORDS

                st.subheader("Highest-Risk Transactions")

                top_risk = df.nlargest(
                    min(100, len(df)),
                    "normalized_risk_score"
                )

                st.dataframe(
                    top_risk,
                    use_container_width=True,
                    hide_index=True
                )

                download_csv(
                    "Export Fraud Intelligence Report",
                    top_risk,
                    "fraud_intelligence_report.csv",
                    "top_risk_export"
                )

                st.caption(
                    "High-risk predictions are investigation "
                    "indicators, not confirmed fraud."
                )


# ============================================================
# ALERT INTELLIGENCE
# ============================================================

with tabs[1]:

    alerts = load_safe_table(ALERT_DB, "fraud_alerts")
    notes = load_safe_table(
        ALERT_DB,
        "investigation_notes"
    )

    if alerts.empty:

        st.info("No fraud alerts available.")

    else:

        total_alerts = len(alerts)

        investigated = 0

        if (
            not notes.empty
            and "alert_id" in notes.columns
            and "alert_id" in alerts.columns
        ):

            alert_ids = set(
                alerts["alert_id"].dropna().astype(str)
            )

            note_ids = set(
                notes["alert_id"].dropna().astype(str)
            )

            investigated = len(alert_ids.intersection(note_ids))

        confirmed = 0
        false_positive = 0

        if "status" in alerts.columns:

            status = normalize_status(alerts["status"])

            confirmed = int(
                status.isin([
                    "confirmed_fraud",
                    "confirmed"
                ]).sum()
            )

            false_positive = int(
                status.isin([
                    "false_positive",
                    "false_positive_closed"
                ]).sum()
            )

        coverage = investigated / total_alerts

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Alerts", f"{total_alerts:,}")
        c2.metric(
            "Investigated Alerts",
            f"{investigated:,}"
        )
        c3.metric("Confirmed Fraud", f"{confirmed:,}")
        c4.metric("False Positives", f"{false_positive:,}")

        st.subheader("Investigation Coverage")

        st.metric("Coverage", f"{coverage:.2%}")
        st.progress(float(coverage))

        st.caption(
            "Percentage of alerts with at least one "
            "matching investigation note."
        )

        if "status" in alerts.columns:

            st.subheader("Alerts by Status")
            st.bar_chart(alerts["status"].value_counts(), color='#7544B5')

        if "risk_level" in alerts.columns:

            st.subheader("Alerts by Risk Level")
            st.bar_chart(alerts["risk_level"].value_counts(), color='#7544B5')

        with st.expander("View Alert Records"):

            st.dataframe(
                alerts,
                use_container_width=True,
                hide_index=True
            )

        with st.expander("View Investigation Notes"):

            if notes.empty:
                st.info("No investigation notes available.")
            else:
                st.dataframe(
                    notes,
                    use_container_width=True,
                    hide_index=True
                )


# ============================================================
# SCREENING HISTORY
# ============================================================

with tabs[2]:

    history = load_safe_table(
        HISTORY_DB,
        "prediction_history"
    )

    if history.empty:

        st.info("No prediction history available yet.")

    else:

        st.metric(
            "Available Screening Records",
            f"{len(history):,}"
        )

        if "risk_level" in history.columns:

            st.subheader("Screening Risk Distribution")

            st.bar_chart(
                history["risk_level"].value_counts()
            , color='#7544B5')

        metric_candidates = [
            "risk_score",
            "fraud_probability",
            "fraud_risk_score",
            "amount"
        ]

        available_metrics = [
            column for column in metric_candidates
            if column in history.columns
        ]

        if available_metrics:

            selected_column = st.selectbox(
                "Select Screening Metric",
                available_metrics
            )

            chart_data = history.copy()

            chart_data[selected_column] = pd.to_numeric(
                chart_data[selected_column],
                errors="coerce"
            )

            if selected_column == "fraud_risk_score":
                chart_data[selected_column] = (
                    chart_data[selected_column].where(
                        chart_data[selected_column] <= 1,
                        chart_data[selected_column] / 100
                    )
                )

            if "created_at" in chart_data.columns:

                chart_data["created_at"] = pd.to_datetime(
                    chart_data["created_at"],
                    errors="coerce",
                    utc=True
                )

                trend = (
                    chart_data.dropna(subset=["created_at"])
                    .groupby("created_at")[selected_column]
                    .mean()
                    .sort_index()
                )

                if not trend.empty:
                    st.line_chart(trend, color='#7544B5')

                else:
                    st.info("No valid screening timestamps.")

            else:
                st.info("Screening timestamps are unavailable.")

        with st.expander("View Screening Records"):

            st.dataframe(
                history,
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# EXPORT CENTER
# ============================================================

with tabs[3]:

    st.subheader("Analytics Export Center")

    alerts = load_safe_table(ALERT_DB, "fraud_alerts")
    notes = load_safe_table(
        ALERT_DB,
        "investigation_notes"
    )
    history = load_safe_table(
        HISTORY_DB,
        "prediction_history"
    )

    exports = [
        (
            "Alert Dataset",
            alerts,
            "fraud_alert_analytics.csv",
            "alert_export"
        ),
        (
            "Investigation Dataset",
            notes,
            "fraud_investigation_analytics.csv",
            "notes_export"
        ),
        (
            "Screening History",
            history,
            "fraud_screening_history.csv",
            "history_export"
        )
    ]

    columns = st.columns(3)

    for column, item in zip(columns, exports):

        label, data, filename, key = item

        with column:

            st.metric(label, f"{len(data):,} records")

            download_csv(
                f"Download {label}",
                data,
                filename,
                key
            )

    if all(item[1].empty for item in exports):
        st.info("No analytics records available for export.")


st.divider()

st.caption(
    "FraudLens Analytics | Fraud Intelligence and Monitoring"
)
