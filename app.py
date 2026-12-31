from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

from src.prediction_history import (
    initialize_database,
    save_predictions,
    load_prediction_history,
    get_screening_summary,
    load_screening_details,
)

from src.alert_manager import (
    initialize_alerts,
    create_alerts,
    load_alerts,
)

from src.audit_logger import (
    initialize_audit,
    get_alert_audit_history,
    update_alert_status as update_audited_status,
)
from src.alert_manager import normalize_risk_score
from src.investigation_engine import investigate_batch
from assets.theme import apply_theme


st.set_page_config(
    page_title="FraudLens Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()


# ===================================================
# PROJECT PATHS
# ===================================================

MODEL_PATH = Path("models/fraud_model.joblib")

RESULT_PATH = Path(
    "data/processed/fraud_detection_results.csv"
)

RAW_PATH = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


# ===================================================
# MODEL AND DATA LOADING
# ===================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, None

    artifact = joblib.load(MODEL_PATH)

    if isinstance(artifact, dict):
        return artifact["model"], artifact.get("features")

    return artifact, None


@st.cache_data
def load_results():

    if not RESULT_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(RESULT_PATH)


# ===================================================
# FEATURE ENGINEERING
# ===================================================

def prepare_features(df, model, features):

    data = df.copy()

    data["balance_change_orig"] = (
        data["oldbalanceOrg"]
        - data["newbalanceOrig"]
    )

    data["balance_change_dest"] = (
        data["newbalanceDest"]
        - data["oldbalanceDest"]
    )

    data["hour"] = data["step"] % 24

    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)

    elif features is not None:
        expected = list(features)

    else:
        raise ValueError(
            "Model feature information unavailable."
        )

    encoded = pd.get_dummies(
        data,
        dtype=int,
    )

    X = pd.DataFrame(index=data.index)

    for feature in expected:

        if feature in data.columns:
            X[feature] = data[feature]

        elif feature in encoded.columns:
            X[feature] = encoded[feature]

        elif feature.startswith("type_"):
            X[feature] = 0

        else:
            raise ValueError(
                f"Required model feature unavailable: {feature}"
            )

    return X


# ===================================================
# FRAUD PREDICTION
# ===================================================

def predict(df, model, features):

    missing = [
        col for col in COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    if df.empty:
        raise ValueError("No transactions available.")

    if model is None:
        raise ValueError("Fraud model unavailable.")

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Model does not provide fraud probabilities."
        )

    result = df.copy()

    X = prepare_features(
        result,
        model,
        features,
    )

    scores = model.predict_proba(X)[:, 1]

    result["fraud_risk_score"] = scores

    result["predicted_fraud"] = (
        model.predict(X).astype(int)
    )

    result["risk_level"] = np.select(
        [
            scores >= 0.80,
            scores >= 0.40,
        ],
        [
            "HIGH",
            "MEDIUM",
        ],
        default="LOW",
    )

    return result


# ===================================================
# DASHBOARD COMPONENTS
# ===================================================

def metrics(df):

    if df.empty:
        st.info("No records available.")
        return

    fraud_col = next(
        (
            col for col in
            ("predicted_fraud", "isFraud")
            if col in df.columns
        ),
        None,
    )

    fraud = (
        pd.to_numeric(
            df[fraud_col],
            errors="coerce",
        ).fillna(0).sum()
        if fraud_col else None
    )

    total = len(df)

    amount = (
        pd.to_numeric(
            df["amount"],
            errors="coerce",
        ).sum()
        if "amount" in df.columns else None
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Transactions",
        f"{total:,}",
    )

    b.metric(
        "Detected Fraud",
        f"{int(fraud):,}"
        if fraud is not None
        else "Unavailable",
    )

    c.metric(
        "Fraud Rate",
        f"{fraud / total * 100:.3f}%"
        if fraud is not None
        else "Unavailable",
    )

    d.metric(
        "Transaction Value",
        f"{amount:,.2f}"
        if amount is not None
        else "Unavailable",
    )


def download(df, filename, label):

    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


def category_chart(counts, colors):
    counts = counts.copy()
    counts.index = counts.index.astype(str)
    frame = counts.rename_axis("Category").reset_index(name="Transactions")
    chart = alt.Chart(frame).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Category:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Transactions:Q", title="Transactions"),
        color=alt.Color("Category:N", scale=alt.Scale(domain=frame["Category"].tolist(), range=colors[:len(frame)]), legend=None),
        tooltip=["Category:N", "Transactions:Q"],
    ).properties(height=300)
    st.altair_chart(chart, use_container_width=True)


def display_batch(result, screening_id):

    st.success("Screening completed successfully.")

    st.caption(
        f"Screening ID: {screening_id}"
    )

    metrics(result)

    st.subheader("Risk Distribution")

    category_chart(
        result["risk_level"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0),
        ["#0F766E", "#D97706", "#B91C3B"],
    )

    risk = st.selectbox(
        "Filter Risk",
        ["ALL", "HIGH", "MEDIUM", "LOW"],
    )

    filtered = result.copy()

    if risk != "ALL":

        filtered = filtered[
            filtered["risk_level"] == risk
        ]

    filtered = filtered.sort_values(
        "fraud_risk_score",
        ascending=False,
    )

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
    )

    download(
        result,
        f"fraud_screening_{screening_id}.csv",
        "Download Complete Report",
    )

    download(
        result[result["risk_level"] == "HIGH"],
        f"high_risk_{screening_id}.csv",
        "Download High Risk Transactions",
    )


# ===================================================
# SCREENING ENGINE
# ===================================================

def run_screening(df, screening_type):

    result = predict(
        df,
        model,
        features,
    )

    result = investigate_batch(result)

    screening_id = save_predictions(
        result,
        screening_type,
    )

    alert_count = create_alerts(
        result,
        screening_id,
    )

    return result, screening_id, alert_count


# ===================================================
# INITIALIZATION
# ===================================================

initialize_database()

initialize_audit()

model, features = load_model()


def render_main(page):
    # ===================================================
    # APPLICATION HEADER
    # ===================================================

    st.markdown(
        '<div class="main-title">FraudLens Analytics</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Intelligent Transaction Monitoring & Fraud Investigation'
        '</div>',
        unsafe_allow_html=True,
    )


    # ===================================================
    # EXECUTIVE DASHBOARD
    # ===================================================

    if page == "Executive Dashboard":

        st.header("Transaction Overview")

        data = load_results()

        if data.empty:

            st.warning(
                "Historical results unavailable."
            )

        else:

            st.caption(
                "Historical model evaluation dataset"
            )

            metrics(data)

            fraud_col = next(
                (
                    col for col in
                    ("predicted_fraud", "isFraud")
                    if col in data.columns
                ),
                None,
            )

            if fraud_col:

                st.subheader(
                    "Fraud Distribution"
                )

                category_chart(
                    data[fraud_col].value_counts().rename(index={0: "Normal", 1: "Fraud"}).reindex(["Normal", "Fraud"], fill_value=0),
                    ["#64748B", "#B91C3B"],
                )

            if "type" in data.columns:

                st.subheader(
                    "Transaction Type Distribution"
                )

                category_chart(
                    data["type"].value_counts(),
                    ["#64748B", "#0F766E", "#D97706", "#7C3AED", "#94A3B8"],
                )

            if "fraud_risk_score" in data.columns:

                st.subheader(
                    "Highest Risk Transactions"
                )

                highest = data.nlargest(
                    100,
                    "fraud_risk_score",
                )

                st.dataframe(
                    highest,
                    use_container_width=True,
                    hide_index=True,
                )

        st.divider()

        st.subheader("Alert Overview")

        alerts = load_alerts()

        a, b, c = st.columns(3)

        a.metric(
            "Open Alerts",
            int(alerts["status"].eq("OPEN").sum()),
        )

        b.metric(
            "Under Review",
            int(
                alerts["status"]
                .eq("UNDER REVIEW")
                .sum()
            ),
        )

        c.metric(
            "Closed Alerts",
            int(
                alerts["status"]
                .eq("CLOSED")
                .sum()
            ),
        )

        history = load_prediction_history()

        if not history.empty:

            st.subheader(
                "Recent Screening Activity"
            )

            st.dataframe(
                history.head(20),
                use_container_width=True,
                hide_index=True,
            )


    # ===================================================
    # LIVE SCREENING
    # ===================================================

    elif page == "Live Screening":

        st.header("Live Transaction Screening")

        st.caption(
            "Analyze an individual transaction."
        )

        if model is None:

            st.error("Fraud model unavailable.")

        else:

            with st.form("live_screening"):

                a, b = st.columns(2)

                with a:

                    transaction_type = st.selectbox(
                        "Transaction Type",
                        [
                            "PAYMENT",
                            "TRANSFER",
                            "CASH_OUT",
                            "DEBIT",
                            "CASH_IN",
                        ],
                    )

                    amount = st.number_input(
                        "Transaction Amount",
                        min_value=0.0,
                        value=10000.0,
                    )

                    old_org = st.number_input(
                        "Sender Previous Balance",
                        min_value=0.0,
                        value=50000.0,
                    )

                    new_org = st.number_input(
                        "Sender Updated Balance",
                        min_value=0.0,
                        value=40000.0,
                    )

                with b:

                    step = st.number_input(
                        "Transaction Step",
                        min_value=0,
                        value=1,
                    )

                    old_dest = st.number_input(
                        "Recipient Previous Balance",
                        min_value=0.0,
                        value=2000.0,
                    )

                    new_dest = st.number_input(
                        "Recipient Updated Balance",
                        min_value=0.0,
                        value=12000.0,
                    )

                submitted = st.form_submit_button(
                    "Analyze Transaction",
                    use_container_width=True,
                )

            if submitted:

                try:

                    transaction = pd.DataFrame([
                        {
                            "step": step,
                            "type": transaction_type,
                            "amount": amount,
                            "oldbalanceOrg": old_org,
                            "newbalanceOrig": new_org,
                            "oldbalanceDest": old_dest,
                            "newbalanceDest": new_dest,
                        }
                    ])

                    result, screening_id, alert_count = (
                        run_screening(
                            transaction,
                            "Live",
                        )
                    )

                    row = result.iloc[0]

                    st.subheader("Risk Assessment")

                    a, b, c = st.columns(3)

                    a.metric(
                        "Fraud Probability",
                        f"{row['fraud_risk_score'] * 100:.2f}%",
                    )

                    b.metric(
                        "Risk Level",
                        row["risk_level"],
                    )

                    c.metric(
                        "Fraud Prediction",
                        "FRAUD"
                        if row["predicted_fraud"] == 1
                        else "LEGITIMATE",
                    )

                    st.subheader(
                        "Investigation Findings"
                    )

                    st.info(
                        str(
                            row.get(
                                "investigation_notes",
                                "No investigation notes available.",
                            )
                        )
                    )

                    st.caption(
                        f"Screening ID: {screening_id}"
                    )

                    st.caption(
                        f"New alerts created: {alert_count}"
                    )

                    st.dataframe(
                        result,
                        use_container_width=True,
                        hide_index=True,
                    )

                    download(
                        result,
                        f"live_screening_{screening_id}.csv",
                        "Download Screening Report",
                    )

                except Exception as error:

                    st.error(
                        f"Screening failed: {error}"
                    )


    # ===================================================
    # BATCH SCREENING
    # ===================================================

    elif page == "Batch Screening":

        st.header("Batch Transaction Screening")

        st.caption(
            "Upload a CSV file or use sample transactions."
        )

        if model is None:

            st.error("Fraud model unavailable.")

        else:

            uploaded = st.file_uploader(
                "Upload Transaction CSV",
                type=["csv"],
            )

            batch_input = None

            if uploaded is not None:
                upload_token = (uploaded.name, uploaded.size, uploaded.file_id)
                if st.session_state.get("batch_upload_token") != upload_token:
                    st.session_state.pop("batch_result", None)
                    st.session_state["batch_upload_token"] = upload_token

                try:

                    batch_input = pd.read_csv(uploaded)

                    st.success(
                        f"{len(batch_input):,} transactions loaded."
                    )

                except Exception as error:

                    st.error(
                        f"Unable to read CSV: {error}"
                    )

            else:

                demo_path = Path("data/demo_transactions.csv")
                sample_path = RAW_PATH if RAW_PATH.exists() else demo_path

                if sample_path.exists():

                    sample_limit = 10000 if sample_path == RAW_PATH else 100

                    sample_size = st.number_input(
                        "Sample Size",
                        min_value=1,
                        max_value=sample_limit,
                        value=min(1000, sample_limit),
                        step=100 if sample_limit > 100 else 1,
                    )

                    if st.button(
                        "Load Sample Transactions",
                        use_container_width=True,
                    ):

                        st.session_state["batch_input"] = (
                            pd.read_csv(
                                sample_path,
                                nrows=int(sample_size),
                            )
                        )

                        st.session_state.pop(
                            "batch_result",
                            None,
                        )

                    batch_input = st.session_state.get(
                        "batch_input"
                    )

                else:

                    st.warning(
                        "Sample transaction dataset unavailable."
                    )

            if batch_input is not None:

                st.subheader("Transaction Preview")

                st.dataframe(
                    batch_input.head(20),
                    use_container_width=True,
                    hide_index=True,
                )

                missing = [
                    col for col in COLUMNS
                    if col not in batch_input.columns
                ]

                if missing:

                    st.error(
                        "Missing columns: "
                        + ", ".join(missing)
                    )

                else:

                    if st.button(
                        "Run Fraud Screening",
                        use_container_width=True,
                    ):

                        try:

                            with st.spinner(
                                "Analyzing transactions..."
                            ):

                                result, screening_id, alert_count = (
                                    run_screening(
                                        batch_input,
                                        "Batch",
                                    )
                                )

                            st.session_state[
                                "batch_result"
                            ] = result

                            st.session_state[
                                "batch_screening_id"
                            ] = screening_id

                            st.session_state[
                                "batch_alert_count"
                            ] = alert_count

                        except Exception as error:

                            st.error(
                                f"Batch screening failed: {error}"
                            )

            if "batch_result" in st.session_state:

                display_batch(
                    st.session_state["batch_result"],
                    st.session_state["batch_screening_id"],
                )

                st.success(
                    "New alerts created: "
                    f"{st.session_state.get('batch_alert_count', 0)}"
                )


    # ===================================================
    # ALERT MANAGEMENT
    # ===================================================

    elif page == "Alert Management":

        st.header("Alert Management")

        st.caption(
            "Monitor and investigate high-risk transactions."
        )

        notice = st.session_state.pop(
            "alert_status_notice",
            None,
        )

        if notice:
            st.success(notice)

        alerts = load_alerts()

        if alerts.empty:

            st.info(
                "No fraud alerts available yet."
            )

        else:

            a, b, c, d = st.columns(4)

            a.metric(
                "Total Alerts",
                len(alerts),
            )

            b.metric(
                "Open",
                int(
                    alerts["status"].eq("OPEN").sum()
                ),
            )

            c.metric(
                "Under Review",
                int(
                    alerts["status"]
                    .eq("UNDER REVIEW")
                    .sum()
                ),
            )

            d.metric(
                "Closed",
                int(
                    alerts["status"]
                    .eq("CLOSED")
                    .sum()
                ),
            )

            st.subheader("Alert Queue")

            status_filter = st.selectbox(
                "Filter Status",
                [
                    "ALL",
                    "OPEN",
                    "UNDER REVIEW",
                    "CLOSED",
                ],
            )

            filtered = alerts.copy()

            if status_filter != "ALL":

                filtered = filtered[
                    filtered["status"] == status_filter
                ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True,
            )

            if not filtered.empty:

                st.subheader("Alert Investigation")

                selected_alert = st.selectbox(
                    "Select Alert ID",
                    filtered["alert_id"].tolist(),
                )

                alert = filtered[
                    filtered["alert_id"] == selected_alert
                ].iloc[0]

                a, b, c = st.columns(3)

                a.metric(
                    "Risk Score",
                    f"{normalize_risk_score(alert) * 100:.2f}%",
                )

                b.metric(
                    "Transaction Amount",
                    f"{alert['amount']:,.2f}",
                )

                c.metric(
                    "Current Status",
                    alert["status"],
                )

                st.write(
                    "Transaction Type:",
                    alert["transaction_type"],
                )

                st.write(
                    "Screening ID:",
                    alert["screening_id"],
                )

                st.subheader(
                    "Investigation Findings"
                )

                st.info(
                    str(alert["investigation_notes"])
                )

                statuses = [
                    "OPEN",
                    "UNDER REVIEW",
                    "CLOSED",
                ]

                actor = st.text_input(
                    "Analyst Name",
                    key=f"alert_actor_{selected_alert}"
                )

                details = st.text_area(
                    "Status Change Details",
                    key=f"alert_details_{selected_alert}"
                )

                new_status = st.selectbox(
                    "Update Status",
                    statuses,
                    index=statuses.index(
                        alert["status"]
                    ),
                )

                if st.button(
                    "Save Alert Status",
                    use_container_width=True,
                ):

                    try:

                        changed = update_audited_status(
                            selected_alert,
                            new_status,
                            actor=actor,
                            details=details,
                        )

                        if changed:

                            st.session_state[
                                "alert_status_notice"
                            ] = (
                                f"Alert {selected_alert} updated. "
                                "Audit event recorded."
                            )

                            st.rerun()

                        else:

                            st.info(
                                "No status change selected."
                            )

                    except Exception as error:

                        st.error(
                            f"Unable to update alert: {error}"
                        )

                st.divider()

                st.subheader(
                    "Alert Status Audit History"
                )

                audit_history = get_alert_audit_history(
                    selected_alert
                )

                if audit_history.empty:

                    st.info(
                        "No status changes recorded."
                    )

                else:

                    st.dataframe(
                        audit_history,
                        use_container_width=True,
                        hide_index=True,
                    )

                    download(
                        audit_history,
                        f"alert_{selected_alert}_audit.csv",
                        "Download Alert Audit History",
                    )

            download(
                filtered,
                "fraud_alert_report.csv",
                "Download Alert Report",
            )


    # ===================================================
    # PREDICTION HISTORY
    # ===================================================

    elif page == "Prediction History":

        st.header("Prediction History")

        history = load_prediction_history()

        if history.empty:

            st.info(
                "No screening history available."
            )

        else:

            metrics(history)

            summary = get_screening_summary()

            st.subheader("Screening Sessions")

            a, b = st.columns(2)

            a.metric(
                "Total Sessions",
                len(summary),
            )

            b.metric(
                "Batch Sessions",
                int(
                    summary["screening_type"]
                    .str.lower()
                    .eq("batch")
                    .sum()
                ),
            )

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True,
            )

            if not summary.empty:

                selected = st.selectbox(
                    "Select Screening ID",
                    summary["screening_id"].tolist(),
                )

                details = load_screening_details(
                    selected
                )

                st.subheader("Selected Session")

                st.dataframe(
                    details,
                    use_container_width=True,
                    hide_index=True,
                )

                download(
                    details,
                    f"screening_{selected}.csv",
                    "Download Session Report",
                )

            st.subheader(
                "All Prediction Records"
            )

            risk = st.selectbox(
                "Filter by Risk",
                [
                    "ALL",
                    "HIGH",
                    "MEDIUM",
                    "LOW",
                ],
            )

            filtered = history.copy()

            if risk != "ALL":

                filtered = filtered[
                    filtered["risk_level"] == risk
                ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True,
            )

            download(
                filtered,
                "fraudlens_prediction_history.csv",
                "Download Prediction History",
            )


# Native Streamlit navigation keeps one grouped sidebar on every page.
# Main dashboard sections are callable pages; existing secondary files are
# included only when present, so no nonexistent page links are created.
def main_page(title):
    def run():
        render_main(title)
    return run

main_titles = {
    "Executive Dashboard": ("Overview", "dashboard", True),
    "Live Screening": ("Fraud Detection", "live-screening", False),
    "Batch Screening": ("Fraud Detection", "batch-screening", False),
    "Alert Management": ("Investigations", "alert-management", False),
    "Prediction History": ("Analytics", "prediction-history", False),
}
secondary = {
    "Fraud Detection": [("Risk Simulator", "9_Risk_Simulator.py")],
    "Investigations": [
        ("Investigation Notes", "2_Investigation_Notes.py"),
        ("Transaction Forensics", "10_Transaction_Forensics.py"),
        ("Alert Audit", "1_Alert_Audit.py"),
        ("Alert Audit Trail", "16_Alert_Audit_Trail.py"),
    ],
    "Analytics": [
        ("Fraud Intelligence", "3_Fraud_Intelligence.py"),
        ("Model Validation", "4_Model_Validation.py"),
        ("Model Monitoring", "15_Model_Monitoring.py"),
        ("Prediction Explorer", "7_Prediction_Explorer.py"),
        ("Data Quality", "8_Data_Quality.py"),
    ],
    "Administration": [
        ("Report Export", "5_Report_Export.py"),
        ("System Health", "6_System_Health.py"),
    ],
}
pages = {section: [] for section in
         ["Overview", "Fraud Detection", "Investigations", "Analytics", "Administration"]}
for title, (section, url, default) in main_titles.items():
    pages[section].append(st.Page(main_page(title), title=title, url_path=url, default=default))
for section, entries in secondary.items():
    for title, filename in entries:
        path = Path(__file__).parent / "pages" / filename
        if path.is_file():
            pages[section].append(st.Page(str(path), title=title))
pages = {section: entries for section, entries in pages.items() if entries}
selected = st.navigation(pages, position="hidden")

with st.sidebar:
    st.title("FraudLens")
    st.caption("Fraud Intelligence Platform")
    workspace = st.selectbox("Workspace", list(pages), key="fraudlens_workspace")
    st.divider()
    st.caption("QUICK ACCESS")
    st.page_link(pages["Overview"][0])
    if workspace != "Overview":
        st.divider()
        st.caption(workspace.upper())
        for page in pages[workspace]:
            st.page_link(page)

selected.run()
