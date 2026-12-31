import pandas as pd
import streamlit as st

from assets.theme import apply_theme
from src.audit_logger import get_audit_history


st.set_page_config(
    page_title="FraudLens | Alert Audit",
    page_icon="ðŸ“‹",
    layout="wide"
)

apply_theme('investigation')

st.title("Alert Audit")
st.caption(
    "Monitor alert activity, analyst accountability "
    "and recorded status transitions."
)


# ============================================================
# LOAD AUDIT DATA
# ============================================================

try:
    audit = get_audit_history()
except Exception as error:
    st.error("Unable to load the audit history.")
    st.exception(error)
    st.stop()


required_columns = [
    "audit_id",
    "alert_id",
    "old_status",
    "new_status",
    "changed_at",
    "action",
    "actor",
    "details"
]

for column in required_columns:
    if column not in audit.columns:
        audit[column] = None

audit["changed_at"] = pd.to_datetime(
    audit["changed_at"],
    errors="coerce",
    utc=True
)

audit = audit.sort_values(
    "changed_at",
    ascending=False,
    na_position="last"
)


# ============================================================
# EXECUTIVE METRICS
# ============================================================

total_events = len(audit)
unique_alerts = audit["alert_id"].nunique()

status_changes = (
    audit["old_status"]
    .fillna("")
    .astype(str)
    .str.upper()
    != audit["new_status"]
    .fillna("")
    .astype(str)
    .str.upper()
).sum()

unique_analysts = (
    audit["actor"]
    .replace("", pd.NA)
    .nunique()
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Audit Events", total_events)
c2.metric("Unique Alerts", unique_alerts)
c3.metric("Status Changes", int(status_changes))
c4.metric("Recorded Analysts", unique_analysts)

st.divider()


# ============================================================
# FILTERS
# ============================================================

st.subheader("Audit Filters")

f1, f2, f3 = st.columns(3)

actions = sorted(
    audit["action"].dropna().astype(str).unique()
)

statuses = sorted(
    audit["new_status"].dropna().astype(str).unique()
)

with f1:
    selected_action = st.selectbox(
        "Activity Type",
        ["All"] + actions
    )

with f2:
    selected_status = st.selectbox(
        "New Status",
        ["All"] + statuses
    )

with f3:
    search_id = st.text_input(
        "Search Alert ID",
        placeholder="Enter alert ID"
    )

f4, f5 = st.columns(2)

with f4:
    search_actor = st.text_input(
        "Search Analyst",
        placeholder="Enter analyst name"
    )

with f5:
    search_details = st.text_input(
        "Search Audit Details",
        placeholder="Search notes or activity"
    )


# ============================================================
# APPLY FILTERS
# ============================================================

filtered = audit.copy()

if selected_action != "All":
    filtered = filtered[
        filtered["action"].astype(str) == selected_action
    ]

if selected_status != "All":
    filtered = filtered[
        filtered["new_status"].astype(str) == selected_status
    ]

if search_id.strip():
    filtered = filtered[
        filtered["alert_id"]
        .astype(str)
        .str.contains(
            search_id.strip(),
            case=False,
            regex=False
        )
    ]

if search_actor.strip():
    filtered = filtered[
        filtered["actor"]
        .fillna("")
        .astype(str)
        .str.contains(
            search_actor.strip(),
            case=False,
            regex=False
        )
    ]

if search_details.strip():
    filtered = filtered[
        filtered["details"]
        .fillna("")
        .astype(str)
        .str.contains(
            search_details.strip(),
            case=False,
            regex=False
        )
    ]

st.divider()


# ============================================================
# AUDIT ACTIVITY
# ============================================================

st.subheader("Audit Activity")

st.caption(
    f"Showing {len(filtered):,} of {len(audit):,} audit events"
)

if filtered.empty:
    st.info("No matching audit records found.")

else:
    display = filtered.copy()

    display["changed_at"] = display["changed_at"].dt.strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )

    display = display.rename(
        columns={
            "audit_id": "Audit ID",
            "alert_id": "Alert ID",
            "old_status": "Previous Status",
            "new_status": "New Status",
            "changed_at": "Timestamp",
            "action": "Activity",
            "actor": "Analyst",
            "details": "Details"
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Audit Report",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="fraud_alert_audit.csv",
        mime="text/csv",
        use_container_width=True
    )


# ============================================================
# AUDIT INFORMATION
# ============================================================

with st.expander("About the Audit Trail"):

    st.markdown(
        """
        The audit trail records alert activity for
        investigation monitoring and accountability.

        - **Previous Status:** Status before the update.
        - **New Status:** Status after the update.
        - **Analyst:** Recorded user responsible for the activity.
        - **Timestamp:** UTC time of the recorded event.
        - **Details:** Additional investigation information.

        Historical events without analyst information remain
        visible and are not assigned a fictional analyst.
        """
    )
