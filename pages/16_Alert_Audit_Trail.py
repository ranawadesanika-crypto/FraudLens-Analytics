import streamlit as st

from assets.theme import apply_theme
from src.alert_manager import initialize_alerts
from src.audit_logger import get_audit_history


st.set_page_config(
    page_title="Alert Audit Trail | FraudLens",
    layout="wide"
)

apply_theme('investigation')

st.title("Alert Audit Trail")
st.caption("Monitor alert status changes and investigation activity.")

initialize_alerts()

audit = get_audit_history()

c1, c2, c3 = st.columns(3)

c1.metric("Total Audit Events", len(audit))

c2.metric(
    "Status Changes",
    int(audit["action"].eq("STATUS_CHANGE").sum())
)

c3.metric(
    "Investigation Notes",
    int(audit["action"].eq("NOTE_ADDED").sum())
)

st.divider()

f1, f2 = st.columns(2)

actions = sorted(audit["action"].dropna().unique())

with f1:
    selected_actions = st.multiselect(
        "Activity type",
        actions,
        default=actions
    )

with f2:
    alert_id = st.text_input("Search alert ID")

filtered = audit[
    audit["action"].isin(selected_actions)
].copy()

if alert_id.strip():
    filtered = filtered[
        filtered["alert_id"].astype(str).str.contains(
            alert_id.strip(),
            regex=False
        )
    ]

if filtered.empty:
    st.info("No matching audit activity.")
else:
    st.subheader("Activity Distribution")

    st.bar_chart(
        filtered["action"].value_counts()
    , color='#A65312')

    st.subheader("Audit Records")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Export Audit Trail",
        filtered.to_csv(index=False).encode("utf-8"),
        "fraudlens_audit_trail.csv",
        "text/csv"
    )

st.caption("FraudLens Analytics | Investigation and Compliance")
