import sqlite3
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from assets.theme import apply_theme
from src.alert_manager import initialize_alerts
from src.audit_logger import (
    get_connection,
    initialize_audit,
    get_audit_history
)


st.set_page_config(
    page_title="Investigation Notes | FraudLens",
    page_icon="ðŸ“",
    layout="wide"
)

apply_theme('investigation')

st.title("Investigation Notes")
st.caption(
    "Document analyst findings and maintain "
    "a traceable investigation history."
)


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

try:
    initialize_alerts()
    initialize_audit()

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigation_notes (
                note_id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id TEXT NOT NULL,
                analyst_name TEXT NOT NULL,
                investigation_note TEXT NOT NULL,
                case_resolution TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_notes_alert_id
            ON investigation_notes(alert_id)
        """)

        alerts = pd.read_sql_query("""
            SELECT
                alert_id,
                status,
                risk_score
            FROM fraud_alerts
            ORDER BY alert_id DESC
        """, conn)

except Exception as error:
    st.error(f"Database initialization failed: {error}")
    st.stop()


# ============================================================
# ALERT SELECTION
# ============================================================

if alerts.empty:
    st.info(
        "No alerts are available. Generate alerts "
        "through the screening module first."
    )
    st.stop()

selected_alert = st.selectbox(
    "Select Alert",
    alerts["alert_id"].tolist()
)

alert = alerts[
    alerts["alert_id"] == selected_alert
].iloc[0]

c1, c2 = st.columns(2)

c1.metric("Current Status", alert["status"])

risk_score = pd.to_numeric(
    alert["risk_score"],
    errors="coerce"
)

c2.metric(
    "Risk Score",
    f"{risk_score:.2%}" if pd.notna(risk_score) else "N/A"
)

st.divider()


# ============================================================
# INVESTIGATION NOTE ENTRY
# ============================================================

st.subheader("Add Investigation Note")

with st.form("investigation_note", clear_on_submit=True):

    analyst = st.text_input(
        "Analyst Name",
        placeholder="Enter analyst name"
    )

    note = st.text_area(
        "Investigation Findings",
        placeholder=(
            "Document observations, supporting evidence "
            "and recommended next actions..."
        ),
        height=150
    )

    resolution = st.selectbox(
        "Case Resolution",
        [
            "Pending Review",
            "Under Investigation",
            "Escalated",
            "Confirmed Fraud",
            "False Positive",
            "Closed"
        ]
    )

    submitted = st.form_submit_button(
        "Save Investigation Note",
        use_container_width=True
    )

if submitted:

    if not analyst.strip() or not note.strip():

        st.warning(
            "Enter both the analyst name and findings."
        )

    else:

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        conn = None

        try:

            conn = get_connection()
            conn.execute("BEGIN IMMEDIATE")

            conn.execute("""
                INSERT INTO investigation_notes (
                    alert_id,
                    analyst_name,
                    investigation_note,
                    case_resolution,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                str(selected_alert),
                analyst.strip(),
                note.strip(),
                resolution,
                timestamp
            ))

            conn.execute("""
                INSERT INTO alert_audit_log (
                    alert_id,
                    action,
                    actor,
                    details,
                    changed_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                int(selected_alert),
                "NOTE_ADDED",
                analyst.strip(),
                f"Investigation note recorded. "
                f"Resolution: {resolution}",
                timestamp
            ))

            conn.commit()

            st.success(
                "Investigation note and audit event "
                "saved successfully."
            )

        except (sqlite3.Error, ValueError, TypeError) as error:

            if conn is not None:
                conn.rollback()

            st.error(
                f"Unable to save investigation note: {error}"
            )

        finally:

            if conn is not None:
                conn.close()


# ============================================================
# LOAD INVESTIGATION HISTORY
# ============================================================

try:

    with get_connection() as conn:

        notes = pd.read_sql_query("""
            SELECT
                note_id,
                analyst_name,
                investigation_note,
                case_resolution,
                created_at
            FROM investigation_notes
            WHERE alert_id = ?
            ORDER BY note_id DESC
        """, conn, params=(str(selected_alert),))

    audit = get_audit_history(selected_alert)

except Exception as error:

    st.error(
        f"Unable to load investigation history: {error}"
    )
    st.stop()


# ============================================================
# HISTORY TABS
# ============================================================

st.divider()

tab1, tab2 = st.tabs([
    "Investigation History",
    "Audit History"
])


# ============================================================
# TAB 1: INVESTIGATION NOTES
# ============================================================

with tab1:

    st.caption(
        f"{len(notes):,} investigation notes recorded"
    )

    if notes.empty:

        st.info("No investigation notes recorded.")

    else:

        for _, row in notes.iterrows():

            with st.container(border=True):

                left, right = st.columns([3, 1])

                with left:

                    st.markdown(
                        f"**Analyst:** {row['analyst_name']}"
                    )

                with right:

                    st.caption(
                        f"Note #{row['note_id']}"
                    )

                st.caption(
                    f"Recorded: {row['created_at']}"
                )

                st.write(row["investigation_note"])

                st.markdown(
                    f"**Case Resolution:** "
                    f"{row['case_resolution']}"
                )

        st.download_button(
            label="Export Investigation Notes",
            data=notes.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=f"notes_{selected_alert}.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# TAB 2: ALERT AUDIT HISTORY
# ============================================================

with tab2:

    st.caption(
        f"{len(audit):,} audit events recorded"
    )

    if audit.empty:

        st.info("No audit activity recorded.")

    else:

        st.dataframe(
            audit,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Export Audit History",
            data=audit.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=f"audit_{selected_alert}.csv",
            mime="text/csv",
            use_container_width=True
        )
