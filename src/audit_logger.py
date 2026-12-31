import sqlite3
from pathlib import Path

import pandas as pd


DB_PATH = Path("database/fraud_alerts.db")

ALLOWED_STATUSES = {
    "OPEN",
    "UNDER REVIEW",
    "CLOSED"
}


def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")

    return conn


def initialize_audit():

    # Local import avoids circular dependencies.
    from src.alert_manager import initialize_alerts

    initialize_alerts()

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS alert_audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id INTEGER NOT NULL,
                old_status TEXT,
                new_status TEXT,
                changed_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(alert_audit_log)"
            )
        }

        if "action" not in columns:
            conn.execute("""
                ALTER TABLE alert_audit_log
                ADD COLUMN action TEXT
                DEFAULT 'STATUS_CHANGE'
            """)

        if "actor" not in columns:
            conn.execute("""
                ALTER TABLE alert_audit_log
                ADD COLUMN actor TEXT
            """)

        if "details" not in columns:
            conn.execute("""
                ALTER TABLE alert_audit_log
                ADD COLUMN details TEXT
            """)

        conn.execute("""
            UPDATE alert_audit_log
            SET action = 'STATUS_CHANGE'
            WHERE action IS NULL
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_alert_id
            ON alert_audit_log(alert_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_changed_at
            ON alert_audit_log(changed_at)
        """)

        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS
            fraud_alert_status_audit
            AFTER UPDATE OF status ON fraud_alerts
            FOR EACH ROW
            WHEN OLD.status IS NOT NEW.status
            BEGIN
                INSERT INTO alert_audit_log (
                    alert_id,
                    old_status,
                    new_status
                )
                VALUES (
                    NEW.alert_id,
                    OLD.status,
                    NEW.status
                );
            END
        """)


def update_alert_status(
    alert_id,
    new_status,
    actor=None,
    details=None
):

    initialize_audit()

    alert_id = int(alert_id)
    new_status = str(new_status).strip().upper()

    if new_status not in ALLOWED_STATUSES:
        raise ValueError(
            f"Invalid alert status: {new_status}"
        )

    actor = (
        str(actor).strip()
        if actor is not None
        else None
    )

    details = (
        str(details).strip()
        if details is not None
        else None
    )

    with get_connection() as conn:

        conn.execute("BEGIN IMMEDIATE")

        row = conn.execute("""
            SELECT status
            FROM fraud_alerts
            WHERE alert_id = ?
        """, (alert_id,)).fetchone()

        if row is None:
            raise ValueError("Alert not found.")

        old_status = row[0]

        if old_status == new_status:
            return False

        # Existing SQLite trigger creates the audit entry.
        conn.execute("""
            UPDATE fraud_alerts
            SET status = ?
            WHERE alert_id = ?
        """, (
            new_status,
            alert_id
        ))

        # Attach analyst metadata to the generated entry.
        cursor = conn.execute("""
            UPDATE alert_audit_log
            SET
                action = 'STATUS_CHANGE',
                actor = ?,
                details = ?
            WHERE audit_id = (
                SELECT MAX(audit_id)
                FROM alert_audit_log
                WHERE alert_id = ?
                  AND old_status IS ?
                  AND new_status IS ?
            )
        """, (
            actor,
            details,
            alert_id,
            old_status,
            new_status
        ))

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Audit entry could not be verified. "
                "Status update cancelled."
            )

    return True


def get_audit_history(alert_id=None):

    initialize_audit()

    query = """
        SELECT
            audit_id,
            alert_id,
            action,
            old_status,
            new_status,
            actor,
            details,
            changed_at
        FROM alert_audit_log
    """

    params = ()

    if alert_id is not None:

        query += " WHERE alert_id = ?"

        params = (int(alert_id),)

    query += " ORDER BY audit_id DESC"

    with get_connection() as conn:

        return pd.read_sql_query(
            query,
            conn,
            params=params
        )


def get_alert_audit_history(alert_id=None):

    return get_audit_history(alert_id)


def get_audit_summary():

    audit = get_audit_history()

    if audit.empty:

        return {
            "total_changes": 0,
            "unique_alerts": 0,
            "closed_changes": 0
        }

    return {

        "total_changes": int(
            audit["action"]
            .eq("STATUS_CHANGE")
            .sum()
        ),

        "unique_alerts": int(
            audit["alert_id"].nunique()
        ),

        "closed_changes": int(
            audit["new_status"]
            .eq("CLOSED")
            .sum()
        )
    }


def validate_audit_schema():

    initialize_audit()

    required = {

        "audit_id",
        "alert_id",
        "action",
        "old_status",
        "new_status",
        "actor",
        "details",
        "changed_at"
    }

    with get_connection() as conn:

        existing = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(alert_audit_log)"
            )
        }

        trigger = conn.execute("""
            SELECT 1
            FROM sqlite_master
            WHERE type = 'trigger'
              AND name = 'fraud_alert_status_audit'
        """).fetchone()

    return (
        required.issubset(existing)
        and trigger is not None
    )