import sqlite3
from pathlib import Path

import pandas as pd


DB_PATH = Path("database/fraud_alerts.db")

VALID_STATUSES = {"OPEN", "UNDER REVIEW", "CLOSED"}


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH, timeout=30)


def initialize_alerts():
    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS fraud_alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                screening_id TEXT,
                transaction_index TEXT,
                transaction_type TEXT,
                amount REAL,
                risk_score REAL,
                risk_level TEXT,
                investigation_notes TEXT,
                status TEXT DEFAULT 'OPEN',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_alert_screening
            ON fraud_alerts(screening_id, transaction_index)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_alert_status
            ON fraud_alerts(status)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_alert_created
            ON fraud_alerts(created_at)
        """)


def normalize_risk_score(row):

    for column in (
        "risk_score",
        "fraud_probability",
        "fraud_risk_score"
    ):

        value = row.get(column)

        if pd.isna(value):
            continue

        score = float(value)

        # Support older percentage-based predictions.
        if score > 1:
            score /= 100

        if not 0 <= score <= 1:
            raise ValueError(f"Invalid risk score: {score}")

        return score

    raise ValueError("No valid fraud risk score found.")


def create_alerts(df, screening_id):

    initialize_alerts()

    if df.empty or not screening_id:
        return 0

    if "risk_level" not in df.columns:
        raise ValueError("Missing risk_level column.")

    high_risk = df.loc[
        df["risk_level"]
        .astype(str)
        .str.upper()
        .eq("HIGH")
    ]

    if high_risk.empty:
        return 0

    records = []

    for index, row in high_risk.iterrows():

        transaction_index = row.get(
            "transaction_index",
            index
        )

        records.append((
            str(screening_id),
            str(transaction_index),
            str(row.get("type", "")),
            float(row.get("amount", 0)),
            normalize_risk_score(row),
            "HIGH",
            str(row.get("investigation_notes", "")),
        ))

    with get_connection() as conn:

        conn.execute("BEGIN IMMEDIATE")

        before = conn.total_changes

        conn.executemany("""
            INSERT INTO fraud_alerts (
                screening_id,
                transaction_index,
                transaction_type,
                amount,
                risk_score,
                risk_level,
                investigation_notes
            )
            SELECT ?, ?, ?, ?, ?, ?, ?
            WHERE NOT EXISTS (
                SELECT 1
                FROM fraud_alerts
                WHERE screening_id = ?
                  AND transaction_index = ?
            )
        """, [
            record + (record[0], record[1])
            for record in records
        ])

        inserted = conn.total_changes - before

    return inserted


def load_alerts():

    initialize_alerts()

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT
                alert_id,
                screening_id,
                transaction_index,
                transaction_type,
                amount,
                risk_score,
                risk_level,
                investigation_notes,
                status,
                created_at
            FROM fraud_alerts
            ORDER BY alert_id DESC
        """, conn)


def update_alert_status(alert_id, status):

    initialize_alerts()

    status = str(status).strip().upper()

    if status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid alert status: {status}"
        )

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE fraud_alerts
            SET status = ?
            WHERE alert_id = ?
              AND status != ?
        """, (
            status,
            int(alert_id),
            status
        ))

        return cursor.rowcount > 0


def get_alert_summary():

    alerts = load_alerts()

    if alerts.empty:
        return {
            "total": 0,
            "open": 0,
            "under_review": 0,
            "closed": 0
        }

    return {
        "total": len(alerts),
        "open": int(
            alerts["status"].eq("OPEN").sum()
        ),
        "under_review": int(
            alerts["status"].eq("UNDER REVIEW").sum()
        ),
        "closed": int(
            alerts["status"].eq("CLOSED").sum()
        )
    }