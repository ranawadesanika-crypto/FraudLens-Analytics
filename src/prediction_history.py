import sqlite3
import uuid
from pathlib import Path

import pandas as pd


DB_PATH = Path("database/prediction_history.db")

REQUIRED_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "fraud_risk_score",
    "predicted_fraud",
    "risk_level",
]


def get_connection():
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.execute("PRAGMA busy_timeout = 30000")

    return conn


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                screening_id TEXT,
                screening_time TEXT DEFAULT CURRENT_TIMESTAMP,
                screening_type TEXT,
                transaction_step REAL,
                amount REAL,
                sender_previous_balance REAL,
                sender_updated_balance REAL,
                recipient_previous_balance REAL,
                recipient_updated_balance REAL,
                fraud_risk_score REAL,
                predicted_fraud INTEGER,
                risk_level TEXT
            )
        """)

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(prediction_history)"
            )
        }

        if "screening_id" not in columns:

            conn.execute("""
                ALTER TABLE prediction_history
                ADD COLUMN screening_id TEXT
            """)

        indexes = {
            "idx_screening_id": "screening_id",
            "idx_history_risk": "risk_level",
            "idx_history_amount": "amount",
            "idx_history_score": "fraud_risk_score",
            "idx_history_time": "screening_time"
        }

        for index_name, column_name in indexes.items():

            conn.execute(f"""
                CREATE INDEX IF NOT EXISTS {index_name}
                ON prediction_history({column_name})
            """)


def save_predictions(df, screening_type):

    initialize_database()

    if df.empty:
        return None

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = df[REQUIRED_COLUMNS].copy()

    numeric_columns = REQUIRED_COLUMNS[:-1]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    scores = data["fraud_risk_score"]

    if scores.isna().any() or not scores.between(0, 1).all():

        raise ValueError(
            "fraud_risk_score must be between 0 and 1."
        )

    if not data["predicted_fraud"].isin([0, 1]).all():

        raise ValueError(
            "predicted_fraud must contain only 0 or 1."
        )

    data["risk_level"] = (
        data["risk_level"]
        .astype(str)
        .str.upper()
    )

    if not data["risk_level"].isin(
        ["LOW", "MEDIUM", "HIGH"]
    ).all():

        raise ValueError("Invalid risk level.")

    screening_id = uuid.uuid4().hex

    records = [
        (
            screening_id,
            str(screening_type),
            *row
        )
        for row in data.itertuples(
            index=False,
            name=None
        )
    ]

    with get_connection() as conn:

        conn.executemany("""
            INSERT INTO prediction_history (
                screening_id,
                screening_type,
                transaction_step,
                amount,
                sender_previous_balance,
                sender_updated_balance,
                recipient_previous_balance,
                recipient_updated_balance,
                fraud_risk_score,
                predicted_fraud,
                risk_level
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, records)

    return screening_id


def load_prediction_history():

    initialize_database()

    with get_connection() as conn:

        history = pd.read_sql_query("""
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
        """, conn)

    if not history.empty:

        history["screening_id"] = (
            history["screening_id"]
            .fillna("Legacy record")
        )

    return history


def search_prediction_history(
    transaction_id=None,
    risk_level=None,
    minimum_amount=None,
    maximum_amount=None,
    screening_type=None,
    limit=1000
):

    initialize_database()

    query = """
        SELECT *
        FROM prediction_history
        WHERE 1=1
    """

    parameters = []

    if transaction_id is not None:

        query += " AND id = ?"
        parameters.append(int(transaction_id))

    if risk_level and risk_level.upper() != "ALL":

        query += " AND UPPER(risk_level) = ?"
        parameters.append(risk_level.upper())

    if minimum_amount is not None:

        query += " AND amount >= ?"
        parameters.append(float(minimum_amount))

    if maximum_amount is not None:

        query += " AND amount <= ?"
        parameters.append(float(maximum_amount))

    if screening_type and screening_type.upper() != "ALL":

        query += " AND screening_type = ?"
        parameters.append(screening_type)

    query += " ORDER BY id DESC"

    if limit is not None:

        query += " LIMIT ?"
        parameters.append(max(1, int(limit)))

    with get_connection() as conn:

        history = pd.read_sql_query(
            query,
            conn,
            params=parameters
        )

    if not history.empty:

        history["screening_id"] = (
            history["screening_id"]
            .fillna("Legacy record")
        )

    return history


def get_screening_summary():

    initialize_database()

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT
                screening_id,
                screening_type,
                COUNT(*) AS transactions,
                COALESCE(
                    SUM(predicted_fraud), 0
                ) AS fraud_detected,
                SUM(
                    CASE
                        WHEN UPPER(risk_level) = 'HIGH'
                        THEN 1
                        ELSE 0
                    END
                ) AS high_risk_transactions,
                COALESCE(
                    SUM(amount), 0
                ) AS total_amount,
                AVG(fraud_risk_score) AS average_risk_score,
                MAX(screening_time) AS latest_screening
            FROM prediction_history
            WHERE screening_id IS NOT NULL
            GROUP BY screening_id, screening_type
            ORDER BY latest_screening DESC
        """, conn)


def load_screening_details(screening_id):

    initialize_database()

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT *
            FROM prediction_history
            WHERE screening_id = ?
            ORDER BY id DESC
        """,
        conn,
        params=(screening_id,))


def get_history_filter_options():

    initialize_database()

    with get_connection() as conn:

        risk_levels = pd.read_sql_query("""
            SELECT DISTINCT risk_level
            FROM prediction_history
            WHERE risk_level IS NOT NULL
            ORDER BY risk_level
        """, conn)["risk_level"].tolist()

        screening_types = pd.read_sql_query("""
            SELECT DISTINCT screening_type
            FROM prediction_history
            WHERE screening_type IS NOT NULL
            ORDER BY screening_type
        """, conn)["screening_type"].tolist()

    return {
        "risk_levels": risk_levels,
        "screening_types": screening_types
    }


def get_prediction_statistics():

    initialize_database()

    with get_connection() as conn:

        result = conn.execute("""
            SELECT
                COUNT(*),
                COALESCE(SUM(predicted_fraud), 0),
                COALESCE(SUM(
                    CASE
                        WHEN UPPER(risk_level) = 'HIGH'
                        THEN 1
                        ELSE 0
                    END
                ), 0),
                COALESCE(AVG(fraud_risk_score), 0),
                COALESCE(SUM(amount), 0),
                COUNT(DISTINCT screening_id)
            FROM prediction_history
        """).fetchone()

    return {
        "total_transactions": int(result[0]),
        "fraud_detected": int(result[1]),
        "high_risk_transactions": int(result[2]),
        "average_risk_score": float(result[3]),
        "total_amount": float(result[4]),
        "total_screenings": int(result[5])
    }