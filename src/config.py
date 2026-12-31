from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODEL_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"

# Application files
RAW_DATA_PATH = (
    RAW_DIR / "PS_20174392719_1491204439457_log.csv"
)

PREDICTIONS_PATH = (
    PROCESSED_DIR / "fraud_detection_results.csv"
)

MODEL_PATH = MODEL_DIR / "fraud_model.joblib"

ALERT_DB_PATH = DATABASE_DIR / "fraud_alerts.db"

# Fraud risk thresholds
HIGH_RISK_THRESHOLD = 0.80
MEDIUM_RISK_THRESHOLD = 0.40

# Application settings
APP_NAME = "FraudLens Analytics"
APP_VERSION = "1.0.0"
DEFAULT_CURRENCY = "USD"


def classify_risk(score):
    """Classify a fraud probability into a risk category."""
    if not 0 <= score <= 1:
        raise ValueError("Risk score must be between 0 and 1.")

    if score >= HIGH_RISK_THRESHOLD:
        return "HIGH RISK"

    if score >= MEDIUM_RISK_THRESHOLD:
        return "MEDIUM RISK"

    return "LOW RISK"