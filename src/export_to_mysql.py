
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine

BASE_DIR = Path(__file__).resolve().parent.parent

# Replace YOUR_MYSQL_PASSWORD
engine = create_engine(
    "mysql+pymysql://root:YOUR_MYSQL_PASSWORD@localhost:3306/fraudlens_db"
)

files = {
    "fraud_detection_results": "data/processed/fraud_detection_results.csv",
    "fraud_alerts": "data/processed/fraud_alerts.csv",
    "investigation_queue": "data/processed/investigation_queue.csv",
    "customer_behaviour": "data/processed/customer_behaviour_analysis.csv",
    "recipient_risk": "data/processed/recipient_risk_analysis.csv",
    "transaction_anomalies": "data/processed/transaction_anomalies.csv",
    "fraud_trends": "data/processed/fraud_trends.csv"
}

for table, relative_path in files.items():
    file_path = BASE_DIR / relative_path

    if file_path.exists():
        df = pd.read_csv(file_path)
        df.to_sql(table, con=engine, if_exists="replace",
                  index=False, chunksize=5000)
        print(f"Imported: {table} ({len(df)} rows)")
    else:
        print(f"Skipped missing file: {relative_path}")

print("MySQL analytics export completed!")
