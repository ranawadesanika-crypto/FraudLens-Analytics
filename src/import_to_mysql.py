
import csv
import mysql.connector
from pathlib import Path
from getpass import getpass

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = BASE_DIR / "data/raw/PS_20174392719_1491204439457_log.csv"

password = getpass("Enter MySQL root password: ")

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password=password,
    database="fraudlens_db"
)

cursor = conn.cursor()

columns = (
    "step", "type", "amount", "nameOrig",
    "oldbalanceOrg", "newbalanceOrig", "nameDest",
    "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud"
)

sql = """
INSERT INTO transactions
(step, type, amount, nameOrig, oldbalanceOrg,
 newbalanceOrig, nameDest, oldbalanceDest,
 newbalanceDest, isFraud, isFlaggedFraud)
VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
"""

# Existing partial import will be replaced by a complete import.
cursor.execute("TRUNCATE TABLE transactions")
conn.commit()

batch = []
total = 0
batch_size = 5000

try:
    with open(CSV_FILE, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            batch.append(tuple(row[col] for col in columns))

            if len(batch) >= batch_size:
                cursor.executemany(sql, batch)
                conn.commit()
                total += len(batch)
                batch.clear()

                print(f"Imported: {total:,} rows", flush=True)

        if batch:
            cursor.executemany(sql, batch)
            conn.commit()
            total += len(batch)

    print(f"\nIMPORT COMPLETE: {total:,} rows")

except Exception as error:
    conn.rollback()
    print("Import stopped:", error)

finally:
    cursor.close()
    conn.close()
