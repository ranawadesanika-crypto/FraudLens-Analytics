
import pandas as pd
from pathlib import Path

FILE = Path("data/raw/PS_20174392719_1491204439457_log.csv")

print("\nFRAUDLENS - DATA INSPECTION")
print("=" * 45)

df = pd.read_csv(FILE)

print("\n1. DATASET SHAPE")
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")

print("\n2. COLUMN INFORMATION")
print(df.dtypes)

print("\n3. MISSING VALUES")
print(df.isnull().sum())

print("\n4. DUPLICATE ROWS")
print(df.duplicated().sum())

print("\n5. FRAUD DISTRIBUTION")
print(df["isFraud"].value_counts())

print("\n6. TRANSACTION TYPES")
print(df["type"].value_counts())

print("\n7. AMOUNT STATISTICS")
print(df["amount"].describe())

print("\nINSPECTION COMPLETED!")
