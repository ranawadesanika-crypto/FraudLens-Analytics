from pathlib import Path
import sqlite3

print("=== ALERT MANAGER CODE ===")
print(Path("src/alert_manager.py").read_text(encoding="utf-8"))

print("\n=== DATABASE TABLES ===")

for file in Path(".").rglob("*"):
    if file.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        print(f"\nDatabase: {file}")

        try:
            with sqlite3.connect(
                file.resolve().as_uri() + "?mode=ro",
                uri=True
            ) as conn:
                tables = conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='table'"
                ).fetchall()

                for name, sql in tables:
                    print(f"\nTable: {name}")
                    print(sql)

        except Exception as error:
            print(error)