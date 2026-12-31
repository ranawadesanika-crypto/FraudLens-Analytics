
import mysql.connector

def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="S@noel00",
        database="fraudlens_db"
    )

if __name__ == "__main__":
    try:
        connection = get_connection()
        print("MySQL connection successful!")
        connection.close()
    except Exception as e:
        print("Connection failed:", e)
