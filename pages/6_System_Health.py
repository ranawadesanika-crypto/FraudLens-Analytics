from pathlib import Path
from importlib import metadata
import platform
import sqlite3
import shutil
import os

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="System Health | FraudLens",
    layout="wide"
)

from assets.theme import apply_theme
apply_theme('operations')

ROOT = Path(__file__).resolve().parent.parent
DATABASE_DIR = ROOT / "database"

st.title("System Health & Monitoring")
st.caption(
    "Monitor application components, dependencies, "
    "databases, storage and operational readiness."
)


# =========================================================
# PROJECT COMPONENTS
# =========================================================

REQUIRED_FILES = {
    "Main Application": "app.py",
    "Fraud Model": "models/fraud_model.joblib",
    "Raw Dataset": "data/raw/PS_20174392719_1491204439457_log.csv",
    "Processed Results": "data/processed/fraud_detection_results.csv",
    "Alert Database": "database/fraud_alerts.db",
    "Prediction History Database": "database/prediction_history.db",
    "Investigation Engine": "src/investigation_engine.py",
    "Alert Manager": "src/alert_manager.py",
    "Prediction History Module": "src/prediction_history.py",
    "Application Theme": "assets/theme.py"
}

DEPENDENCIES = {
    "streamlit": "Streamlit",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "joblib": "Joblib",
    "plotly": "Plotly"
}

DATABASES = {
    "Fraud Alerts": DATABASE_DIR / "fraud_alerts.db",
    "Prediction History": DATABASE_DIR / "prediction_history.db"
}


def inspect_files():
    results = []

    for name, relative_path in REQUIRED_FILES.items():
        path = ROOT / relative_path

        try:
            exists = path.is_file()
            size = path.stat().st_size if exists else None

        except OSError:
            exists = False
            size = None

        results.append({
            "Component": name,
            "Path": relative_path,
            "Status": "Available" if exists else "Missing",
            "Size (MB)": round(
                size / (1024 ** 2), 3
            ) if size is not None else None
        })

    return pd.DataFrame(results)


def inspect_dependencies():
    results = []

    for package, label in DEPENDENCIES.items():
        try:
            version = metadata.version(package)
            status = "Installed"

        except metadata.PackageNotFoundError:
            version = "Unavailable"
            status = "Missing"

        results.append({
            "Package": label,
            "Distribution": package,
            "Version": version,
            "Status": status
        })

    return pd.DataFrame(results)


def open_database(path):
    return sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=10
    )


file_df = inspect_files()
dependency_df = inspect_dependencies()

available_files = int(
    file_df["Status"].eq("Available").sum()
)

available_dependencies = int(
    dependency_df["Status"].eq("Installed").sum()
)


# =========================================================
# OVERVIEW
# =========================================================

st.subheader("Operational Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "File Availability",
    f"{available_files}/{len(file_df)}"
)

c2.metric(
    "Installed Dependencies",
    f"{available_dependencies}/{len(dependency_df)}"
)

c3.metric(
    "Python Version",
    platform.python_version()
)

c4.metric(
    "Operating System",
    platform.system()
)


# =========================================================
# RUNTIME ENVIRONMENT
# =========================================================

st.divider()
st.subheader("Runtime Environment")

c1, c2, c3 = st.columns(3)

c1.metric("Python Version", platform.python_version())
c2.metric("System", platform.system())
c3.metric("CPU Cores", os.cpu_count() or "Unknown")

runtime_df = pd.DataFrame({
    "Property": [
        "Operating System",
        "System Release",
        "Architecture",
        "Python Version",
        "Project Directory"
    ],
    "Value": [
        platform.system(),
        platform.release(),
        platform.machine(),
        platform.python_version(),
        str(ROOT)
    ]
})

st.dataframe(
    runtime_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# PROJECT FILE MONITORING
# =========================================================

st.divider()
st.subheader("Project Components")

missing_files = len(file_df) - available_files

c1, c2, c3 = st.columns(3)

c1.metric("Total Components", len(file_df))
c2.metric("Available", available_files)
c3.metric("Missing", missing_files)

st.dataframe(
    file_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# STORAGE MONITORING
# =========================================================

st.divider()
st.subheader("Local Storage")

try:
    usage = shutil.disk_usage(ROOT)

    total_gb = usage.total / (1024 ** 3)
    used_gb = usage.used / (1024 ** 3)
    free_gb = usage.free / (1024 ** 3)
    used_ratio = usage.used / usage.total

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Storage", f"{total_gb:.2f} GB")
    c2.metric("Used Storage", f"{used_gb:.2f} GB")
    c3.metric("Free Storage", f"{free_gb:.2f} GB")

    st.progress(
        used_ratio,
        text=f"{used_ratio:.1%} storage used"
    )

    if free_gb < 5:
        st.warning("Available storage is below 5 GB.")
    else:
        st.success("Storage is above the monitoring threshold.")

except OSError as error:
    st.error(f"Storage inspection failed: {error}")


# =========================================================
# DEPENDENCY MONITORING
# =========================================================

st.divider()
st.subheader("Dependency Monitoring")

missing_dependencies = (
    len(dependency_df) - available_dependencies
)

c1, c2, c3 = st.columns(3)

c1.metric("Required Packages", len(dependency_df))
c2.metric("Installed", available_dependencies)
c3.metric("Missing", missing_dependencies)

st.dataframe(
    dependency_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# DATABASE DIAGNOSTICS
# =========================================================

st.divider()
st.subheader("Database Diagnostics")

database_status = {}
alert_tables = []
alert_columns = []
alert_count = None

required_alert_columns = {
    "alert_id",
    "status"
}

for name, path in DATABASES.items():

    with st.expander(name, expanded=True):

        if not path.is_file():
            database_status[name] = "Missing"
            st.warning("Database file not found.")
            continue

        try:
            size_mb = path.stat().st_size / (1024 ** 2)

            with open_database(path) as connection:

                integrity = connection.execute(
                    "PRAGMA quick_check"
                ).fetchall()

                messages = [row[0] for row in integrity]

                tables = [
                    row[0]
                    for row in connection.execute(
                        """
                        SELECT name
                        FROM sqlite_master
                        WHERE type = 'table'
                        AND name NOT LIKE 'sqlite_%'
                        ORDER BY name
                        """
                    ).fetchall()
                ]

                triggers = [
                    row[0]
                    for row in connection.execute(
                        """
                        SELECT name
                        FROM sqlite_master
                        WHERE type = 'trigger'
                        ORDER BY name
                        """
                    ).fetchall()
                ]

                integrity_ok = messages == ["ok"]

                database_status[name] = (
                    "Healthy" if integrity_ok else "Error"
                )

                c1, c2, c3 = st.columns(3)

                c1.metric("Database Size", f"{size_mb:.3f} MB")
                c2.metric(
                    "Integrity",
                    "Passed" if integrity_ok else "Failed"
                )
                c3.metric("Tables", len(tables))

                if integrity_ok:
                    st.success("SQLite integrity check passed.")
                else:
                    st.error("SQLite integrity issues detected.")
                    st.write(messages)

                st.write("Available tables:", tables)
                st.write("Available triggers:", triggers)

                if name == "Fraud Alerts":
                    alert_tables = tables

                    if "fraud_alerts" in tables:

                        alert_columns = [
                            row[1]
                            for row in connection.execute(
                                "PRAGMA table_info(fraud_alerts)"
                            ).fetchall()
                        ]

                        alert_count = connection.execute(
                            "SELECT COUNT(*) FROM fraud_alerts"
                        ).fetchone()[0]

                        st.metric(
                            "Total Stored Alerts",
                            f"{alert_count:,}"
                        )

                        st.write(
                            "Alert table columns:",
                            alert_columns
                        )

                    else:
                        st.warning("fraud_alerts table not found.")

        except (sqlite3.Error, OSError) as error:
            database_status[name] = "Error"
            st.error(f"Database inspection failed: {error}")


# =========================================================
# READINESS SUMMARY
# =========================================================

st.divider()
st.subheader("Readiness Summary")

dependencies_ready = (
    available_dependencies == len(dependency_df)
)

files_ready = available_files == len(file_df)

databases_ready = (
    len(database_status) == len(DATABASES)
    and all(
        status == "Healthy"
        for status in database_status.values()
    )
)

alert_schema_ready = (
    "fraud_alerts" in alert_tables
    and required_alert_columns.issubset(
        set(alert_columns)
    )
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Dependency Readiness",
    f"{available_dependencies / len(dependency_df):.0%}"
)

c2.metric(
    "File Availability",
    f"{available_files / len(file_df):.0%}"
)

c3.metric(
    "Database Health",
    "Healthy" if databases_ready else "Attention"
)

c4.metric(
    "Alert Schema",
    "Valid" if alert_schema_ready else "Attention"
)

if (
    dependencies_ready
    and files_ready
    and databases_ready
    and alert_schema_ready
):
    st.success(
        "All monitored components passed the configured readiness checks."
    )

else:
    st.warning("Some monitored components require attention.")

    if not files_ready:
        st.write("- Review missing project files.")

    if not dependencies_ready:
        st.write("- Review missing Python dependencies.")

    if not databases_ready:
        st.write("- Review database integrity or missing database files.")

    if not alert_schema_ready:
        st.write("- Review the fraud_alerts table and required columns.")

st.caption(
    "Readiness checks verify file presence, installed package "
    "metadata, database integrity and basic alert schema. "
    "They do not test model loading, predictions or end-to-end "
    "application behavior."
)
