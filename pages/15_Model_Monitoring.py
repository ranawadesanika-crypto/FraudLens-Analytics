from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Model Monitoring | FraudLens",
    layout="wide"
)

from assets.theme import apply_theme
apply_theme('model')

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "fraud_detection_results.csv"

st.title("Model Monitoring")
st.caption("Monitor prediction drift and transaction behavior.")


@st.cache_data
def load_data(path, modified):
    return pd.read_csv(path, low_memory=False)


uploaded = st.file_uploader(
    "Upload monitoring dataset (optional)",
    type=["csv"]
)

try:
    if uploaded is not None:
        df = pd.read_csv(uploaded, low_memory=False)
    elif DATA_PATH.exists():
        df = load_data(
            str(DATA_PATH),
            DATA_PATH.stat().st_mtime_ns
        ).copy()
    else:
        st.warning("Monitoring dataset not found.")
        st.stop()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

if df.empty:
    st.warning("No monitoring data available.")
    st.stop()

df.columns = df.columns.str.strip()

score_col = next(
    (
        col for col in [
            "fraud_probability",
            "risk_score",
            "fraud_score",
            "probability"
        ]
        if col in df.columns
    ),
    None
)

if score_col is None:
    st.error("Fraud probability column not found.")
    st.stop()

df[score_col] = pd.to_numeric(
    df[score_col],
    errors="coerce"
)

df = df[df[score_col].between(0, 1)].copy()

if df.empty:
    st.warning("No valid prediction records.")
    st.stop()


def calculate_psi(reference, comparison, bins=10):
    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    reference = reference[np.isfinite(reference)]
    comparison = comparison[np.isfinite(comparison)]

    if len(reference) < 10 or len(comparison) < 10:
        return np.nan

    edges = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(edges) < 3:
        return np.nan

    edges = edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(
        reference, bins=edges
    )[0]

    cur_counts = np.histogram(
        comparison, bins=edges
    )[0]

    ref_pct = ref_counts / ref_counts.sum()
    cur_pct = cur_counts / cur_counts.sum()

    epsilon = 1e-6

    ref_pct = np.maximum(ref_pct, epsilon)
    cur_pct = np.maximum(cur_pct, epsilon)

    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()

    return float(
        np.sum(
            (cur_pct - ref_pct)
            * np.log(cur_pct / ref_pct)
        )
    )


def drift_status(value):
    if pd.isna(value):
        return "Insufficient variation"
    if value < 0.10:
        return "Stable"
    if value < 0.25:
        return "Moderate drift"
    return "Significant drift"


st.subheader("Monitoring Configuration")

baseline_ratio = st.slider(
    "Baseline data percentage",
    20, 80, 50, 5
)

threshold = st.slider(
    "High-risk probability threshold",
    0.0, 1.0, 0.80, 0.01
)

if "step" in df.columns:
    df["step"] = pd.to_numeric(
        df["step"],
        errors="coerce"
    )

    if df["step"].notna().all():
        df = df.sort_values(
            "step",
            kind="stable"
        ).reset_index(drop=True)

        st.caption(
            "Records are ordered by transaction time step."
        )
    else:
        st.warning(
            "Incomplete time-step values: using dataset row order."
        )
else:
    st.warning(
        "Time-step column unavailable: using dataset row order."
    )

split = int(len(df) * baseline_ratio / 100)

if split < 10 or len(df) - split < 10:
    st.error(
        "At least 10 records are required in each period."
    )
    st.stop()

baseline = df.iloc[:split]
current = df.iloc[split:]


st.subheader("Prediction Drift")

score_psi = calculate_psi(
    baseline[score_col],
    current[score_col]
)

c1, c2, c3 = st.columns(3)

c1.metric("Baseline Records", f"{len(baseline):,}")
c2.metric("Current Records", f"{len(current):,}")
c3.metric(
    "Prediction PSI",
    f"{score_psi:.4f}"
    if not pd.isna(score_psi) else "N/A"
)

st.write("Drift assessment:", drift_status(score_psi))

comparison = pd.DataFrame({
    "Period": ["Baseline", "Current"],
    "Average Probability": [
        baseline[score_col].mean(),
        current[score_col].mean()
    ],
    "Median Probability": [
        baseline[score_col].median(),
        current[score_col].median()
    ],
    "High-Risk Rate": [
        baseline[score_col].ge(threshold).mean(),
        current[score_col].ge(threshold).mean()
    ]
})

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

st.bar_chart(comparison.set_index("Period"), color='#087E87')


st.divider()
st.subheader("Transaction Feature Drift")

features = [
    col for col in [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]
    if col in df.columns
]

results = []

for feature in features:
    ref = pd.to_numeric(
        baseline[feature],
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    cur = pd.to_numeric(
        current[feature],
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    if len(ref) < 10 or len(cur) < 10:
        continue

    psi = calculate_psi(ref, cur)

    results.append({
        "Feature": feature,
        "Baseline Mean": ref.mean(),
        "Current Mean": cur.mean(),
        "PSI": psi,
        "Status": drift_status(psi)
    })

if results:
    drift_df = pd.DataFrame(results)

    st.dataframe(
        drift_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Drift Report",
        drift_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="model_drift_report.csv",
        mime="text/csv"
    )
else:
    st.info("No suitable numerical features available.")


if "step" in df.columns and df["step"].notna().any():
    st.divider()
    st.subheader("Risk Trend Over Time")

    trend = df.groupby("step").agg(
        average_probability=(score_col, "mean"),
        high_risk_rate=(
            score_col,
            lambda values: values.ge(threshold).mean()
        )
    ).sort_index()

    st.line_chart(trend, color='#087E87')


st.caption(
    "PSI below 0.10: stable; 0.10â€“0.25: moderate drift; "
    "0.25 and above: significant drift. These are "
    "heuristic thresholds, not universal rules."
)

st.caption(
    "Prediction drift does not prove model degradation. "
    "Actual performance monitoring requires verified fraud labels."
)
