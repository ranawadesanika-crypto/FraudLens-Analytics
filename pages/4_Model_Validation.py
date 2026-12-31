from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
)

from assets.theme import apply_theme


st.set_page_config(
    page_title="Model Validation | FraudLens",
    layout="wide"
)

apply_theme('model')

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "processed"
    / "fraud_detection_results.csv"
)

st.title("Model Validation")
st.caption(
    "Evaluate classification performance, data quality "
    "and fraud detection thresholds."
)


# ============================================================
# DATA UTILITIES
# ============================================================

@st.cache_data
def load_results(path, modified_time):
    return pd.read_csv(path, low_memory=False)


def find_column(columns, candidates):
    lookup = {
        str(column).strip().lower(): column
        for column in columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def normalize_binary(series):
    mapping = {
        "0": 0,
        "0.0": 0,
        "false": 0,
        "no": 0,
        "1": 1,
        "1.0": 1,
        "true": 1,
        "yes": 1,
    }

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )


@st.cache_data
def analyze_thresholds(labels, scores):

    order = np.argsort(scores)

    sorted_scores = scores[order]
    sorted_labels = labels[order]

    cumulative = np.concatenate([
        [0],
        np.cumsum(sorted_labels)
    ])

    total_positive = cumulative[-1]
    total = len(labels)

    rows = []

    for threshold in np.linspace(0, 1, 101):

        index = np.searchsorted(
            sorted_scores,
            threshold,
            side="left"
        )

        tp = total_positive - cumulative[index]
        fp = total - index - tp
        fn = total_positive - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        rows.append({
            "Threshold": round(threshold, 2),
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

    return pd.DataFrame(rows)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

uploaded = st.file_uploader(
    "Upload labeled prediction results (optional)",
    type=["csv"]
)

try:

    if uploaded is not None:

        df = pd.read_csv(
            uploaded,
            low_memory=False
        )

    elif DATA_PATH.exists():

        df = load_results(
            str(DATA_PATH),
            DATA_PATH.stat().st_mtime_ns
        ).copy()

    else:

        st.error(f"Results file not found: {DATA_PATH}")
        st.stop()

except Exception as error:

    st.error(f"Unable to load validation data: {error}")
    st.stop()


if df.empty:

    st.warning("No validation records available.")
    st.stop()


# ============================================================
# DATA QUALITY
# ============================================================

st.subheader("Data Quality")

missing_count = int(df.isna().sum().sum())
duplicate_count = int(df.duplicated().sum())

c1, c2, c3 = st.columns(3)

c1.metric("Total Records", f"{len(df):,}")
c2.metric("Missing Values", f"{missing_count:,}")
c3.metric("Duplicate Rows", f"{duplicate_count:,}")

quality = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isna().sum().values,
    "Data Type": df.dtypes.astype(str).values,
})

with st.expander("View Column Quality Details"):

    st.dataframe(
        quality,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# COLUMN DETECTION
# ============================================================

label_col = find_column(
    df.columns,
    [
        "isFraud",
        "actual",
        "actual_fraud",
        "actual_label",
        "true_label",
        "label"
    ]
)

score_col = find_column(
    df.columns,
    [
        "fraud_probability",
        "fraud_score",
        "probability",
        "prediction_probability",
        "risk_score",
        "fraud_risk_score",
        "fraud_prob"
    ]
)

prediction_col = find_column(
    df.columns,
    [
        "predicted_fraud",
        "prediction",
        "predicted_label",
        "predicted"
    ]
)

if label_col is None:

    st.error("Actual fraud label column not found.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()


if score_col is None and prediction_col is None:

    st.error("Prediction or probability column not found.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()


# ============================================================
# DATA PREPARATION
# ============================================================

actual = normalize_binary(df[label_col])

valid = actual.notna()

threshold = 0.50
scores = None

if score_col is not None:

    scores = pd.to_numeric(
        df[score_col],
        errors="coerce"
    )

    if score_col.strip().lower() == "fraud_risk_score":

        scores = scores.where(
            scores <= 1,
            scores / 100
        )

    valid &= scores.between(0, 1)

    threshold = st.slider(
        "Fraud Classification Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.01
    )

    predicted = (scores >= threshold).astype(int)

else:

    predicted = normalize_binary(
        df[prediction_col]
    )

    valid &= predicted.notna()


y_true = actual[valid].astype(int)
y_pred = predicted[valid].astype(int)

if y_true.empty:

    st.error(
        "No valid labeled prediction records available."
    )

    st.stop()


validation = pd.DataFrame({
    "actual_label": y_true,
    "predicted_label": y_pred
})

if scores is not None:

    y_score = scores[valid]

    validation["fraud_probability"] = y_score


# ============================================================
# PERFORMANCE METRICS
# ============================================================

st.divider()

st.subheader("Classification Performance")

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{accuracy:.2%}")
c2.metric("Precision", f"{precision:.2%}")
c3.metric("Recall", f"{recall:.2%}")
c4.metric("F1 Score", f"{f1:.2%}")

st.caption(
    f"Evaluated {len(y_true):,} valid records. "
    f"Excluded {len(df) - len(y_true):,} invalid records."
)

st.info(
    "These metrics describe the supplied dataset. "
    "Training-set results do not establish performance "
    "on unseen transactions."
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

st.divider()

st.subheader("Confusion Matrix")

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

matrix = pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=[
        "Actual Legitimate",
        "Actual Fraud"
    ],
    columns=[
        "Predicted Legitimate",
        "Predicted Fraud"
    ]
)

st.dataframe(
    matrix,
    use_container_width=True
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("True Negatives", f"{tn:,}")
c2.metric("False Positives", f"{fp:,}")
c3.metric("False Negatives", f"{fn:,}")
c4.metric("True Positives", f"{tp:,}")


# ============================================================
# PROBABILITY-BASED EVALUATION
# ============================================================

if scores is not None:

    st.divider()

    st.subheader("Probability-Based Evaluation")

    c1, c2 = st.columns(2)

    if y_true.nunique() == 2:

        auc = roc_auc_score(
            y_true,
            y_score
        )

        c1.metric("ROC-AUC", f"{auc:.4f}")

    else:

        c1.metric("ROC-AUC", "N/A")


    if y_true.sum() > 0:

        ap = average_precision_score(
            y_true,
            y_score
        )

        c2.metric("Average Precision", f"{ap:.4f}")

    else:

        c2.metric("Average Precision", "N/A")


    # ROC CURVE

    if y_true.nunique() == 2:

        st.subheader("ROC Curve")

        fpr, tpr, _ = roc_curve(
            y_true,
            y_score
        )

        roc_data = pd.DataFrame({
            "False Positive Rate": fpr,
            "True Positive Rate": tpr
        })

        st.line_chart(
            roc_data,
            x="False Positive Rate",
            y="True Positive Rate"
        , color='#087E87')


    # PRECISION-RECALL CURVE

    st.subheader("Precisionâ€“Recall Curve")

    if y_true.sum() > 0:

        precisions, recalls, _ = precision_recall_curve(
            y_true,
            y_score
        )

        curve = pd.DataFrame({
            "Recall": recalls,
            "Precision": precisions
        })

        st.line_chart(
            curve,
            x="Recall",
            y="Precision"
        , color='#087E87')

    else:

        st.info("No positive fraud labels available.")


    # THRESHOLD ANALYSIS

    st.divider()

    st.subheader("Threshold Performance Analysis")

    threshold_df = analyze_thresholds(
        y_true.to_numpy(),
        y_score.to_numpy()
    )

    st.line_chart(
        threshold_df,
        x="Threshold",
        y=[
            "Precision",
            "Recall",
            "F1 Score"
        ]
    , color=['#087E87', '#A65312', '#B91C3B'])

    with st.expander("View Threshold Metrics"):

        st.dataframe(
            threshold_df,
            use_container_width=True,
            hide_index=True
        )

    best = threshold_df.loc[
        threshold_df["F1 Score"].idxmax()
    ]

    c1, c2 = st.columns(2)

    c1.metric(
        "Best Tested F1 Threshold",
        f"{best['Threshold']:.2f}"
    )

    c2.metric(
        "Best Tested F1 Score",
        f"{best['F1 Score']:.2%}"
    )

    st.caption(
        "The operational threshold should also account "
        "for false-positive costs, missed fraud and "
        "investigation capacity."
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

st.divider()

st.subheader("Classification Report")

report = pd.DataFrame(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Legitimate",
            "Fraud"
        ],
        output_dict=True,
        zero_division=0
    )
).transpose()

st.dataframe(
    report,
    use_container_width=True
)


# ============================================================
# EXPORT CENTER
# ============================================================

st.divider()

st.subheader("Validation Exports")

c1, c2 = st.columns(2)

with c1:

    st.download_button(
        "Download Validation Results",
        validation.to_csv(index=False).encode("utf-8"),
        file_name="model_validation_results.csv",
        mime="text/csv"
    )

with c2:

    st.download_button(
        "Download Classification Report",
        report.to_csv().encode("utf-8"),
        file_name="classification_report.csv",
        mime="text/csv"
    )
