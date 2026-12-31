import math

import pandas as pd


RISK_COLUMNS = [
    "risk_score",
    "fraud_probability",
    "fraud_risk_score"
]


def safe_float(value, default=0.0):

    try:
        number = float(value)

        if not math.isfinite(number):
            return default

        return number

    except (TypeError, ValueError):
        return default


def get_risk_score(row):

    for column in RISK_COLUMNS:

        if column in row and pd.notna(row[column]):

            score = safe_float(row[column])

            # Legacy fraud_risk_score may use 0–100

            if column == "fraud_risk_score" and score > 1:
                score = score / 100

            return min(max(score, 0.0), 1.0)

    return None


def investigate_transaction(row):

    findings = []

    amount = safe_float(row.get("amount", 0))

    old_org = safe_float(
        row.get("oldbalanceOrg", 0)
    )

    new_org = safe_float(
        row.get("newbalanceOrig", 0)
    )

    old_dest = safe_float(
        row.get("oldbalanceDest", 0)
    )

    new_dest = safe_float(
        row.get("newbalanceDest", 0)
    )

    transaction_type = str(
        row.get("type", "")
    ).upper()

    risk_score = get_risk_score(row)

    # High transaction value

    if amount >= 200000:

        findings.append(
            "High transaction amount"
        )

    # Sender balance checks

    if amount > old_org:

        findings.append(
            "Amount exceeds sender's previous balance"
        )

    if old_org > 0 and new_org == 0:

        findings.append(
            "Sender account balance reduced to zero"
        )

    # Recipient balance checks

    if (
        transaction_type == "TRANSFER"
        and amount > 0
        and new_dest == old_dest
    ):

        findings.append(
            "Recipient balance did not change"
        )

    # Model-based investigation

    if risk_score is not None and risk_score >= 0.80:

        findings.append(
            "Model assigned a high fraud probability"
        )

    elif risk_score is not None and risk_score >= 0.40:

        findings.append(
            "Model assigned a medium fraud probability"
        )

    if not findings:

        findings.append(
            "No configured warning pattern detected"
        )

    return findings


def investigate_batch(df):

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    result = df.copy()

    if result.empty:

        result["investigation_notes"] = pd.Series(
            index=result.index,
            dtype="object"
        )

        result["investigation_flag_count"] = pd.Series(
            index=result.index,
            dtype="int64"
        )

        return result

    findings = result.apply(
        investigate_transaction,
        axis=1
    )

    result["investigation_notes"] = findings.map(
        lambda items: " | ".join(items)
    )

    result["investigation_flag_count"] = findings.map(
        lambda items: (
            0
            if items == [
                "No configured warning pattern detected"
            ]
            else len(items)
        )
    )

    return result