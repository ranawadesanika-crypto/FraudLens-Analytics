
USE fraudlens_db;

-- 1. Overall fraud statistics
SELECT
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS total_fraud_transactions,
    ROUND(SUM(isFraud) * 100.0 / COUNT(*), 4) AS fraud_percentage,
    SUM(amount) AS total_transaction_amount
FROM transactions;

-- 2. Fraud by transaction type
SELECT
    type,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_transactions,
    ROUND(AVG(isFraud) * 100, 2) AS fraud_rate
FROM transactions
GROUP BY type
ORDER BY fraud_transactions DESC;

-- 3. Top fraud transaction amounts
SELECT step, type, amount, nameOrig, nameDest
FROM transactions
WHERE isFraud = 1
ORDER BY amount DESC
LIMIT 100;

-- 4. Fraud by transaction step
SELECT
    step,
    COUNT(*) AS total_transactions,
    SUM(isFraud) AS fraud_transactions,
    ROUND(AVG(isFraud) * 100, 2) AS fraud_rate
FROM transactions
GROUP BY step
ORDER BY step;

-- 5. Average transaction amount by type
SELECT
    type,
    ROUND(AVG(amount), 2) AS average_amount,
    ROUND(MAX(amount), 2) AS maximum_amount
FROM transactions
GROUP BY type;

-- 6. Highest risk model predictions
SELECT *
FROM fraud_detection_results
WHERE fraud_risk_score >= 70
ORDER BY fraud_risk_score DESC
LIMIT 100;

-- 7. Alert priority summary
SELECT alert_priority, COUNT(*) AS total_alerts
FROM fraud_alerts
GROUP BY alert_priority;

-- 8. Investigation queue summary
SELECT investigation_status, COUNT(*) AS total_cases
FROM investigation_queue
GROUP BY investigation_status;

-- 9. Customer behaviour summary
SELECT risk_category, COUNT(*) AS total_customers
FROM customer_behaviour
GROUP BY risk_category;

-- 10. Recipient risk summary
SELECT
    risk_category,
    COUNT(*) AS total_recipients,
    SUM(fraud_transactions) AS fraud_transactions
FROM recipient_risk
GROUP BY risk_category;

-- 11. Transaction anomaly summary
SELECT
    COUNT(*) AS unusual_transactions,
    ROUND(AVG(amount), 2) AS average_unusual_amount,
    MAX(amount) AS maximum_unusual_amount
FROM transaction_anomalies;

-- 12. Fraud trend analysis
SELECT
    step,
    total_transactions,
    fraud_transactions,
    fraud_rate_percent
FROM fraud_trends
ORDER BY step;
