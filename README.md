# FraudLens Analytics

An end-to-end fraud detection, risk analysis, and investigation platform combining machine learning, Streamlit, SQL, and Power BI.

## Project Objective

Detect suspicious financial transactions, prioritize high-risk cases, manage fraud alerts, and support investigation workflows.

## Core Features

- Executive fraud analytics dashboard
- Individual transaction screening
- Batch transaction screening
- Machine learning-based fraud prediction
- Risk scoring and classification
- Fraud alert management
- Prediction history
- Data quality analysis
- Transaction risk simulation
- Transaction forensic analysis
- Model validation
- Fraud intelligence
- Report export
- System health monitoring
- Model monitoring
- Alert audit trail
- Investigation notes

## Technology Stack

- Python
- Streamlit
- Pandas
- Scikit-learn
- MySQL
- SQLite
- Power BI

## Machine Learning

The system uses engineered transaction features and a trained classification model to estimate fraud risk.

| Risk Score | Classification |
|---|---|
| >= 0.80 | High Risk |
| 0.40 to below 0.80 | Medium Risk |
| Below 0.40 | Low Risk |

These are project-defined thresholds, not universal industry standards.

## Data

The project uses the PaySim synthetic financial transaction dataset. Synthetic data supports experimentation but does not establish real-world fraud detection performance.

## Installation

```bash
pip install -r requirements.txt
```

## Launch Application

```bash
streamlit run app.py
```

## Project Status

Development and integration in progress. Features require final end-to-end testing.

## Future Improvements

- Real-time transaction integration
- Explainable AI
- Automated fraud notifications
- Role-based authentication
- Cloud deployment
- Real-world data validation


## Application Screenshots

### Executive Dashboard
![Executive Dashboard](docs/screenshots/dashboard.png)

### Live Transaction Screening
![Live Screening](docs/screenshots/screening.png)

### Fraud Alert Management
![Alert Management](docs/screenshots/alerts.png)
