# Bank Risk & Retention Platform

An end-to-end Machine Learning application that predicts customer churn, assigns a risk level, and recommends a retention action.

## Project Overview

This project simulates a banking customer-retention system.

The system takes customer information such as income, tenure, transactions, complaints, credit-card usage, loan status, and digital usage.

It then:

1. Generates customer data
2. Creates engineered features
3. Trains a Logistic Regression model
4. Evaluates model performance
5. Applies a business-focused prediction threshold
6. Serves predictions through a FastAPI API
7. Provides a churn risk level and retention action
8. Runs inside a Docker container
9. Includes automated API tests

## Architecture

```text
Customer Data
      |
      v
Data Generation
      |
      v
Feature Engineering
      |
      v
Feature Store
      |
      v
Model Training
      |
      v
Logistic Regression
      |
      v
Model Evaluation
      |
      v
Saved Model
      |
      v
FastAPI
      |
      v
Churn Prediction
      |
      +------------------+
      |                  |
      v                  v
Risk Level        Retention Action
```

## Project Structure

```text
bank_risk_retention/
|
├── app/
│   ├── api.py
│   ├── features.py
│   ├── model.py
│   ├── predict.py
│   └── __init__.py
|
├── config/
│   └── settings.py
|
├── data/
│   ├── customer_data.csv
│   ├── raw/
│   │   └── customers.csv
│   └── feature_store/
│       ├── customer_features.csv
│       └── metadata.json
|
├── models/
│   └── model.joblib
|
├── scripts/
│   ├── generate_data.py
│   ├── build_features.py
│   ├── train.py
│   ├── predict.py
│   └── __init__.py
|
├── tests/
│   ├── test_api.py
│   └── __init__.py
|
├── requirements.txt
├── Dockerfile
└── .gitignore
```

## Machine Learning

### Target

The target variable is:

```text
churn
```

where:

* `0` = customer is not expected to churn
* `1` = customer is expected to churn

### Features

The model uses customer-level information including:

* Age
* Income
* Tenure
* Account balance
* Monthly transactions
* Monthly spend
* Complaints
* Credit card usage
* Loan status
* Digital usage

### Engineered Features

Additional features are created from the available customer data:

* `balance_to_income`
* `spend_to_income`
* `complaints_per_year`

These features provide additional behavioral and financial signals to the model.

## Model

The project uses:

```text
StandardScaler
        +
LogisticRegression
```

The model is implemented as a Scikit-learn Pipeline so that feature scaling and prediction remain part of the same inference workflow.

## Model Evaluation

The model was evaluated using:

* Accuracy
* Precision
* Recall
* ROC-AUC
* Confusion Matrix
* F1 score at different prediction thresholds

Observed evaluation:

```text
Accuracy : 0.8680
Precision: 0.5833
Recall   : 0.1029
ROC-AUC  : 0.8318
```

Because customer churn detection is a retention problem, threshold selection was also evaluated.

At a threshold of `0.30`:

```text
Precision: 0.4610
Recall   : 0.5221
F1       : 0.4897
```

The application therefore uses a business-oriented threshold of `0.30` instead of relying only on the default `0.50` classification threshold.

## API

The application is served using FastAPI.

### Health Check

```text
GET /health
```

Expected response:

```json
{
  "status": "healthy"
}
```

### Churn Prediction

```text
POST /predict
```

Example request:

```json
{
  "age": 35,
  "income": 40000,
  "tenure_months": 24,
  "account_balance": 30000,
  "monthly_transactions": 10,
  "monthly_spend": 9000,
  "complaints": 2,
  "credit_card": 0,
  "loan": 1,
  "digital_usage": 0
}
```

Example response:

```json
{
  "churn_prediction": 1,
  "churn_probability": 0.632055178506605,
  "risk_level": "MEDIUM",
  "retention_action": "Send personalized retention offer"
}
```

## Risk-Based Business Decision

The ML prediction is converted into a business-oriented result.

```text
Churn Probability
        |
        v
Risk Level
        |
        v
Retention Action
```

This makes the model output more useful to a banking retention team because the system does not stop at predicting churn; it also provides an actionable retention recommendation.

## Docker

The application is containerized using Docker.

Build the image:

```bash
docker build -t bank-risk-retention .
```

Run the container:

```bash
docker run -p 8000:8000 bank-risk-retention
```

The API is then available on:

```text
http://localhost:8000
```

Swagger documentation:

```text
http://localhost:8000/docs
```

## Testing

Automated API tests are implemented using Pytest and FastAPI's test client.

Run:

```bash
pytest
```

Current test result:

```text
2 passed
```

The tests verify:

* Health endpoint
* Prediction endpoint
* Response structure
* Churn prediction value
* Churn probability range

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Generate the customer dataset:

```bash
python -m scripts.generate_data
```

Build engineered features:

```bash
python -m scripts.build_features
```

Train the model:

```bash
python -m scripts.train
```

Run the API:

```bash
uvicorn app.api:app --reload
```

Open Swagger:

```text
http://127.0.0.1:8000/docs
```

## Key Learning Outcomes

This project demonstrates an end-to-end ML engineering workflow:

* Data generation
* Feature engineering
* Feature-store style organization
* Supervised learning
* Model evaluation
* Classification threshold tuning
* Model serialization
* FastAPI inference service
* Business decision logic
* Automated API testing
* Docker containerization

## Future Improvements

Possible future improvements include:

* Experiment tracking
* Model versioning
* Feature drift monitoring
* Prediction logging
* Model performance monitoring
* CI/CD pipeline
* Cloud deployment
* More advanced models such as XGBoost
* Hyperparameter optimization
* Customer-level retention campaigns

## Monitoring

The project includes a basic production monitoring workflow.

### Prediction Logging

Every prediction generated by the prediction service can be logged with:

* Timestamp
* Churn probability
* Churn prediction
* Risk level

Logs are stored in:

```text
monitoring/predictions.csv
```

### Prediction Metrics

The monitoring module calculates:

* Total predictions
* Average churn probability
* Predicted churn rate
* Risk-level distribution

Run:

```bash
python -m monitoring.metrics
```

### Data Drift Detection

The project compares training-data feature means with production-like data.

A feature is flagged when its mean changes by 20% or more.

Example observed drift:

```text
income              35.44%   DRIFT
tenure_months       32.42%   DRIFT
account_balance     38.27%   DRIFT
```

Features with smaller changes were not flagged.

Run:

```bash
python -m monitoring.drift
```

### Production Data Simulation

Production-like data can be generated for monitoring experiments:

```bash
python -m monitoring.generate_production_data
```

Prediction simulation:

```bash
python -m monitoring.simulate_predictions
```

This provides a simple foundation for production ML monitoring and can later be extended with statistical drift detection, model performance monitoring, alerting, and dashboards.
