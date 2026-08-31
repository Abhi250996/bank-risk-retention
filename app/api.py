from fastapi import FastAPI
from pydantic import BaseModel

from app.predict import load_model, predict_churn
from monitoring.prediction_log import log_prediction

app = FastAPI(
    title="Bank Risk Retention API",
    description="Customer churn prediction API",
    version="1.0.0",
)


model = load_model()


class CustomerRequest(BaseModel):
    age: int
    income: float
    tenure_months: int
    account_balance: float
    monthly_transactions: int
    monthly_spend: float
    complaints: int
    credit_card: int
    loan: int
    digital_usage: int


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

@app.post("/predict")
def predict(customer: CustomerRequest):

    prediction, probability, risk_level, retention_action = predict_churn(
        customer.model_dump(),
        model,
    )

    log_prediction(
        probability,
        prediction,
        risk_level,
    )

    return {
        "churn_prediction": prediction,
        "churn_probability": probability,
        "risk_level": risk_level,
        "retention_action": retention_action,
    }