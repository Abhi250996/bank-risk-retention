from fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy"
    }


def test_predict():
    customer = {
        "age": 35,
        "income": 40000,
        "tenure_months": 24,
        "account_balance": 30000,
        "monthly_transactions": 10,
        "monthly_spend": 9000,
        "complaints": 2,
        "credit_card": 0,
        "loan": 1,
        "digital_usage": 0,
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    result = response.json()

    assert "churn_prediction" in result
    assert "churn_probability" in result
    assert "risk_level" in result
    assert "retention_action" in result

    assert result["churn_prediction"] in [0, 1]
    assert 0 <= result["churn_probability"] <= 1