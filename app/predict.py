from pathlib import Path

import joblib
import pandas as pd

from config.settings import CHURN_THRESHOLD
from app.features import create_features


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "model.joblib"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_churn(customer_data, model):

    df = pd.DataFrame([customer_data])

    df = create_features(df)

    probability = model.predict_proba(df)[0, 1]

    prediction = int(probability >= CHURN_THRESHOLD)

    risk_level = get_risk_level(probability)

    retention_action = get_retention_action(risk_level)

    return prediction, probability, risk_level, retention_action

def get_risk_level(probability):

    if probability >= 0.70:
        return "HIGH"

    if probability >= 0.30:
        return "MEDIUM"

    return "LOW"

def get_retention_action(risk_level):

    if risk_level == "HIGH":
        return "Immediate retention call"

    if risk_level == "MEDIUM":
        return "Send personalized retention offer"

    return "Continue normal engagement"