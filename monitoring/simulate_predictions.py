from pathlib import Path

import pandas as pd
import joblib

from app.predict import predict_churn
from monitoring.prediction_log import log_prediction


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "customers.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"


df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

customers = df.drop(columns=["churn"]).head(100)


for _, customer in customers.iterrows():

    prediction, probability, risk_level, retention_action = predict_churn(
        customer.to_dict(),
        model,
    )

    log_prediction(
        probability,
        prediction,
        risk_level,
    )


print("Simulation completed.")
print(f"Predictions generated: {len(customers)}")