from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

LOG_PATH = ROOT / "monitoring" / "predictions.csv"


def log_prediction(
    probability,
    prediction,
    risk_level,
):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "churn_probability": probability,
        "churn_prediction": prediction,
        "risk_level": risk_level,
    }

    df = pd.DataFrame([record])

    if LOG_PATH.exists():
        df.to_csv(LOG_PATH, mode="a", header=False, index=False)
    else:
        df.to_csv(LOG_PATH, index=False)