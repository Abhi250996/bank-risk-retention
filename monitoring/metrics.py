from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

LOG_PATH = ROOT / "monitoring" / "predictions.csv"


def calculate_metrics():

    df = pd.read_csv(LOG_PATH)

    total_predictions = len(df)

    average_probability = df["churn_probability"].mean()

    churn_rate = df["churn_prediction"].mean()

    risk_distribution = (
        df["risk_level"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    return {
        "total_predictions": total_predictions,
        "average_churn_probability": round(average_probability, 4),
        "predicted_churn_rate": round(churn_rate, 4),
        "risk_distribution": risk_distribution.to_dict(),
    }


if __name__ == "__main__":

    metrics = calculate_metrics()

    print("Prediction Monitoring")
    print("---------------------")

    print(
        f"Total predictions: "
        f"{metrics['total_predictions']}"
    )

    print(
        f"Average churn probability: "
        f"{metrics['average_churn_probability']}"
    )

    print(
        f"Predicted churn rate: "
        f"{metrics['predicted_churn_rate']}"
    )

    print("Risk distribution:")

    for risk, percentage in metrics["risk_distribution"].items():
        print(f"{risk}: {percentage}%")