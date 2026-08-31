from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

TRAINING_DATA = ROOT / "data" / "raw" / "customers.csv"
PRODUCTION_DATA = ROOT / "monitoring" / "production_data.csv"


NUMERIC_COLUMNS = [
    "age",
    "income",
    "tenure_months",
    "account_balance",
    "monthly_transactions",
    "monthly_spend",
    "complaints",
]


def check_drift():

    training = pd.read_csv(TRAINING_DATA)
    production = pd.read_csv(PRODUCTION_DATA)

    results = []

    for column in NUMERIC_COLUMNS:

        training_mean = training[column].mean()
        production_mean = production[column].mean()

        drift_percentage = (
            abs(production_mean - training_mean)
            / training_mean
        ) * 100

        drift_detected = drift_percentage >= 20

        results.append({
            "feature": column,
            "training_mean": round(training_mean, 2),
            "production_mean": round(production_mean, 2),
            "drift_percentage": round(drift_percentage, 2),
            "drift_detected": drift_detected,
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

    result = check_drift()

    print("Data Drift Report")
    print("-----------------")

    print(result.to_string(index=False))