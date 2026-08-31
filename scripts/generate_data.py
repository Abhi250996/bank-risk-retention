from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "raw" / "customers.csv"


# --------------------------------------------------
# Random generator
# --------------------------------------------------

random = np.random.default_rng(42)


# --------------------------------------------------
# Number of customers
# --------------------------------------------------

n = 5000


# --------------------------------------------------
# Customer features
# --------------------------------------------------

age = random.integers(18, 91, n)

income = (
    random.normal(50000, 20000, n)
    .clip(10000, 90000)
)

tenure_months = random.integers(1, 361, n)

account_balance = (
    random.normal(80000, 50000, n)
    .clip(2000, 500000)
)

monthly_transactions = (
    random.poisson(18, n)
    .clip(1, 30)
)

monthly_spend = (
    random.normal(6500, 2500, n)
    .clip(2000, 30000)
)

complaints = (
    random.poisson(0.5, n)
    .clip(0, 3)
)

credit_card = random.binomial(1, 0.40, n)

loan = random.binomial(1, 0.60, n)

digital_usage = random.binomial(1, 0.80, n)


# --------------------------------------------------
# Churn risk
# --------------------------------------------------

risk_score = (
    1.2
    - 0.015 * tenure_months
    + 0.20 * complaints
    - 0.035 * monthly_transactions
    - 0.60 * digital_usage
    - 0.25 * credit_card
    - 0.15 * loan
    + 0.000004 * (50000 - income).clip(0)
)


# --------------------------------------------------
# Convert risk score into probability
# --------------------------------------------------

probability = 1 / (1 + np.exp(-risk_score))


# --------------------------------------------------
# Generate churn target
# --------------------------------------------------

churn = random.binomial(1, probability)


# --------------------------------------------------
# Create DataFrame
# --------------------------------------------------

df = pd.DataFrame(
    {
        "age": age,
        "income": income.round(2),
        "tenure_months": tenure_months,
        "account_balance": account_balance.round(2),
        "monthly_transactions": monthly_transactions,
        "monthly_spend": monthly_spend.round(2),
        "complaints": complaints,
        "credit_card": credit_card,
        "loan": loan,
        "digital_usage": digital_usage,
        "churn": churn,
    }
)


# --------------------------------------------------
# Save dataset
# --------------------------------------------------

df.to_csv(OUTPUT, index=False)


# --------------------------------------------------
# Basic validation
# --------------------------------------------------

print(f"Created {len(df)} customers")
print(f"Saved to: {OUTPUT}")

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nChurn distribution:")
print(df["churn"].value_counts(normalize=True))

print("\nMinimum values:")
print(df.min(numeric_only=True))

print("\nMaximum values:")
print(df.max(numeric_only=True))