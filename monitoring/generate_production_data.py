from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

TRAINING_DATA = ROOT / "data" / "raw" / "customers.csv"
OUTPUT = ROOT / "monitoring" / "production_data.csv"

rng = np.random.default_rng(123)

training = pd.read_csv(TRAINING_DATA)

n = 500


production = pd.DataFrame({
    "age": rng.normal(53.9, 10, n).clip(18, 90),
    "income": rng.normal(32000, 10000, n).clip(10000, 90000),
    "tenure_months": rng.normal(120, 60, n).clip(1, 360),
    "account_balance": rng.normal(50000, 25000, n).clip(2000, 300000),
    "monthly_transactions": rng.normal(18, 6, n).clip(0, 30),
    "monthly_spend": rng.normal(6500, 2500, n).clip(2000, 30000),
    "complaints": rng.poisson(1.2, n).clip(0, 20),
})


production.to_csv(OUTPUT, index=False)

print("Production data generated.")
print(f"Saved to: {OUTPUT}")
print(f"Rows: {len(production)}")