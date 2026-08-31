from pathlib import Path

import pandas as pd

from app.features import create_features


ROOT = Path(__file__).resolve().parent.parent

RAW_DATA = ROOT / "data" / "raw" / "customers.csv"
FEATURE_DATA = ROOT / "data" / "feature_store" / "customer_features.csv"


df = pd.read_csv(RAW_DATA)

df = create_features(df)

df.to_csv(FEATURE_DATA, index=False)

print(f"Features created for {len(df)} customers")
print(f"Saved to: {FEATURE_DATA}")
print("\nFeature columns:")
print(df.columns.tolist())
print("\nEngineered features:")
print(
    df[
        [
            "balance_to_income",
            "spend_to_income",
            "complaints_per_year",
        ]
    ].head()
)