import pandas as pd

def create_features (df):

    df= df.copy()
    df["balance_to_income"] = (df["account_balance"] / df["income"])

    df["spend_to_income"] = (df["monthly_spend"]/df['income'])

    df["complaints_per_year"] = (df["complaints"] / (df["tenure_months"]/12))

    return df