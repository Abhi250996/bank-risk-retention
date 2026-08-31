from pathlib import Path

import joblib
import pandas as pd

from app.model import (
    train_model,
    evaluate_model,
    evaluate_thresholds,
)


ROOT = Path(__file__).resolve().parent.parent

FEATURE_DATA = (
    ROOT / "data" / "feature_store" / "customer_features.csv"
)

MODEL_PATH = ROOT / "models" / "model.joblib"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(FEATURE_DATA)


model, X_train, X_test, y_train, y_test = train_model(df)


print("Model training completed.")

print("\nTraining data shape:")
print(X_train.shape)

print("\nTesting data shape:")
print(X_test.shape)

print("\nModel:")
print(model)


metrics = evaluate_model(model, X_test, y_test)

print("\nModel Evaluation:")
print(f"Accuracy : {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall   : {metrics['recall']:.4f}")
print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

print("\nConfusion Matrix:")
print(metrics["confusion_matrix"])


print("\nThreshold Evaluation:")
evaluate_thresholds(model, X_test, y_test)


joblib.dump(model, MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")