from app.predict import predict_churn


customer = {
    "age": 35,
    "income": 40000,
    "tenure_months": 24,
    "account_balance": 30000,
    "monthly_transactions": 10,
    "monthly_spend": 9000,
    "complaints": 2,
    "credit_card": 0,
    "loan": 1,
    "digital_usage": 0,
}


prediction, probability = predict_churn(customer)


print("Churn Prediction:")
print(f"Prediction: {prediction}")
print(f"Churn Probability: {probability:.2%}")

if prediction == 1:
    print("Result: Customer is at risk of churn.")
else:
    print("Result: Customer is likely to stay.")