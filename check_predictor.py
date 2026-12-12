
from riskengine.predictor import FraudPredictor

# Load our saved fraud detection model
predictor = FraudPredictor()

# Create a sample transaction
transaction = {
    "step": 500,
    "type": "TRANSFER",
    "amount": 500000.0,
    "oldbalanceOrg": 500000.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
}

# Predict transaction risk
result = predictor.predict(transaction)

print("\n===== TRANSACTION RISK RESULT =====")
print(result[["risk_score", "is_flagged"]].to_string(index=False))
print("===================================")
