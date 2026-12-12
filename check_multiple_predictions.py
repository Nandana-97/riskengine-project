
from riskengine.predictor import FraudPredictor
import pandas as pd

predictor = FraudPredictor()

transactions = pd.DataFrame([
    {
        "step": 500,
        "type": "TRANSFER",
        "amount": 500000,
        "oldbalanceOrg": 500000,
        "newbalanceOrig": 0,
        "oldbalanceDest": 0,
        "newbalanceDest": 0
    },
    {
        "step": 300,
        "type": "PAYMENT",
        "amount": 500,
        "oldbalanceOrg": 10000,
        "newbalanceOrig": 9500,
        "oldbalanceDest": 20000,
        "newbalanceDest": 20500
    },
    {
        "step": 400,
        "type": "CASH_OUT",
        "amount": 2000,
        "oldbalanceOrg": 10000,
        "newbalanceOrig": 8000,
        "oldbalanceDest": 5000,
        "newbalanceDest": 7000
    }
])

results = predictor.predict(transactions)

print(results[[
    "type", "amount", "risk_score", "is_flagged"
]].to_string(index=False))
