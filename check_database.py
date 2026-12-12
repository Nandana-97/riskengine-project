
from riskengine.predictor import FraudPredictor
from riskengine.database import RiskDatabase

# Initialize prediction engine and database
predictor = FraudPredictor()
database = RiskDatabase()

# Sample transactions
transactions = [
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
    }
]

# Predict and save each transaction
for transaction in transactions:

    result = predictor.predict(transaction).iloc[0]

    transaction_id = database.save_transaction(
        transaction,
        result
    )

    print(
        f"Transaction ID: {transaction_id} | "
        f"Risk Score: {result['risk_score']:.6f} | "
        f"Flagged: {result['is_flagged']}"
    )

print("\nDatabase processing completed!")
