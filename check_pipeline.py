
from riskengine.pipeline import TransactionPipeline

# Initialize the complete pipeline
pipeline = TransactionPipeline()

# Sample incoming transactions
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

# Process transactions automatically
for transaction in transactions:

    result = pipeline.process_transaction(transaction)

    print("\nTransaction processed")
    print("Transaction ID:", result["transaction_id"])
    print("Risk Score:", round(result["risk_score"], 6))
    print("Status:", result["status"])

print("\nPipeline execution completed!")
