
from riskengine.predictor import FraudPredictor
from riskengine.database import RiskDatabase
from riskengine.input_validator import validate_transaction


class TransactionPipeline:

    def __init__(self):
        self.predictor = FraudPredictor()
        self.database = RiskDatabase()

    def process_transaction(self, transaction):

        # Reject invalid transactions before prediction
        validate_transaction(transaction)

        # Generate prediction
        result = self.predictor.predict(transaction).iloc[0]

        # Store transaction and create alert if flagged
        transaction_id = self.database.save_transaction(
            transaction,
            result
        )

        return {
            "transaction_id": transaction_id,
            "risk_score": float(result["risk_score"]),
            "is_flagged": int(result["is_flagged"]),
            "status": (
                "FRAUD ALERT"
                if result["is_flagged"] == 1
                else "NORMAL"
            )
        }
