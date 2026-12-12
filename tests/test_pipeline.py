
import pytest

from riskengine.pipeline import TransactionPipeline
from riskengine.database import RiskDatabase
from riskengine.predictor import FraudPredictor


VALID_TRANSACTION = {
    "step": 500,
    "type": "TRANSFER",
    "amount": 500000,
    "oldbalanceOrg": 500000,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0
}


def create_test_pipeline(tmp_path):
    pipeline = TransactionPipeline.__new__(TransactionPipeline)
    pipeline.predictor = FraudPredictor()
    pipeline.database = RiskDatabase(
        db_path=tmp_path / "test_riskengine.db"
    )
    return pipeline


def test_pipeline_processes_valid_transaction(tmp_path):
    pipeline = create_test_pipeline(tmp_path)

    result = pipeline.process_transaction(VALID_TRANSACTION)

    assert result["transaction_id"] == 1
    assert result["is_flagged"] == 1
    assert result["status"] == "FRAUD ALERT"


def test_pipeline_rejects_negative_amount(tmp_path):
    pipeline = create_test_pipeline(tmp_path)

    transaction = VALID_TRANSACTION.copy()
    transaction["amount"] = -500

    with pytest.raises(ValueError):
        pipeline.process_transaction(transaction)

    with pipeline.database.get_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM transactions"
        ).fetchone()[0]

    assert count == 0


def test_pipeline_rejects_missing_field(tmp_path):
    pipeline = create_test_pipeline(tmp_path)

    transaction = VALID_TRANSACTION.copy()
    del transaction["amount"]

    with pytest.raises(ValueError):
        pipeline.process_transaction(transaction)
