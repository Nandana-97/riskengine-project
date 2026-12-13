
import pytest
import api

from fastapi.testclient import TestClient
from riskengine.pipeline import TransactionPipeline
from riskengine.database import RiskDatabase
from riskengine.predictor import FraudPredictor


VALID_FRAUD_TRANSACTION = {
    "step": 500,
    "type": "TRANSFER",
    "amount": 500000,
    "oldbalanceOrg": 500000,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0
}

VALID_NORMAL_TRANSACTION = {
    "step": 500,
    "type": "PAYMENT",
    "amount": 500,
    "oldbalanceOrg": 10000,
    "newbalanceOrig": 9500,
    "oldbalanceDest": 2000,
    "newbalanceDest": 2500
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    pipeline = TransactionPipeline.__new__(TransactionPipeline)
    pipeline.predictor = FraudPredictor()
    pipeline.database = RiskDatabase(
        db_path=tmp_path / "test_api.db"
    )

    monkeypatch.setattr(api, "pipeline", pipeline)

    return TestClient(api.app)


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_api_detects_fraud(client):
    response = client.post(
        "/predict",
        json=VALID_FRAUD_TRANSACTION
    )

    assert response.status_code == 200

    result = response.json()

    assert result["transaction_id"] == 1
    assert result["is_flagged"] == 1
    assert result["status"] == "FRAUD ALERT"


def test_api_detects_normal_transaction(client):
    response = client.post(
        "/predict",
        json=VALID_NORMAL_TRANSACTION
    )

    assert response.status_code == 200

    result = response.json()

    assert result["transaction_id"] == 1
    assert result["is_flagged"] == 0
    assert result["status"] == "NORMAL"


def test_api_rejects_negative_amount(client):
    transaction = VALID_FRAUD_TRANSACTION.copy()
    transaction["amount"] = -500

    response = client.post(
        "/predict",
        json=transaction
    )

    assert response.status_code == 422
