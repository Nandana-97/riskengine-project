
from riskengine.database import RiskDatabase


def test_save_and_retrieve_transaction(tmp_path):
    db = RiskDatabase(tmp_path / "test.db")

    transaction = {
        "step": 500,
        "type": "TRANSFER",
        "amount": 500000
    }

    prediction = {
        "risk_score": 0.99,
        "is_flagged": 1
    }

    transaction_id = db.save_transaction(
        transaction, prediction
    )

    records = db.get_all_transactions()

    assert transaction_id == 1
    assert len(records) == 1
    assert records[0]["transaction_type"] == "TRANSFER"


def test_fraud_alert_retrieval(tmp_path):
    db = RiskDatabase(tmp_path / "test.db")

    transaction = {
        "step": 300,
        "type": "PAYMENT",
        "amount": 500
    }

    prediction = {
        "risk_score": 0.01,
        "is_flagged": 0
    }

    db.save_transaction(transaction, prediction)

    transaction["type"] = "TRANSFER"
    prediction["risk_score"] = 0.99
    prediction["is_flagged"] = 1

    db.save_transaction(transaction, prediction)

    alerts = db.get_fraud_alerts()

    assert len(alerts) == 1
    assert alerts[0]["transaction_type"] == "TRANSFER"


def test_database_summary(tmp_path):
    db = RiskDatabase(tmp_path / "test.db")

    assert db.get_summary() == {
        "total_transactions": 0,
        "flagged_transactions": 0,
        "average_risk_score": 0.0
    }
