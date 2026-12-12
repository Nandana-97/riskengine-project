
import pytest

from riskengine.input_validator import validate_transaction


VALID_TRANSACTION = {
    "step": 500,
    "type": "TRANSFER",
    "amount": 500000,
    "oldbalanceOrg": 500000,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0
}


def test_valid_transaction():
    assert validate_transaction(VALID_TRANSACTION) is True


def test_missing_field():
    transaction = VALID_TRANSACTION.copy()
    del transaction["amount"]

    with pytest.raises(ValueError, match="Missing required fields"):
        validate_transaction(transaction)


def test_negative_amount():
    transaction = VALID_TRANSACTION.copy()
    transaction["amount"] = -500

    with pytest.raises(ValueError, match="cannot be negative"):
        validate_transaction(transaction)


def test_invalid_transaction_type():
    transaction = VALID_TRANSACTION.copy()
    transaction["type"] = "INVALID"

    with pytest.raises(ValueError, match="Invalid transaction type"):
        validate_transaction(transaction)


def test_non_numeric_amount():
    transaction = VALID_TRANSACTION.copy()
    transaction["amount"] = "abc"

    with pytest.raises(ValueError, match="must be numeric"):
        validate_transaction(transaction)


def test_infinite_amount():
    transaction = VALID_TRANSACTION.copy()
    transaction["amount"] = float("inf")

    with pytest.raises(ValueError, match="must be finite"):
        validate_transaction(transaction)


def test_fractional_step():
    transaction = VALID_TRANSACTION.copy()
    transaction["step"] = 10.5

    with pytest.raises(ValueError, match="step must be an integer"):
        validate_transaction(transaction)
