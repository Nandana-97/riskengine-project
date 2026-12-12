
import math


REQUIRED_FIELDS = {
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
}

VALID_TYPES = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
}

NUMERIC_FIELDS = {
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
}


def validate_transaction(transaction):

    missing = REQUIRED_FIELDS - set(transaction.keys())

    if missing:
        raise ValueError(
            f"Missing required fields: {sorted(missing)}"
        )

    if transaction["type"] not in VALID_TYPES:
        raise ValueError("Invalid transaction type")

    for field in NUMERIC_FIELDS:

        value = transaction[field]

        if isinstance(value, bool):
            raise ValueError(f"{field} must be numeric")

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field} must be numeric")

        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite")

        if value < 0:
            raise ValueError(f"{field} cannot be negative")

    if not float(transaction["step"]).is_integer():
        raise ValueError("step must be an integer")

    return True
