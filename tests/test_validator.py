import pandas as pd
from riskengine.validator import DataValidator
from riskengine.validator import validate_required_columns
from riskengine.validator import validate_numeric_columns
from riskengine.validator import validate_finite_values

def create_valid_dataset():
    return pd.DataFrame({
        "step": [1, 2],
        "type": ["PAYMENT", "TRANSFER"],
        "amount": [500, 1000],
        "nameOrig": ["C123", "C456"],
        "oldbalanceOrg": [1000.0, 2000.0],
        "newbalanceOrig": [500.0, 1000.0],
        "nameDest": ["M123", "M456"],
        "oldbalanceDest": [0.0, 0.0],
        "newbalanceDest": [500.0, 1000.0],
        "isFraud": [0, 0],
        "isFlaggedFraud": [0, 0],
    })


def test_valid_dataset():
    df = create_valid_dataset()

    validator = DataValidator()
    report = validator.validate(df)

    assert report["overall_valid"] is True
    assert report["failed_checks"] == []


def test_negative_amount():
    df = create_valid_dataset()
    df.loc[0, "amount"] = -100

    validator = DataValidator()
    report = validator.validate(df)

    assert report["valid_amounts"] is False
    assert report["overall_valid"] is False


def test_invalid_transaction_type():
    df = create_valid_dataset()
    df.loc[0, "type"] = "UNKNOWN"

    validator = DataValidator()
    report = validator.validate(df)

    assert report["valid_transaction_types"] is False
    assert report["overall_valid"] is False


def test_missing_values():
    df = create_valid_dataset()
    df.loc[0, "amount"] = None

    validator = DataValidator()
    report = validator.validate(df)

    assert report["no_missing_values"] is False
    assert report["overall_valid"] is False


def test_duplicate_records():
    df = create_valid_dataset()
    df.loc[1] = df.loc[0]

    validator = DataValidator()
    report = validator.validate(df)

    assert report["no_duplicates"] is False
    assert report["overall_valid"] is False

def test_empty_dataset():
    df = create_valid_dataset().iloc[0:0]

    validator = DataValidator()
    report = validator.validate(df)

    assert report["non_empty_dataset"] is False
    assert report["overall_valid"] is False



def test_missing_required_columns():
    df = pd.DataFrame({
        "amount": [500, 1000],
        "type": ["PAYMENT", "TRANSFER"],
    })

    result = validate_required_columns(df)

    assert result is False

def test_validator_handles_missing_columns():
    df = pd.DataFrame({
        "amount": [500, 1000],
        "type": ["PAYMENT", "TRANSFER"],
    })

    validator = DataValidator()
    report = validator.validate(df)

    assert report["valid_required_columns"] is False
    assert "nameOrig" in report["missing_columns"]
    assert report["overall_valid"] is False


def test_valid_numeric_columns():
    df = create_valid_dataset()

    result = validate_numeric_columns(df)

    assert result is True

def test_invalid_numeric_columns():
    df = create_valid_dataset()

    df["amount"] = df["amount"].astype(str)

    result = validate_numeric_columns(df)

    assert result is False


def test_finite_numeric_values():
    df = create_valid_dataset()

    result = validate_finite_values(df)

    assert result is True

def test_infinite_numeric_values():
    df = create_valid_dataset()

    df["amount"] = df["amount"].astype(float)
    df.loc[0, "amount"] = float("inf")

    result = validate_finite_values(df)

    assert result is False

def test_text_in_numeric_column():
    df = create_valid_dataset()
    df["amount"] = df["amount"].astype(object)
    df.loc[0, "amount"] = "unknown"

    result = validate_finite_values(df)

    assert result is False