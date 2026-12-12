import pandas as pd

from riskengine.features import create_balance_features
from riskengine.features import create_transaction_type_features
from riskengine.features import create_all_features


def test_balance_features():
    df = pd.DataFrame({
        "amount": [4000.0],
        "oldbalanceOrg": [10000.0],
        "newbalanceOrig": [6000.0],
        "oldbalanceDest": [2000.0],
        "newbalanceDest": [6000.0],
    })

    result = create_balance_features(df)

    assert result.loc[0, "balance_difference"] == 4000.0
    assert result.loc[0, "balance_error"] == 0.0
    assert result.loc[0, "balance_error_dest"] == 0.0


def test_original_dataframe_is_not_modified():
    df = pd.DataFrame({
        "amount": [4000.0],
        "oldbalanceOrg": [10000.0],
        "newbalanceOrig": [6000.0],
        "oldbalanceDest": [2000.0],
        "newbalanceDest": [6000.0],
    })

    original_columns = list(df.columns)

    result = create_balance_features(df)

    assert list(df.columns) == original_columns
    assert "balance_difference" in result.columns

def test_sender_balance_unchanged():
    df = pd.DataFrame({
        "amount": [4000.0, 2000.0],
        "oldbalanceOrg": [10000.0, 5000.0],
        "newbalanceOrig": [10000.0, 3000.0],
        "oldbalanceDest": [0.0, 0.0],
        "newbalanceDest": [0.0, 0.0],
    })

    result = create_balance_features(df)

    assert result.loc[0, "sender_balance_unchanged"] == 1
    assert result.loc[1, "sender_balance_unchanged"] == 0

def test_transaction_type_features():
    df = pd.DataFrame({
        "type": ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN"]
    })

    result = create_transaction_type_features(df)

    assert result["is_transfer"].tolist() == [1, 0, 0, 0]
    assert result["is_cash_out"].tolist() == [0, 1, 0, 0]

def test_destination_balance_unchanged():
    df = pd.DataFrame({
        "step": [1, 2, 3],
        "type": ["TRANSFER", "CASH_OUT", "PAYMENT"],
        "amount": [4000.0, 2000.0, 500.0],
        "oldbalanceOrg": [10000.0, 5000.0, 1000.0],
        "newbalanceOrig": [6000.0, 3000.0, 500.0],
        "oldbalanceDest": [2000.0, 1000.0, 100.0],
        "newbalanceDest": [2000.0, 3000.0, 600.0],
    })

    result = create_all_features(df)

    assert result["destination_balance_unchanged"].tolist() == [1, 0, 0]

def test_create_all_features():
    df = pd.DataFrame({
        "step": [1, 25, 48],
        "type": ["TRANSFER", "CASH_OUT", "PAYMENT"],
        "amount": [4000.0, 2000.0, 500.0],
        "oldbalanceOrg": [10000.0, 5000.0, 1000.0],
        "newbalanceOrig": [6000.0, 3000.0, 500.0],
        "oldbalanceDest": [2000.0, 0.0, 100.0],
        "newbalanceDest": [6000.0, 2000.0, 600.0],
    })

    result = create_all_features(df)

    expected_features = [
        "balance_difference",
        "balance_error",
        "balance_error_dest",
        "sender_balance_unchanged",
        "destination_balance_unchanged",
        "is_transfer",
        "is_cash_out",
        "hour_of_day",
    ]

    for feature in expected_features:
        assert feature in result.columns

    assert result.shape == (3, 15)