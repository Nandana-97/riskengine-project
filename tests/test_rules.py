
import pandas as pd

from riskengine.rules import detect_transfer_destination_unchanged


def test_flags_transfer_with_unchanged_destination():
    df = pd.DataFrame({
        "is_transfer": [1],
        "destination_balance_unchanged": [1],
    })

    result = detect_transfer_destination_unchanged(df)

    assert result.tolist() == [True]


def test_does_not_flag_transfer_with_changed_destination():
    df = pd.DataFrame({
        "is_transfer": [1],
        "destination_balance_unchanged": [0],
    })

    result = detect_transfer_destination_unchanged(df)

    assert result.tolist() == [False]


def test_does_not_flag_cash_out():
    df = pd.DataFrame({
        "is_transfer": [0],
        "destination_balance_unchanged": [1],
    })

    result = detect_transfer_destination_unchanged(df)

    assert result.tolist() == [False]


def test_does_not_flag_payment():
    df = pd.DataFrame({
        "is_transfer": [0],
        "destination_balance_unchanged": [1],
    })

    result = detect_transfer_destination_unchanged(df)

    assert result.tolist() == [False]


def test_multiple_transactions():
    df = pd.DataFrame({
        "is_transfer": [1, 1, 0, 1],
        "destination_balance_unchanged": [1, 0, 1, 1],
    })

    result = detect_transfer_destination_unchanged(df)

    assert result.tolist() == [True, False, False, True]


def test_missing_required_column():
    df = pd.DataFrame({
        "is_transfer": [1],
    })

    try:
        detect_transfer_destination_unchanged(df)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "destination_balance_unchanged" in str(error)
