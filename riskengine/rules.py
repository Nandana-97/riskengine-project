
import pandas as pd


def detect_transfer_destination_unchanged(
    df: pd.DataFrame,
) -> pd.Series:
    """
    Flag transfer transactions where the destination
    account balance remains unchanged.

    Returns:
        Boolean Series indicating flagged transactions.
    """
    required_columns = [
        "is_transfer",
        "destination_balance_unchanged",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return (
        (df["is_transfer"] == 1)
        & (df["destination_balance_unchanged"] == 1)
    )
