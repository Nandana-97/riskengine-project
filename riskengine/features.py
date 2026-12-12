import pandas as pd


def create_balance_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create balance-related features for fraud detection.
    """

    df = df.copy()

    # How much money left the sender's account
    df["balance_difference"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    # Difference between transaction amount and sender balance decrease
    df["balance_error"] = (
        df["amount"] - df["balance_difference"]
    )

    # Difference between recipient's balance increase and transaction amount
    df["balance_error_dest"] = (
        df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
    )

    # Check whether sender balance remained unchanged
    df["sender_balance_unchanged"] = (
        df["balance_difference"] == 0
    ).astype("int8")

    df["destination_balance_unchanged"] = (
    df["oldbalanceDest"] == df["newbalanceDest"]
    ).astype("int8")

    return df

def create_transaction_type_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features based on transaction type.
    """

    df = df.copy()

    # Identify high-risk transaction categories for further investigation
    df["is_transfer"] = (df["type"] == "TRANSFER").astype("int8")
    df["is_cash_out"] = (df["type"] == "CASH_OUT").astype("int8")

    return df


def create_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering functions.
    """

    df = create_balance_features(df)
    df = create_transaction_type_features(df)
    df = create_time_features(df)

    return df

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-based transaction features.
    """

    df = df.copy()

    # Convert simulation step into hour of day (0–23)
    df["hour_of_day"] = df["step"] % 24

    return df