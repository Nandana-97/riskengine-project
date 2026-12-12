import pandas as pd
import numpy as np
from riskengine.config import TRANSACTION_TYPES, DTYPES


def validate_amounts(df: pd.DataFrame) -> bool:
    """
    Check whether transaction amounts are non-negative.
    """

    return bool(
        df["amount"].notna().all()
        and (df["amount"] >= 0).all()
    )

def validate_missing_values(df: pd.DataFrame) -> bool:
    """
    Check whether the dataset contains missing values.
    """

    if df.isnull().any().any():
        return False

    return True

def validate_duplicates(df: pd.DataFrame) -> bool:
    """
    Check whether the dataset contains duplicate rows.
    """

    if df.duplicated().any():
        return False

    return True

def validate_transaction_types(df: pd.DataFrame) -> bool:
    """Check whether all transaction types are valid."""
    return bool(df["type"].isin(TRANSACTION_TYPES).all())




class DataValidator:
    """
    Runs all transaction data validation checks.
    """

    def validate(self, df: pd.DataFrame) -> dict:

        if not validate_required_columns(df):
            required_columns = set(DTYPES.keys())
            actual_columns = set(df.columns)

            missing_columns = sorted(required_columns - actual_columns)

            return {
                "valid_required_columns": False,
                "missing_columns": missing_columns,
                "overall_valid": False,
            }

        results = {
            "valid_required_columns": True,
            "valid_amounts": validate_amounts(df),
            "no_missing_values": validate_missing_values(df),
            "no_duplicates": validate_duplicates(df),
            "valid_transaction_types": validate_transaction_types(df),
            "non_empty_dataset": validate_non_empty(df),
            "valid_numeric_columns": validate_numeric_columns(df),
            "finite_numeric_values": validate_finite_values(df),
        }

        failed_checks = [
            check
            for check, passed in results.items()
            if not passed
        ]

        results["failed_checks"] = failed_checks
        results["overall_valid"] = len(failed_checks) == 0

        return results

    
def validate_non_empty(df: pd.DataFrame) -> bool:
    """Check whether the dataset contains at least one row."""
    return bool(not df.empty)


def validate_required_columns(df: pd.DataFrame) -> bool:
    """Check whether all required PaySim columns are present."""

    required_columns = set(DTYPES.keys())
    actual_columns = set(df.columns)

    missing_columns = required_columns - actual_columns

    return len(missing_columns) == 0



def validate_numeric_columns(df: pd.DataFrame) -> bool:
    """Check whether all required numeric columns have numeric data types."""

    numeric_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
        "isFlaggedFraud",
    ]

    return all(
        pd.api.types.is_numeric_dtype(df[column])
        for column in numeric_columns
    )


def validate_finite_values(df: pd.DataFrame) -> bool:
    """Check whether numeric columns contain only finite values."""

    numeric_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
        "isFlaggedFraud",
    ]

    try:
        values = df[numeric_columns].to_numpy(dtype=float)
        return bool(np.isfinite(values).all())

    except (TypeError, ValueError):
        return False