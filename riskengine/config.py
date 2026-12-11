
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


# Transaction types present in the PaySim dataset
TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]


# Data types used when reading the CSV
DTYPES = {
    "step": "int16",
    "type": pd.CategoricalDtype(categories=TRANSACTION_TYPES),
    "amount": "float64",
    "nameOrig": "string[pyarrow]",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string[pyarrow]",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


@dataclass(frozen=True)
class Config:
    """Stores all the project settings in one place."""

    raw_path: Path = Path("data/raw/paysim.csv")
    db_path: Path = Path("data/riskengine.db")
    chunk_size: int = 500_000
