
import pandas as pd
import pytest

from riskengine.config import Config
from riskengine.loader import DataLoader


def create_sample_csv(file_path):
    """Create a small PaySim-like CSV for testing."""
    data = pd.DataFrame({
        "step": [1, 2, 3],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
        "amount": [100.0, 500.0, 200.0],
        "nameOrig": ["C1", "C2", "C3"],
        "oldbalanceOrg": [500.0, 1000.0, 800.0],
        "newbalanceOrig": [400.0, 500.0, 600.0],
        "nameDest": ["M1", "C4", "C5"],
        "oldbalanceDest": [0.0, 200.0, 100.0],
        "newbalanceDest": [100.0, 700.0, 300.0],
        "isFraud": [0, 1, 0],
        "isFlaggedFraud": [0, 0, 0],
    })

    data.to_csv(file_path, index=False)


def test_loader_reads_correct_data_types(tmp_path):
    csv_file = tmp_path / "sample.csv"
    create_sample_csv(csv_file)

    config = Config(raw_path=csv_file)
    loader = DataLoader(config)

    data = loader.load()

    assert len(data) == 3
    assert str(data["step"].dtype) == "int16"
    assert str(data["isFraud"].dtype) == "int8"
    assert isinstance(data["type"].dtype, pd.CategoricalDtype)


def test_loader_raises_error_for_missing_file(tmp_path):
    config = Config(raw_path=tmp_path / "missing.csv")
    loader = DataLoader(config)

    with pytest.raises(FileNotFoundError):
        loader.load()


def test_loader_detects_missing_columns(tmp_path):
    wrong_file = tmp_path / "wrong_data.csv"
    pd.DataFrame({"wrong_column": [1, 2, 3]}).to_csv(
        wrong_file, index=False
    )

    config = Config(raw_path=wrong_file)
    loader = DataLoader(config)

    with pytest.raises(ValueError, match="Missing columns"):
        loader.load()
