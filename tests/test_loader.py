import pandas as pd
from riskengine.config import Config
from riskengine.loader import DataLoader


def test_loader_reads_correct_data_types():
    config = Config()
    loader = DataLoader(config)

    data = loader.load(nrows=100)

    assert len(data) == 100
    assert str(data["step"].dtype) == "int16"
    assert str(data["isFraud"].dtype) == "int8"
    assert isinstance(data["type"].dtype, pd.CategoricalDtype)

import pytest


def test_loader_raises_error_for_missing_file(tmp_path):
    config = Config(raw_path=tmp_path / "missing.csv")
    loader = DataLoader(config)

    with pytest.raises(FileNotFoundError):
        loader.load()


def test_loader_detects_missing_columns(tmp_path):
    # Create a CSV that does not have the required PaySim columns.
    wrong_file = tmp_path / "wrong_data.csv"
    pd.DataFrame({"wrong_column": [1, 2, 3]}).to_csv(
        wrong_file, index=False
    )

    config = Config(raw_path=wrong_file)
    loader = DataLoader(config)

    with pytest.raises(ValueError, match="Missing columns"):
        loader.load()
