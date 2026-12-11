
from pathlib import Path
import pandas as pd

from riskengine.config import Config, DTYPES


class DataLoader:
    """Load transaction data from the raw CSV file."""

    def __init__(self, config: Config):
        self.config = config
        self.file_path = config.raw_path

    def validate_file(self):
        """Check whether the CSV file exists and has the expected columns."""

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        expected_columns = list(DTYPES.keys())

        actual_columns = pd.read_csv(
            self.file_path,
            nrows=0
        ).columns.tolist()

        missing_columns = set(expected_columns) - set(actual_columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns in dataset: {missing_columns}"
            )

    def iter_chunks(self, nrows=None):
        """Read the CSV file in smaller groups."""

        self.validate_file()

        rows_read = 0

        chunks = pd.read_csv(
            self.file_path,
            dtype=DTYPES,
            usecols=list(DTYPES.keys()),
            chunksize=self.config.chunk_size
        )

        for chunk in chunks:

            if nrows is not None:
                remaining_rows = nrows - rows_read

                if remaining_rows <= 0:
                    break

                chunk = chunk.iloc[:remaining_rows]

            if chunk.empty:
                break

            rows_read += len(chunk)
            yield chunk

    def load(self, nrows=None):
        """Loads transaction groups into one DataFrame."""

        chunks = list(self.iter_chunks(nrows=nrows))

        if not chunks:
            return pd.DataFrame(columns=list(DTYPES.keys()))

        return pd.concat(chunks, ignore_index=True)
