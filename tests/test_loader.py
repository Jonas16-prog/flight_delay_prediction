"""Unit tests for the data loading module."""

import pandas as pd
import pytest

from src.data.loader import load_csv


def test_load_valid_csv(tmp_path):
    """A valid CSV file should be loaded successfully."""

    file_path = tmp_path / "flights.csv"

    file_path.write_text(
        "AIRLINE,DISTANCE\nAA,500\nDL,800\n",
        encoding="utf-8"
    )

    df = load_csv(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)
    assert list(df.columns) == ["AIRLINE", "DISTANCE"]


def test_load_missing_file(tmp_path):
    """Loading a missing file should raise an exception."""

    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_csv(file_path)