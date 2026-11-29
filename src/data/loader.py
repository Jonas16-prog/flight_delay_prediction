"""
Data loading module for the Flight Delay Prediction project.

This module provides reusable functions for loading
historical flight, airport and airline datasets.
"""

from pathlib import Path

import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def load_csv(file_path: Path) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.

    Parameters
    ----------
    file_path : Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.

    Raises
    ------
    FileNotFoundError
        If the requested file does not exist.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


def load_flights(
    filename: str = "few_flights.csv"
) -> pd.DataFrame:
    """Load historical flight data."""

    return load_csv(RAW_DATA_DIR / filename)


def load_airports() -> pd.DataFrame:
    """Load airport reference data."""

    return load_csv(RAW_DATA_DIR / "airports.csv")


def load_airlines() -> pd.DataFrame:
    """Load airline reference data."""

    return load_csv(RAW_DATA_DIR / "airlines.csv")


def load_all_datasets() -> dict[str, pd.DataFrame]:
    """Load all available reference datasets."""

    return {
        "flights": load_flights(),
        "airports": load_airports(),
        "airlines": load_airlines(),
    }


if __name__ == "__main__":

    datasets = load_all_datasets()

    for name, dataframe in datasets.items():

        rows, columns = dataframe.shape

        print(
            f"{name}: {rows} rows, "
            f"{columns} columns"
        )