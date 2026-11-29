"""
Data preprocessing module for Flight Delay Prediction.

This module prepares historical flight and reference datasets
while preserving operational information.
"""

import pandas as pd

from src.data.loader import (
    PROJECT_ROOT,
    load_all_datasets,
)


# Configuration
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DELAY_THRESHOLD = 15


def preprocess_flights(
    flights: pd.DataFrame
) -> pd.DataFrame:
    """
    Clean flight data and construct the prediction target.

    Cancelled and diverted flights are preserved but excluded
    from arrival delay classification.
    """

    # Preserve the original dataset
    df = flights.copy()

    # Remove fully duplicated rows
    df = df.drop_duplicates().reset_index(drop=True)

    # Construct the flight date
    df["FLIGHT_DATE"] = pd.to_datetime(
        df[["YEAR", "MONTH", "DAY"]],
        errors="coerce"
    )

    # Convert delay variables to numeric values
    df["DEPARTURE_DELAY"] = pd.to_numeric(
        df["DEPARTURE_DELAY"],
        errors="coerce"
    )

    df["ARRIVAL_DELAY"] = pd.to_numeric(
        df["ARRIVAL_DELAY"],
        errors="coerce"
    )

    # Identify flights eligible for arrival delay prediction
    eligible = (
        df["CANCELLED"].eq(0)
        & df["DIVERTED"].eq(0)
        & df["ARRIVAL_DELAY"].notna()
    )

    df["ELIGIBLE_FOR_PREDICTION"] = eligible

    # Create a nullable binary classification target
    df["IS_ARRIVAL_DELAYED"] = (
        df["ARRIVAL_DELAY"]
        .ge(DELAY_THRESHOLD)
        .astype("Int8")
        .where(eligible, pd.NA)
    )

    return df


def preprocess_airports(
    airports: pd.DataFrame
) -> pd.DataFrame:
    """
    Validate airport geographic information without
    artificially imputing coordinates.
    """

    df = airports.copy()

    df = df.drop_duplicates().reset_index(drop=True)

    # Convert coordinates to numeric values
    df["LATITUDE"] = pd.to_numeric(
        df["LATITUDE"],
        errors="coerce"
    )

    df["LONGITUDE"] = pd.to_numeric(
        df["LONGITUDE"],
        errors="coerce"
    )

    # Identify airports with valid coordinates
    df["HAS_VALID_COORDINATES"] = (
        df["LATITUDE"].between(-90, 90)
        & df["LONGITUDE"].between(-180, 180)
    )

    return df


def preprocess_airlines(
    airlines: pd.DataFrame
) -> pd.DataFrame:
    """Prepare airline reference data."""

    return (
        airlines.copy()
        .drop_duplicates()
        .reset_index(drop=True)
    )


def run_preprocessing() -> dict[str, pd.DataFrame]:
    """Execute the preprocessing pipeline."""

    datasets = load_all_datasets()

    return {
        "flights": preprocess_flights(
            datasets["flights"]
        ),
        "airports": preprocess_airports(
            datasets["airports"]
        ),
        "airlines": preprocess_airlines(
            datasets["airlines"]
        ),
    }


def save_processed_datasets(
    datasets: dict[str, pd.DataFrame]
) -> None:
    """Save processed datasets to the output directory."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, df in datasets.items():

        output_path = (
            PROCESSED_DATA_DIR / f"{name}.csv"
        )

        df.to_csv(output_path, index=False)

        print(f"Saved: {output_path}")


if __name__ == "__main__":

    datasets = run_preprocessing()

    flights = datasets["flights"]
    airports = datasets["airports"]

    print("\nPREPROCESSING SUMMARY")
    print("=" * 60)

    print(f"Total flights: {len(flights)}")

    print(
        "Eligible flights:",
        flights["ELIGIBLE_FOR_PREDICTION"].sum()
    )

    print(
        "Excluded flights:",
        (~flights["ELIGIBLE_FOR_PREDICTION"]).sum()
    )

    print("\nTARGET DISTRIBUTION")
    print("-" * 60)

    print(
        flights["IS_ARRIVAL_DELAYED"]
        .value_counts(dropna=False)
    )

    print("\nAIRPORT COORDINATE QUALITY")
    print("-" * 60)

    print(
        airports["HAS_VALID_COORDINATES"]
        .value_counts()
    )

    print("\nSAVING PROCESSED DATASETS")
    print("-" * 60)

    save_processed_datasets(datasets)