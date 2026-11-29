"""
Data validation module for Flight Delay Prediction.

This module checks dataset schemas, missing values,
duplicates and basic data quality indicators.
"""

import pandas as pd

from src.data.loader import load_all_datasets


# Minimum required columns for each dataset
REQUIRED_COLUMNS = {
    "flights": [
        "YEAR",
        "MONTH",
        "DAY",
        "AIRLINE",
        "FLIGHT_NUMBER",
        "ORIGIN_AIRPORT",
        "DESTINATION_AIRPORT",
        "SCHEDULED_DEPARTURE",
        "SCHEDULED_ARRIVAL",
        "DEPARTURE_DELAY",
        "ARRIVAL_DELAY",
        "DISTANCE",
        "CANCELLED",
        "DIVERTED",
    ],
    "airports": [
        "IATA_CODE",
        "AIRPORT",
        "CITY",
        "COUNTRY",
        "LATITUDE",
        "LONGITUDE",
    ],
    "airlines": [
        "IATA_CODE",
        "AIRLINE",
    ],
}


def validate_schema(
    df: pd.DataFrame,
    required_columns: list[str]
) -> None:
    """Check whether all required columns exist."""

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )


def check_missing_values(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Return missing value counts and percentages."""

    missing_count = df.isna().sum()

    missing_percentage = (
        missing_count / len(df) * 100
    ).round(2)

    report = pd.DataFrame({
        "missing_count": missing_count,
        "missing_percentage": missing_percentage,
    })

    return report[
        report["missing_count"] > 0
    ].sort_values(
        "missing_percentage",
        ascending=False
    )


def check_duplicates(df: pd.DataFrame) -> int:
    """Count fully duplicated rows."""

    return int(df.duplicated().sum())


def validate_dataset(
    df: pd.DataFrame,
    name: str
) -> dict:
    """Run basic quality checks on a dataset."""

    if df.empty:
        raise ValueError(f"Dataset '{name}' is empty.")

    validate_schema(df, REQUIRED_COLUMNS[name])

    return {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "schema_valid": True,
        "duplicate_rows": check_duplicates(df),
        "missing_values": check_missing_values(df),
    }


def print_validation_report(report: dict) -> None:
    """Display a human-readable validation report."""

    print("\n" + "=" * 60)
    print(f"DATASET: {report['dataset'].upper()}")
    print("=" * 60)

    print(f"Rows: {report['rows']}")
    print(f"Columns: {report['columns']}")
    print(f"Schema valid: {report['schema_valid']}")
    print(f"Duplicate rows: {report['duplicate_rows']}")

    print("\nMissing values:")

    if report["missing_values"].empty:
        print("No missing values found.")
    else:
        print(report["missing_values"])

def check_referential_integrity(
    flights: pd.DataFrame,
    airports: pd.DataFrame,
    airlines: pd.DataFrame
) -> dict:
    """Check relationships between flight and reference datasets."""

    valid_airports = set(airports["IATA_CODE"].dropna())
    valid_airlines = set(airlines["IATA_CODE"].dropna())

    return {
        "unknown_origin_airports": sorted(
            set(flights["ORIGIN_AIRPORT"].dropna())
            - valid_airports
        ),

        "unknown_destination_airports": sorted(
            set(flights["DESTINATION_AIRPORT"].dropna())
            - valid_airports
        ),

        "unknown_airlines": sorted(
            set(flights["AIRLINE"].dropna())
            - valid_airlines
        ),

        "duplicate_airport_codes": int(
            airports["IATA_CODE"].duplicated().sum()
        ),

        "duplicate_airline_codes": int(
            airlines["IATA_CODE"].duplicated().sum()
        ),
    }

def check_airport_coordinates(
    airports: pd.DataFrame
) -> pd.DataFrame:
    """Identify airports with missing or invalid coordinates."""

    latitude = pd.to_numeric(
        airports["LATITUDE"], errors="coerce"
    )

    longitude = pd.to_numeric(
        airports["LONGITUDE"], errors="coerce"
    )

    invalid_coordinates = (
        ~latitude.between(-90, 90)
        | ~longitude.between(-180, 180)
    )

    return airports.loc[
        invalid_coordinates,
        ["IATA_CODE", "AIRPORT", "LATITUDE", "LONGITUDE"]
    ]

def check_temporal_coverage(
    flights: pd.DataFrame
) -> dict:
    """Analyze the temporal coverage of the flight dataset."""

    dates = pd.to_datetime(
        flights[["YEAR", "MONTH", "DAY"]],
        errors="coerce"
    )

    return {
        "first_date": dates.min(),
        "last_date": dates.max(),
        "unique_days": int(dates.nunique()),
        "invalid_dates": int(dates.isna().sum()),
    }


def check_flight_consistency(
    flights: pd.DataFrame
) -> dict:
    """Check basic operational flight data consistency."""

    cancelled = flights["CANCELLED"].eq(1)
    diverted = flights["DIVERTED"].eq(1)

    distance = pd.to_numeric(
        flights["DISTANCE"], errors="coerce"
    )

    return {
        "cancelled_flights": int(cancelled.sum()),

        "diverted_flights": int(diverted.sum()),

        "invalid_cancellation_status": int(
            (~flights["CANCELLED"].isin([0, 1])).sum()
        ),

        "invalid_diversion_status": int(
            (~flights["DIVERTED"].isin([0, 1])).sum()
        ),

        "invalid_distances": int(
            (distance.isna() | distance.le(0)).sum()
        ),

        "missing_arrival_delay_operated_flights": int(
            (
                flights["CANCELLED"].eq(0)
                & flights["DIVERTED"].eq(0)
                & flights["ARRIVAL_DELAY"].isna()
            ).sum()
        ),
    }



if __name__ == "__main__":

    datasets = load_all_datasets()

    # Generic data quality checks
    for name, df in datasets.items():
        report = validate_dataset(df, name)
        print_validation_report(report)

    flights = datasets["flights"]
    airports = datasets["airports"]
    airlines = datasets["airlines"]

    # Referential integrity
    print("\nREFERENTIAL INTEGRITY")
    print("-" * 60)

    integrity = check_referential_integrity(
        flights, airports, airlines
    )

    for key, value in integrity.items():
        print(f"{key}: {value}")

    # Geographic validation
    print("\nAIRPORT COORDINATE VALIDATION")
    print("-" * 60)
    print(check_airport_coordinates(airports))

    # Temporal coverage
    print("\nTEMPORAL COVERAGE")
    print("-" * 60)

    for key, value in check_temporal_coverage(flights).items():
        print(f"{key}: {value}")

    # Operational consistency
    print("\nFLIGHT CONSISTENCY")
    print("-" * 60)

    for key, value in check_flight_consistency(flights).items():
        print(f"{key}: {value}")