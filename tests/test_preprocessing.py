"""Unit tests for the preprocessing pipeline."""

import pandas as pd

from src.data.preprocessing import (
    preprocess_flights,
    preprocess_airports,
)


def test_delay_target():
    """Verify target construction and delay boundaries."""

    flights = pd.DataFrame({
        "YEAR": [2025] * 6,
        "MONTH": [1] * 6,
        "DAY": [1] * 6,
        "DEPARTURE_DELAY": [-5, 10, 12, 50, None, 20],
        "ARRIVAL_DELAY": [-10, 14, 15, 60, None, None],
        "CANCELLED": [0, 0, 0, 0, 1, 0],
        "DIVERTED": [0, 0, 0, 0, 0, 1],
    })

    result = preprocess_flights(flights)

    expected = pd.Series(
        [0, 0, 1, 1, pd.NA, pd.NA],
        dtype="Int8",
        name="IS_ARRIVAL_DELAYED"
    )

    pd.testing.assert_series_equal(
        result["IS_ARRIVAL_DELAYED"],
        expected
    )

    assert len(result) == 6
    assert result["ELIGIBLE_FOR_PREDICTION"].sum() == 4

    # The original dataset should remain unchanged
    assert "IS_ARRIVAL_DELAYED" not in flights.columns


def test_airport_coordinates():
    """Check valid, missing and impossible coordinates."""

    airports = pd.DataFrame({
        "IATA_CODE": ["GVA", "AAA", "BBB", "CCC"],
        "LATITUDE": [46.24, None, 120, 45],
        "LONGITUDE": [6.10, None, 10, 200],
    })

    result = preprocess_airports(airports)

    assert result["HAS_VALID_COORDINATES"].tolist() == [
        True,
        False,
        False,
        False,
    ]