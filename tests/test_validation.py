"""Unit tests for data quality validation."""

import pandas as pd
import pytest

from src.data.validation import (
    validate_schema,
    check_duplicates,
    check_missing_values,
)


def test_valid_schema():
    """A valid schema should pass validation."""

    df = pd.DataFrame({
        "AIRLINE": ["AA"],
        "DISTANCE": [500],
    })

    validate_schema(df, ["AIRLINE", "DISTANCE"])


def test_invalid_schema():
    """Missing required columns should raise an error."""

    df = pd.DataFrame({
        "AIRLINE": ["AA"],
    })

    with pytest.raises(ValueError):
        validate_schema(df, ["AIRLINE", "DISTANCE"])


def test_duplicate_detection():
    """Duplicated rows should be detected."""

    df = pd.DataFrame({
        "AIRLINE": ["AA", "AA", "DL"],
        "DISTANCE": [500, 500, 800],
    })

    assert check_duplicates(df) == 1


def test_missing_values():
    """Missing values should be correctly counted."""

    df = pd.DataFrame({
        "DISTANCE": [500, None, 800, None],
    })

    report = check_missing_values(df)

    assert report.loc["DISTANCE", "missing_count"] == 2

    assert (
        report.loc["DISTANCE", "missing_percentage"]
        == 50.0
    )