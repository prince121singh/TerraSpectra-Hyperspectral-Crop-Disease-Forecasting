import pandas as pd
import pytest

from src.analyze_collection import (
    validate_collection_rows,
    classify_measurement
)


# ==========================================
# TEST 1: Valid collection rows
# ==========================================

def test_valid_collection_rows():

    data = pd.DataFrame([
        ["1", "EPO_67", "infected"],
        ["2", "EPO_68", "non-infected"]
    ])

    result = validate_collection_rows(
        data,
        "test.csv"
    )

    assert len(result) == 2


# ==========================================
# TEST 2: Invalid pot identifiers removed
# ==========================================

def test_invalid_pot_rows_removed():

    data = pd.DataFrame([
        ["1", "EPO_67", "infected"],
        ["abc", "EPO_68", "non-infected"],
        ["", "EPO_67", "infected"]
    ])

    result = validate_collection_rows(
        data,
        "test.csv"
    )

    assert len(result) == 1
    assert result.iloc[0, 0] == "1"


# ==========================================
# TEST 3: Invalid treatment removed
# ==========================================

def test_invalid_treatment_removed():

    data = pd.DataFrame([
        ["1", "EPO_67", "infected"],
        ["2", "EPO_68", "unknown"]
    ])

    result = validate_collection_rows(
        data,
        "test.csv"
    )

    assert len(result) == 1


# ==========================================
# TEST 4: Treatment normalization
# ==========================================

def test_treatment_case_and_spaces():

    data = pd.DataFrame([
        ["1", "EPO_67", " INFECTED "],
        ["2", "EPO_68", " NON-INFECTED "]
    ])

    result = validate_collection_rows(
        data,
        "test.csv"
    )

    assert len(result) == 2


# ==========================================
# TEST 5: Empty valid dataset raises error
# ==========================================

def test_empty_valid_collection_raises_error():

    data = pd.DataFrame([
        ["abc", "EPO_67", "unknown"]
    ])

    with pytest.raises(ValueError):
        validate_collection_rows(
            data,
            "test.csv"
        )


# ==========================================
# TEST 6: Empty measurement classification
# ==========================================

def test_empty_measurement():

    result = classify_measurement("")

    assert result == "Not sampled"


# ==========================================
# TEST 7: Technical missing classification
# ==========================================

@pytest.mark.parametrize(
    "value",
    ["NA", "na", "Na"]
)
def test_technical_missing_measurements(value):

    result = classify_measurement(value)

    assert result == "Technical missing"


# ==========================================
# TEST 8: Observed measurement classification
# ==========================================

@pytest.mark.parametrize(
    "value",
    ["125.5", "0", "45"]
)
def test_observed_measurements(value):

    result = classify_measurement(value)

    assert result == "Observed"