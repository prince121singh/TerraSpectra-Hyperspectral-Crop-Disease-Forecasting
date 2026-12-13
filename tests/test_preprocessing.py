import pandas as pd
import pytest

from src.preprocessing import (
    clean_annotations,
    analyze_annotation_quality,
    validate_schema,
    normalize_text_columns,
    validate_numeric_columns,
    analyze_missing_data,
    analyze_category_issues,
    analyze_numeric_issues
)


def sample_data():

    return pd.DataFrame({

        "pot": ["1", "2", "3"],

        "side": ["G", "D", "G"],

        "leaf": ["1", "2", "3"],

        "genotype": [
            "EPO_67",
            "EPO_68",
            "EPO_67"
        ],

        "treatment": [
            "Infected",
            "Non-infected",
            "Infected"
        ],

        "confidence": ["1", "1", "2"]

    })


# ============================================================
# EXISTING TESTS
# ============================================================

def test_disease_labels():

    result = clean_annotations(sample_data())

    assert result["disease_label"].tolist() == [1, 0, 1]


def test_no_missing_disease_labels():

    result = clean_annotations(sample_data())

    assert result["disease_label"].notna().all()


def test_record_count():

    result = clean_annotations(sample_data())

    assert len(result) == 3


def test_confidence_values():

    result = clean_annotations(sample_data())

    assert result["confidence"].tolist() == [1, 1, 2]


def test_annotation_quality_summary():

    result = clean_annotations(sample_data())

    report = analyze_annotation_quality(result)

    assert report["total_records"] == 3
    assert report["duplicate_annotations"] == 0
    assert report["invalid_confidence_values"] == 0
    assert report["unknown_disease_labels"] == 0
    assert report["annotation_quality_score"] == 100


def test_duplicate_annotation_detection():

    data = sample_data()

    data.loc[1, ["pot", "side", "leaf"]] = ["1", "G", "1"]

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["duplicate_annotations"] == 1


def test_invalid_confidence_detection():

    data = sample_data()

    data.loc[0, "confidence"] = "5"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["invalid_confidence_values"] == 1


def test_unknown_disease_label_detection():

    data = sample_data()

    data.loc[0, "treatment"] = "Unknown"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["unknown_disease_labels"] == 1


def test_missing_confidence_detection():

    data = sample_data()

    data.loc[0, "confidence"] = None

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["missing_confidence_values"] == 1


def test_empty_dataset_rejected():

    empty_data = sample_data().iloc[0:0]

    with pytest.raises(ValueError):

        analyze_annotation_quality(empty_data)


def test_schema_validation_rejects_missing_column():

    data = sample_data().drop(columns=["pot"])

    with pytest.raises(ValueError):

        validate_schema(data)


def test_numeric_validation_detects_invalid_values():

    data = sample_data()

    data.loc[0, "pot"] = "invalid"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["invalid_numeric_values"] == 1
    assert report["invalid_records"] == 1


def test_validation_status_pass():

    result = clean_annotations(sample_data())

    report = analyze_annotation_quality(result)

    assert report["validation_status"] == "PASS"
    assert report["valid_records"] == 3


def test_validation_status_review_required():

    data = sample_data()

    data.loc[0, "confidence"] = "5"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["validation_status"] == "REVIEW REQUIRED"
    assert report["invalid_records"] == 1


# ============================================================
# DAY 2 - ADVANCED PREPROCESSING TESTS
# ============================================================

def test_text_normalization():

    data = sample_data()

    data.loc[0, "side"] = " g "
    data.loc[0, "genotype"] = " epo_67 "

    result = normalize_text_columns(data)

    assert result.loc[0, "side"] == "G"
    assert result.loc[0, "genotype"] == "EPO_67"


def test_treatment_normalization():

    data = sample_data()

    data.loc[0, "treatment"] = " infected "

    result = normalize_text_columns(data)

    assert result.loc[0, "treatment"] == "Infected"


def test_numeric_conversion():

    data = sample_data()

    result = validate_numeric_columns(data)

    assert pd.api.types.is_numeric_dtype(result["pot"])
    assert pd.api.types.is_numeric_dtype(result["leaf"])
    assert pd.api.types.is_numeric_dtype(result["confidence"])


def test_invalid_side_detection():

    data = sample_data()

    data.loc[0, "side"] = "X"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["invalid_side_values"] == 1


def test_invalid_genotype_detection():

    data = sample_data()

    data.loc[0, "genotype"] = "EPO_99"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["invalid_genotype_values"] == 1


def test_invalid_treatment_detection():

    data = sample_data()

    data.loc[0, "treatment"] = "Unknown"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["invalid_treatment_values"] == 1


def test_pot_out_of_range_detection():

    data = sample_data()

    data.loc[0, "pot"] = "50"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["invalid_numeric_values"] == 1


def test_leaf_out_of_range_detection():

    data = sample_data()

    data.loc[0, "leaf"] = "5"

    result = clean_annotations(data)

    report = analyze_annotation_quality(result)

    assert report["invalid_numeric_values"] == 1


def test_missing_data_analysis():

    data = sample_data()

    data.loc[0, "pot"] = None

    report = analyze_missing_data(data)

    pot_missing = report.loc[
        report["column"] == "pot",
        "missing_values"
    ].iloc[0]

    assert pot_missing == 1


def test_category_issues_analysis():

    data = sample_data()

    data.loc[0, "side"] = "X"

    result = clean_annotations(data)

    issues = analyze_category_issues(result)

    assert issues["side"] == 1


def test_numeric_issues_analysis():

    data = sample_data()

    data.loc[0, "pot"] = "60"

    result = validate_numeric_columns(data)

    issues = analyze_numeric_issues(result)

    assert issues["pot"] == 1


def test_row_level_quality_flags():

    data = sample_data()

    data.loc[0, "side"] = "X"

    result = clean_annotations(data)

    assert result.loc[0, "quality_status"] == "REVIEW REQUIRED"

    assert "Invalid side" in result.loc[0, "quality_issues"]


def test_valid_row_quality_flag():

    result = clean_annotations(sample_data())

    assert (
        result["quality_status"] == "PASS"
    ).all()


def test_duplicate_quality_flag():

    data = sample_data()

    data.loc[1, ["pot", "side", "leaf"]] = ["1", "G", "1"]

    result = clean_annotations(data)

    assert result.loc[1, "duplicate_annotation"]

    assert result.loc[1, "quality_status"] == "REVIEW REQUIRED"


def test_original_records_are_preserved():

    data = sample_data()

    data.loc[0, "side"] = "X"

    result = clean_annotations(data)

    assert len(result) == len(data)


def test_original_input_is_not_modified():

    data = sample_data()

    original = data.copy(deep=True)

    clean_annotations(data)

    pd.testing.assert_frame_equal(data, original)