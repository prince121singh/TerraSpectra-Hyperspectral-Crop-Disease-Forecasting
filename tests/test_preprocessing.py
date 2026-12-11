import pandas as pd
import pytest

from src.preprocessing import (
    clean_annotations,
    analyze_annotation_quality
)


def sample_data():

    return pd.DataFrame({
        "pot": ["1", "2", "3"],
        "side": ["G", "D", "G"],
        "leaf": ["1", "2", "3"],
        "genotype": ["EPO_67", "EPO_68", "EPO_67"],
        "treatment": [
            "Infected",
            "Non-infected",
            "Infected"
        ],
        "confidence": ["1", "1", "2"]
    })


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

    from src.preprocessing import validate_schema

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