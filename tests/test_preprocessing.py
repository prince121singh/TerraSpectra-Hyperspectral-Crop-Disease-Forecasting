import pandas as pd
from src.preprocessing import clean_annotations


def sample_data():
    return pd.DataFrame({
        "pot": ["1", "2", "3"],
        "side": ["G", "D", "G"],
        "leaf": ["1", "2", "3"],
        "genotype": ["EPO_67", "EPO_68", "EPO_67"],
        "treatment": ["Infected", "Non-infected", "Infected"],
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