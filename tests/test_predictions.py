import sys
from pathlib import Path

# Add project root to Python import path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
import pytest

from src.models.predict import (
    load_models,
    predict_disease
)


@pytest.fixture(scope="module")


def models():
    """Load trained models once for the test module."""
    return load_models()


def test_all_models_load(models):
    """Verify that all three disease models load successfully."""

    assert "diabetes" in models
    assert "heart" in models
    assert "kidney" in models

    assert len(models) == 3


def test_diabetes_prediction(models):
    sample = {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1,
        "BMI": 25, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1,
        "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 2, "MentHlth": 0, "PhysHlth": 0,
        "DiffWalk": 0, "Sex": 1, "Age": 8,
        "Education": 5, "Income": 7
    }

    result = predict_disease(models, "diabetes", sample)

    assert result["prediction"] in [0, 1]
    assert result["result"] in [
        "No diabetes",
        "Prediabetes or diabetes"
    ]
    assert 0 <= result["positive_probability"] <= 1


def test_heart_prediction(models):
    sample = {
        "age": 50, "sex": 1, "cp": 2, "trestbps": 120,
        "chol": 200, "fbs": 0, "restecg": 0,
        "thalach": 160, "exang": 0, "oldpeak": 0.5,
        "slope": 1, "ca": 0, "thal": 2
    }

    result = predict_disease(models, "heart", sample)

    assert result["prediction"] in [0, 1]
    assert result["result"] in [
        "No heart disease",
        "Heart disease"
    ]
    assert 0 <= result["positive_probability"] <= 1


def test_kidney_prediction(models):
    sample = {
        "age": 48, "bp": 80, "sg": 1.020, "al": 0,
        "su": 0, "rbc": "normal", "pc": "normal",
        "pcc": "notpresent", "ba": "notpresent",
        "bgr": 121, "bu": 36, "sc": 1.2,
        "sod": 135, "pot": 4.5, "hemo": 15.4,
        "pcv": 44, "wbcc": 7800, "rbcc": 5.2,
        "htn": "no", "dm": "no", "cad": "no",
        "appet": "good", "pe": "no", "ane": "no"
    }

    result = predict_disease(models, "kidney", sample)

    assert result["prediction"] in [0, 1]
    assert result["result"] in ["Not CKD", "CKD"]
    assert 0 <= result["positive_probability"] <= 1


def test_missing_features_rejected(models):
    with pytest.raises(ValueError, match="Missing features"):
        predict_disease(
            models,
            "diabetes",
            {"BMI": 25}
        )


def test_unexpected_features_rejected(models):
    sample = {
        "HighBP": 0,
        "UnknownFeature": 10
    }

    with pytest.raises(ValueError, match="Unexpected features"):
        predict_disease(
            models,
            "diabetes",
            sample
        )


def test_invalid_disease_rejected(models):
    with pytest.raises(ValueError, match="Disease must be"):
        predict_disease(
            models,
            "liver",
            {"BMI": 25}
        )


def test_multiple_records_rejected(models):
    import pandas as pd

    sample = pd.DataFrame([
        {"BMI": 25},
        {"BMI": 30}
    ])

    with pytest.raises(
        ValueError,
        match="exactly one record"
    ):
        predict_disease(
            models,
            "diabetes",
            sample
        )
def test_invalid_numerical_input_rejected(models):
    sample = {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1,
        "BMI": "invalid", "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1,
        "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 2, "MentHlth": 0, "PhysHlth": 0,
        "DiffWalk": 0, "Sex": 1, "Age": 8,
        "Education": 5, "Income": 7
    }

    with pytest.raises((ValueError, TypeError)):
        predict_disease(models, "diabetes", sample)


def test_dataframe_input_accepted(models):
    import pandas as pd

    sample = pd.DataFrame([{
        "HighBP": 0, "HighChol": 0, "CholCheck": 1,
        "BMI": 25, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1,
        "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 2, "MentHlth": 0, "PhysHlth": 0,
        "DiffWalk": 0, "Sex": 1, "Age": 8,
        "Education": 5, "Income": 7
    }])

    result = predict_disease(models, "diabetes", sample)

    assert result["prediction"] in [0, 1]
    assert 0 <= result["positive_probability"] <= 1