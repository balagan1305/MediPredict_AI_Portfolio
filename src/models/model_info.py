"""
MediPredict AI – Model Information

Educational machine learning screening demonstration.
Not intended for medical diagnosis or clinical decision-making.
"""

PROJECT_NAME = "MediPredict AI"

PROJECT_VERSION = "1.0.0"

PROJECT_DESCRIPTION = (
    "A multi-disease machine learning project "
    "covering diabetes, heart disease, and chronic kidney disease."
)

DISCLAIMER = (
    "This project is for educational and research purposes only. "
    "Predictions are not medical diagnoses or clinical recommendations."
)
DISEASE_MODELS = {

    "diabetes": {
        "display_name": "Diabetes Screening",
        "model_file": "diabetes_pipeline.joblib",
        "target_classes": {
            0: "No diabetes",
            1: "Prediabetes or diabetes"
        },
        "positive_class": 1,
        "dataset": "UCI CDC Diabetes Health Indicators",
        "uci_id": 891
    },

    "heart": {
        "display_name": "Heart Disease Screening",
        "model_file": "heart_disease_pipeline.joblib",
        "target_classes": {
            0: "No heart disease",
            1: "Heart disease"
        },
        "positive_class": 1,
        "dataset": "UCI Cleveland Heart Disease",
        "uci_id": 45
    },

    "kidney": {
        "display_name": "Chronic Kidney Disease Screening",
        "model_file": "kidney_disease_pipeline.joblib",
        "target_classes": {
            0: "Not CKD",
            1: "CKD"
        },
        "positive_class": 1,
        "dataset": "UCI Chronic Kidney Disease",
        "uci_id": 336
    }

}
MODEL_PERFORMANCE = {

    "diabetes": {
        "model": "XGBoost",
        "accuracy": 0.7233,
        "precision": 0.3083,
        "recall": 0.7929,
        "f1_score": 0.4440,
        "roc_auc": 0.8272,
        "pr_auc": 0.4243
    },

    "heart": {
        "model": "Random Forest",
        "accuracy": 0.8525,
        "precision": 0.8519,
        "recall": 0.8214,
        "f1_score": 0.8364,
        "roc_auc": 0.9416,
        "pr_auc": 0.9362
    },

    "kidney": {
        "model": "Random Forest",
        "accuracy": 0.9875,
        "precision": 1.0000,
        "recall": 0.9800,
        "f1_score": 0.9899,
        "roc_auc": 0.9993,
        "pr_auc": 0.9996
    }

}
DATASET_LIMITATIONS = {

    "diabetes": [
        "Based on CDC survey data.",
        "Class 1 represents prediabetes or diabetes.",
        "The dataset contains duplicate survey responses.",
        "Performance may vary across different populations."
    ],

    "heart": [
        "Uses the UCI Cleveland Heart Disease dataset.",
        "Contains only 303 records.",
        "Some input features contain missing values.",
        "External validation is required."
    ],

    "kidney": [
        "Uses the UCI Chronic Kidney Disease dataset.",
        "Contains only 400 records.",
        "Several features have substantial missing values.",
        "High test performance may be dataset-specific.",
        "External validation is required."
    ]

}
def get_disease_info(disease):
    """Return metadata for a supported disease."""

    if disease not in DISEASE_MODELS:
        raise ValueError(
            "Disease must be diabetes, heart, or kidney."
        )

    return DISEASE_MODELS[disease]


def get_model_performance(disease):
    """Return held-out test performance metrics."""

    if disease not in MODEL_PERFORMANCE:
        raise ValueError(
            "Disease must be diabetes, heart, or kidney."
        )

    return MODEL_PERFORMANCE[disease]


def get_dataset_limitations(disease):
    """Return known dataset limitations."""

    if disease not in DATASET_LIMITATIONS:
        raise ValueError(
            "Disease must be diabetes, heart, or kidney."
        )

    return DATASET_LIMITATIONS[disease]