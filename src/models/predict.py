from pathlib import Path
import sys
import joblib
import pandas as pd

# Add project root to Python import path
BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.models.model_info import get_disease_info

# Model directory
MODEL_DIR = BASE_DIR / "models"


# Saved model paths
DIABETES_MODEL_PATH = MODEL_DIR / "diabetes_pipeline.joblib"
HEART_MODEL_PATH = MODEL_DIR / "heart_disease_pipeline.joblib"
KIDNEY_MODEL_PATH = MODEL_DIR / "kidney_disease_pipeline.joblib"


print("MediPredict AI prediction module initialized!")
print("Model directory:", MODEL_DIR)
def load_models():
    """Load all three trained machine learning pipelines."""

    model_paths = {
        "diabetes": DIABETES_MODEL_PATH,
        "heart": HEART_MODEL_PATH,
        "kidney": KIDNEY_MODEL_PATH
    }

    models = {}

    for name, path in model_paths.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name} model not found: {path}"
            )

        models[name] = joblib.load(path)

    return models
def predict_disease(models, disease, input_data):
    """Generate a prediction using the selected disease model."""

    if disease not in models:
        raise ValueError(
            "Disease must be diabetes, heart, or kidney."
        )

    # Convert dictionary input into a DataFrame
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a dictionary or DataFrame.")
    if len(input_data) != 1:
        raise ValueError("Input must contain exactly one record.")

    model = models[disease]

    # Retrieve expected input feature names
    expected_features = list(
        model.named_steps["preprocessor"].feature_names_in_
    )

    missing_features = set(expected_features) - set(input_data.columns)
    extra_features = set(input_data.columns) - set(expected_features)

    if missing_features or extra_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}; "
            f"Unexpected features: {sorted(extra_features)}"
        )

    # Arrange features in the correct order
    input_data = input_data[expected_features]

    # Generate prediction and probability
    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.named_steps["model"].classes_)
    positive_probability = float(probabilities[classes.index(1)])

    # Map predictions to dataset labels
    disease_info = get_disease_info(disease)

    return {
        "disease": disease,
        "prediction": prediction,
        "result": disease_info["target_classes"][prediction],
        "positive_probability": positive_probability
    }
if __name__ == "__main__":

    print("\nLoading MediPredict AI models...")

    models = load_models()

    print("\nAll models loaded successfully!")

    for model_name in models:
        print(f"✓ {model_name.capitalize()} model ready")

    # Synthetic software-test inputs (not clinical recommendations)

    diabetes_sample = {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1,
        "BMI": 25, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1,
        "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 2, "MentHlth": 0, "PhysHlth": 0,
        "DiffWalk": 0, "Sex": 1, "Age": 8,
        "Education": 5, "Income": 7
    }

    heart_sample = {
        "age": 50, "sex": 1, "cp": 2, "trestbps": 120,
        "chol": 200, "fbs": 0, "restecg": 0,
        "thalach": 160, "exang": 0, "oldpeak": 0.5,
        "slope": 1, "ca": 0, "thal": 2
    }

    kidney_sample = {
        "age": 48, "bp": 80, "sg": 1.020, "al": 0,
        "su": 0, "rbc": "normal", "pc": "normal",
        "pcc": "notpresent", "ba": "notpresent",
        "bgr": 121, "bu": 36, "sc": 1.2,
        "sod": 135, "pot": 4.5, "hemo": 15.4,
        "pcv": 44, "wbcc": 7800, "rbcc": 5.2,
        "htn": "no", "dm": "no", "cad": "no",
        "appet": "good", "pe": "no", "ane": "no"
    }

    samples = {
        "diabetes": diabetes_sample,
        "heart": heart_sample,
        "kidney": kidney_sample
    }

    print("\nTesting prediction function...")

    for disease, sample in samples.items():

        result = predict_disease(
            models,
            disease,
            sample
        )

        print(f"\n{disease.upper()} RESULT")
        print("Prediction:", result["result"])
        print(
            "Positive-class probability:",
            f'{result["positive_probability"]:.2%}'
        )

    print("\nAll three prediction tests completed!")
    print("\nTesting input validation...")

    try:
        predict_disease(
            models,
            "diabetes",
            {"BMI": 25}
        )

    except ValueError as error:
        print("Input validation working correctly!")
        print("Error:", error)
    print("\nTesting invalid disease name...")

    try:
        predict_disease(
            models,
            "liver",
            {"BMI": 25}
        )

    except ValueError as error:
        print("Invalid disease validation working!")
        print("Error:", error)

    print("\nTesting unexpected input features...")

    invalid_diabetes_sample = diabetes_sample.copy()
    invalid_diabetes_sample["UnknownFeature"] = 10

    try:
        predict_disease(
            models,
            "diabetes",
            invalid_diabetes_sample
        )

    except ValueError as error:
        print("Unexpected feature validation working!")
        print("Error:", error)

    print("\nTesting invalid numerical input...")

    invalid_sample = diabetes_sample.copy()
    invalid_sample["BMI"] = "invalid"

    try:
        predict_disease(
            models,
            "diabetes",
            invalid_sample
        )

    except (ValueError, TypeError) as error:
        print("Invalid numerical input rejected!")
        print("Error:", error)

    print("\nTesting multiple-record input...")

    multiple_records = pd.DataFrame([
        diabetes_sample,
        diabetes_sample
    ])

    try:
        predict_disease(
            models,
            "diabetes",
            multiple_records
        )

    except ValueError as error:
        print("Multiple-record validation working!")
        print("Error:", error)

    print("\nTesting DataFrame input...")

    diabetes_dataframe = pd.DataFrame([diabetes_sample])

    dataframe_result = predict_disease(
        models,
        "diabetes",
        diabetes_dataframe
    )

    print("DataFrame input accepted!")
    print("Prediction:", dataframe_result["result"])
    print(
        "Positive-class probability:",
        f'{dataframe_result["positive_probability"]:.2%}'
    )