# MediPredict AI

### An Explainable Machine Learning Platform for Multi-Disease Risk Screening

MediPredict AI is an independent machine learning portfolio project that explores predictive modelling for diabetes, heart disease, and chronic kidney disease using Python, Scikit-learn, XGBoost, and Explainable AI.

The project demonstrates an end-to-end machine learning workflow, including data preprocessing, model comparison, evaluation, interpretability, model packaging, and automated testing.

> **Disclaimer:** This is an educational and research demonstration only. Predictions are not medical diagnoses, clinical recommendations, or a substitute for professional medical advice.

## Supported Disease Modules

| Module | Selected Model | Test Accuracy | ROC-AUC |
|---|---|---:|---:|
| Diabetes | XGBoost | 72.33% | 0.8272 |
| Heart Disease | Random Forest | 85.25% | 0.9416 |
| Chronic Kidney Disease | Random Forest | 98.75% | 0.9993 |

These metrics are based on the respective held-out test sets. Performance may not generalize to other populations or clinical settings.

## Machine Learning Workflow

- Dataset acquisition and exploration
- Data quality and missing-value analysis
- Feature identification and preprocessing
- Stratified training, validation, and test splits
- Logistic Regression, Random Forest, and XGBoost comparison
- Model evaluation using accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC
- Feature importance analysis
- Explainable AI using SHAP
- Final model pipeline packaging using Joblib
- Common prediction module for all three diseases
- Input validation and automated testing using Pytest

## Technology Stack

- **Programming:** Python
- **Data Analysis:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn, XGBoost
- **Explainable AI:** SHAP
- **Model Packaging:** Joblib
- **Testing:** Pytest
- **Development:** JupyterLab, VS Code

## Dataset Sources

| Disease | Dataset | UCI ID |
|---|---|---:|
| Diabetes | CDC Diabetes Health Indicators | 891 |
| Heart Disease | Cleveland Heart Disease | 45 |
| Kidney Disease | Chronic Kidney Disease | 336 |

Datasets are obtained from the UCI Machine Learning Repository. Refer to the original dataset documentation for source details, licensing, and usage conditions.

## Project Structure

```text
MediPredict_AI_Portfolio/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_diabetes_data_preprocessing.ipynb
│   ├── 02_diabetes_model_preprocessing.ipynb
│   ├── 03_heart_disease_analysis.ipynb
│   └── 04_kidney_disease_analysis.ipynb
│
├── models/
│   ├── diabetes_pipeline.joblib
│   ├── heart_disease_pipeline.joblib
│   └── kidney_disease_pipeline.joblib
│
├── reports/
│
├── src/
│   └── models/
│       ├── model_info.py
│       └── predict.py
│
├── tests/
│   └── test_predictions.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Clone the repository and navigate to the project directory.

```bash
git clone https://github.com/balagan1305/MediPredict_AI_Portfolio.git
cd MediPredict_AI_Portfolio
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

**Note:** The three trained model pipeline artifacts are included in the repository under the `models/` directory. Raw datasets and virtual environment files are excluded from Git.

## Run the Prediction Module

```bash
python src/models/predict.py
```

## Run Automated Tests

```bash
pytest -v
```

The current automated test suite contains 10 tests covering model loading, disease predictions, input validation, and DataFrame input.

## Important Dataset Limitations

- The diabetes dataset represents survey-based health indicators. Its positive class combines prediabetes and diabetes.
- The Cleveland heart disease dataset contains only 303 records.
- The kidney disease dataset contains only 400 records and has substantial missing values.
- The kidney model's high test performance may be dataset-specific.
- External validation and further investigation are necessary before any real-world application.

## Project Status

**Completed:**
- Data preprocessing and exploratory analysis for all three disease modules.
- Model training, comparison, and held-out test evaluation.
- SHAP-based explainability.
- Final model pipeline packaging.
- Common prediction module.
- Automated testing: 10/10 tests passed.

**Planned:**
- Interactive Streamlit dashboard.
- User-friendly prediction interface.
- Downloadable PDF reports.
- Further validation and deployment preparation.

## Author

**SRI DEVI BALAGAN M**

B.Tech – Artificial Intelligence and Data Science

