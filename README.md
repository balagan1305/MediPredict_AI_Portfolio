# MediPredict AI

### An Explainable Machine Learning Platform for Multi-Disease Screening

MediPredict AI is an independent machine learning portfolio project that demonstrates predictive modelling for **Diabetes, Heart Disease, and Chronic Kidney Disease (CKD)** using Python, Scikit-learn, XGBoost, and Explainable AI.

The project demonstrates an end-to-end machine learning workflow, from data preprocessing and model evaluation to explainability, model packaging, automated testing, and interactive deployment through Streamlit.

It provides three interactive screening modules and downloadable PDF reports containing model outputs and user-entered input parameters.

> **Disclaimer:** MediPredict AI is an educational and research demonstration only. Its predictions are not medical diagnoses, clinical recommendations, or a substitute for professional medical advice.

## Supported Disease Modules

| Module | Selected Model | Test Accuracy | ROC-AUC |
|---|---|---:|---:|
| Diabetes | XGBoost | 72.33% | 0.8272 |
| Heart Disease | Random Forest | 85.25% | 0.9416 |
| Chronic Kidney Disease | Random Forest | 98.75% | 0.9993 |

These metrics are based on the respective held-out test datasets. Performance may not generalize to other populations or clinical settings.

## Key Features

- Three independent machine learning screening modules.
- Interactive Streamlit application.
- Trained ML pipelines integrated into a common prediction interface.
- Model performance dashboard.
- SHAP-based feature importance and explainability analysis.
- Input validation and prediction error handling.
- Downloadable PDF reports for Diabetes, Heart Disease, and CKD.
- PDF reports include model classification, positive-class model score, algorithm, report date, input parameters, and disclaimers.
- Automated prediction and validation tests using Pytest.

## Machine Learning Workflow

1. Dataset acquisition and exploration.
2. Data quality and missing-value analysis.
3. Feature identification and preprocessing.
4. Training, validation, and test splits.
5. Logistic Regression, Random Forest, and XGBoost model comparison.
6. Evaluation using accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.
7. Feature importance analysis.
8. Explainable AI using SHAP.
9. Final model pipeline packaging using Joblib.
10. Common prediction module for all three diseases.
11. Interactive Streamlit application development.
12. PDF report generation using ReportLab.
13. Automated testing using Pytest.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Model Packaging | Joblib |
| Web Application | Streamlit |
| PDF Generation | ReportLab |
| Testing | Pytest |
| Development | JupyterLab, VS Code |

## Dataset Sources

| Disease | Dataset | UCI ID | Records | Features |
|---|---|---:|---:|---:|
| Diabetes | CDC Diabetes Health Indicators | 891 | 253,680 | 21 |
| Heart Disease | Cleveland Heart Disease | 45 | 303 | 13 |
| Kidney Disease | Chronic Kidney Disease | 336 | 400 | 24 |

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
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/balagan1305/MediPredict_AI_Portfolio.git

cd MediPredict_AI_Portfolio
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

macOS / Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

The trained model pipeline artifacts are included in the repository under the `models/` directory.

Raw datasets and virtual environment files are excluded from Git.

## Run the Streamlit Application

Start the application using:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, normally:

```text
http://localhost:8501
```

## Application Modules

The Streamlit application includes:

| Module | Description |
|---|---|
| Home | Project overview and workflow |
| Diabetes Screening | Diabetes model prediction interface |
| Heart Disease Screening | Heart disease model prediction interface |
| Kidney Disease Screening | CKD model prediction interface |
| Model Performance | Model evaluation metrics |
| About & Limitations | Dataset details and responsible-use information |

### PDF Report Generation

Each screening module provides a downloadable PDF report.

Reports contain:

- Report date and screening module.
- Model classification.
- Positive-class model score.
- Selected machine learning algorithm.
- User-entered input parameters.
- Important educational and medical disclaimers.

PDF generation is implemented using ReportLab.

**Important:** The model score is not a calibrated medical probability and must not be interpreted as a diagnosis or clinical risk.

## Run Automated Tests

Execute:

```bash
pytest -v
```

The current automated test suite contains **10 tests**, covering:

- Model loading.
- Diabetes prediction.
- Heart disease prediction.
- Kidney disease prediction.
- Missing and unexpected feature validation.
- Invalid disease handling.
- Multiple-record rejection.
- Invalid numerical input.
- DataFrame input acceptance.

Latest test result: **10 passed**.

## Important Dataset Limitations

- The diabetes dataset represents survey-based health indicators. Its positive class combines prediabetes and diabetes.
- The Cleveland heart disease dataset contains only 303 records.
- The kidney disease dataset contains only 400 records and has substantial missing values.
- The kidney model's high test performance may be dataset-specific.
- External validation and further investigation are necessary before any real-world application.
- None of the models is clinically validated.

## Project Status

**Completed**

- Data preprocessing and exploratory analysis.
- Model training, comparison, and evaluation.
- SHAP-based explainability.
- Model pipeline packaging.
- Common prediction module.
- Interactive Streamlit application.
- Three disease screening interfaces.
- Model performance dashboard.
- Downloadable PDF reports.
- Automated testing: 10/10 tests passed.

**Future Improvements**

- Further model validation using independent datasets.
- Additional explainability and model monitoring.
- Deployment preparation and accessibility improvements.

## Author

**SRI DEVI BALAGAN M**

B.Tech – Artificial Intelligence and Data Science

GitHub: https://github.com/balagan1305

Project Repository: https://github.com/balagan1305/MediPredict_AI_Portfolio

---

*Developed as an independent educational and research portfolio project.*