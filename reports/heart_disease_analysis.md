# Heart Disease Prediction – Model Analysis Report

## 1. Project Overview

This module explores machine learning approaches for classifying heart
disease presence using the UCI Cleveland Heart Disease dataset.

The objective is to build and evaluate an educational classification
model and examine its predictions using SHAP explainability.

This project is for educational and portfolio purposes only. It is not
intended for medical diagnosis, treatment, or clinical decision-making.

## 2. Dataset Information

- Dataset: UCI Heart Disease – Cleveland
- UCI Dataset ID: 45
- Original observations: 303
- Original features: 13
- Original target: `num`

### Target engineering

A binary target named `heart_disease` was created:

- 0: `num = 0` (no heart disease recorded)
- 1: `num > 0` (heart disease recorded)

The original `num` column was retained for traceability but excluded
from the model input features.

### Target distribution

| Class | Observations | Percentage |
|---|---:|---:|
| No heart disease | 164 | 54.13% |
| Heart disease | 139 | 45.87% |

## 3. Data Quality and Exploratory Analysis

- Missing values were found in `ca` (4) and `thal` (2).
- No duplicate rows were identified.
- Numerical features were inspected using descriptive statistics
  and boxplots.
- Potential outliers were retained rather than removed automatically.
- Categorical variables were examined using frequency distributions.

### Feature groups

Numerical:
- age
- trestbps
- chol
- thalach
- oldpeak

Categorical:
- sex
- cp
- fbs
- restecg
- exang
- slope
- ca
- thal

## 4. Data Preprocessing

The dataset was divided using stratified sampling:

| Dataset | Observations |
|---|---:|
| Training | 181 |
| Validation | 61 |
| Testing | 61 |
| Total | 303 |

Preprocessing steps:

- Numerical missing values: median imputation.
- Numerical scaling: StandardScaler.
- Categorical missing values: most-frequent imputation.
- Categorical encoding: OneHotEncoder with unknown categories ignored.
- Preprocessing was fitted on the training data only.
- Validation and test data were transformed using the fitted preprocessor.

The processed dataset contained 28 features.

## 5. Machine Learning Models

Three classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier

### Validation performance

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 0.8525 | 0.8852 | 0.8361 |
| Precision | 0.8065 | 0.8621 | 0.8000 |
| Recall | 0.8929 | 0.8929 | 0.8571 |
| F1-score | 0.8475 | 0.8772 | 0.8276 |
| ROC-AUC | 0.9372 | 0.9426 | 0.9351 |
| Balanced accuracy | 0.8555 | 0.8858 | 0.8377 |
| PR-AUC | 0.9406 | 0.9461 | 0.9435 |

Random Forest was selected as the candidate model based on its
validation performance.

The validation set contained only 61 observations, so these estimates
should be interpreted cautiously.

## 6. Final Test Evaluation

The selected Random Forest model was evaluated on the untouched
61-observation test set.

### Final test metrics

| Metric | Result |
|---|---:|
| Accuracy | 0.8525 |
| Precision | 0.8519 |
| Recall | 0.8214 |
| F1-score | 0.8364 |
| ROC-AUC | 0.9416 |
| Balanced accuracy | 0.8501 |
| PR-AUC | 0.9362 |

### Test classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No heart disease | 0.85 | 0.88 | 0.87 | 33 |
| Heart disease | 0.85 | 0.82 | 0.84 | 28 |

Overall accuracy: 0.85 (85.25%).

### Confusion matrix

| | Predicted: No | Predicted: Yes |
|---|---:|---:|
| Actual: No | 29 | 4 |
| Actual: Yes | 5 | 23 |

The model correctly classified 29 negative and 23 positive observations.
It produced 4 false positives and 5 false negatives.

## 7. Feature Importance

Random Forest built-in feature importance identified the following
leading encoded features:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | categorical__cp_4.0 | 0.129800 |
| 2 | categorical__thal_3.0 | 0.108804 |
| 3 | categorical__ca_0.0 | 0.096008 |
| 4 | numerical__thalach | 0.086788 |
| 5 | categorical__thal_7.0 | 0.072558 |

These scores describe how the fitted model used its input features.
They do not establish causation or clinical importance.

## 8. SHAP Explainability

SHAP TreeExplainer was used to examine the Random Forest model.

- SHAP version: 0.54.1
- Test observations explained: 61
- Processed features: 28
- Explained output: positive class (heart disease)

The following visualizations were generated:

- SHAP summary plot
- SHAP feature importance bar plot
- SHAP dependence plot for `thalach`
- Individual SHAP waterfall plot

### Mean absolute SHAP importance

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | categorical__cp_4.0 | 0.075806 |
| 2 | categorical__thal_3.0 | 0.063418 |
| 3 | categorical__ca_0.0 | 0.062600 |
| 4 | categorical__thal_7.0 | 0.045666 |
| 5 | numerical__thalach | 0.034107 |
| 6 | categorical__exang_1.0 | 0.031284 |
| 7 | categorical__exang_0.0 | 0.029972 |
| 8 | numerical__oldpeak | 0.029803 |
| 9 | numerical__age | 0.021428 |
| 10 | categorical__sex_1.0 | 0.019204 |

SHAP values describe the contribution of features to this model's
predictions. They are not evidence of medical causation or individual
clinical risk.

## 9. Limitations

- The dataset contains only 303 observations.
- The final test set contains only 61 observations.
- The dataset is historical and represents a limited population.
- Performance estimates may vary with a different data split.
- The binary target combines original disease severity categories
  1 through 4 into one positive class.
- The model has not undergone external validation.
- No clinical validation or prospective testing has been performed.
- Model explanations do not establish causal relationships.

## 10. Conclusion

Among the three evaluated models, Random Forest achieved the strongest
validation results overall and was selected for final test evaluation.

On the held-out test set, it achieved 85.25% accuracy, 94.16% ROC-AUC,
and 82.14% recall for the positive class.

SHAP analysis provided additional insight into how the fitted model
used the encoded features when generating predictions.

These results demonstrate a machine learning workflow involving
data analysis, preprocessing, model comparison, evaluation, and
explainability. They do not demonstrate clinical readiness.

## 11. Educational Use Disclaimer

This project is a machine learning portfolio demonstration only.

It must not be used to diagnose heart disease, recommend treatment,
or replace professional medical assessment.
