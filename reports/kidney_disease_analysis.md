
# Kidney Disease Prediction – ML Analysis Report

## 1. Project Overview

This module explores machine-learning classification of chronic kidney
disease (CKD) using the UCI Chronic Kidney Disease dataset.

This is an educational machine-learning project, not a medical diagnostic
system or a clinically validated screening tool.

## 2. Dataset Information

- Dataset: Chronic Kidney Disease
- Source: UCI Machine Learning Repository
- UCI Dataset ID: 336
- DOI: 10.24432/C5G020
- URL: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
- Records: 400
- Input features: 24
- Target: class

Target encoding:
- 0 = Not CKD
- 1 = CKD

Original target labels were cleaned using string stripping because two
records contained a trailing tab character.

Final target distribution:
- CKD: 250 (62.5%)
- Not CKD: 150 (37.5%)

## 3. Data Quality and Preprocessing

The dataset contains substantial missing values, including:
- rbc: 38.00%
- rbcc: 32.75%
- wbcc: 26.50%
- pot: 22.00%
- sod: 21.75%

Whitespace inconsistencies in categorical values were cleaned.

No duplicate rows were identified.

Potentially unusual numerical values were inspected but not automatically
deleted or corrected because their validity could not be established from
the available source documentation.

The dataset contains 11 numerical and 13 categorical input features.
The sg, al and su features were treated as categorical in accordance with
the UCI variable documentation.

Preprocessing:
- Numerical features: median imputation and StandardScaler.
- Categorical features: most-frequent imputation and OneHotEncoder.
- Unknown categories: handled using handle_unknown='ignore'.

The preprocessing pipeline was fitted on training data only during model
evaluation.

## 4. Train, Validation and Test Split

Stratified split:
- Training: 240 records
- Validation: 80 records
- Test: 80 records

Each split retained the original target proportions.

## 5. Validation Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9875 | 1.0000 | 0.9800 | 0.9899 | 1.0000 | 1.0000 |
| Random Forest | 0.9875 | 0.9804 | 1.0000 | 0.9901 | 1.0000 | 1.0000 |
| XGBoost | 0.9875 | 0.9804 | 1.0000 | 0.9901 | 1.0000 | 1.0000 |

Random Forest was selected as the candidate model based on its validation
recall and F1-score, alongside its suitability for TreeSHAP explanations.

## 6. Final Test Evaluation – Random Forest

| Metric | Test result |
|---|---:|
| Accuracy | 0.9875 |
| Precision | 1.0000 |
| Recall | 0.9800 |
| F1-score | 0.9899 |
| ROC-AUC | 0.9993 |
| PR-AUC | 0.9996 |

Confusion matrix:

| Actual / Predicted | Not CKD | CKD |
|---|---:|---:|
| Not CKD | 30 | 0 |
| CKD | 1 | 49 |

The model correctly classified 79 of 80 test records.

## 7. Five-Fold Cross-Validation

Cross-validation was conducted on the training partition using a
stratified five-fold split and a pipeline that refitted preprocessing
within each fold.

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.9833 | 0.0156 |
| Precision | 0.9869 | 0.0161 |
| Recall | 0.9867 | 0.0163 |
| F1-score | 0.9867 | 0.0125 |
| ROC-AUC | 0.9978 | 0.0027 |
| PR-AUC | 0.9987 | 0.0016 |

These results indicate consistently high performance within this dataset.
They do not establish performance on independent populations.

## 8. Random Forest Feature Importance

Top features by built-in Random Forest importance:

1. numerical__hemo: 0.2056
2. numerical__pcv: 0.1525
3. numerical__sc: 0.1011
4. numerical__rbcc: 0.0934
5. categorical__htn_yes: 0.0628
6. categorical__al_0.0: 0.0535
7. categorical__dm_yes: 0.0419
8. numerical__bu: 0.0388
9. categorical__htn_no: 0.0379
10. categorical__dm_no: 0.0327

## 9. SHAP Explainability

SHAP TreeExplainer was applied to the selected Random Forest model.

- Test records explained: 80
- Processed features: 48
- Explained class: CKD (class 1)

Top features by mean absolute SHAP value:

1. numerical__hemo: 0.0951
2. numerical__pcv: 0.0711
3. numerical__sc: 0.0538
4. numerical__rbcc: 0.0418
5. categorical__al_0.0: 0.0355
6. categorical__htn_yes: 0.0349
7. categorical__dm_yes: 0.0276
8. categorical__dm_no: 0.0210
9. categorical__htn_no: 0.0206
10. numerical__bu: 0.0187

Visual explanations created:
- SHAP summary plot
- SHAP feature-importance bar plot
- Hemoglobin dependence plot
- Individual prediction waterfall plot

SHAP values describe how the fitted model uses features to generate
predictions. They do not establish causation or clinical importance.

## 10. Data and Model Limitations

- Only 400 records are available.
- The dataset was collected at one hospital over a relatively short period.
- There are substantial missing values.
- Some numerical values appear unusual and require source-level verification.
- Missingness patterns are associated with the target. A separate
  missingness-only model achieved ROC-AUC 0.8833 on the validation split.
- Very high model scores warrant further investigation for dataset-specific
  patterns and possible shortcut learning.
- The dataset is retrospective and does not demonstrate prospective
  screening performance.
- No external hospital or population validation has been performed.
- The validation and test samples are small, so their performance estimates
  have considerable uncertainty.

## 11. Conclusion

The Random Forest model achieved very high validation, test and
cross-validation scores on the UCI dataset.

The results should be interpreted as performance on a small,
dataset-specific educational classification task. Independent external
validation, source-data verification and clinical assessment would be
necessary before any real-world medical use.

## Disclaimer

MediPredict AI is an educational machine-learning project.
It is not intended to diagnose, treat, predict an individual's clinical
outcome, or replace qualified healthcare professionals.
