# NucleiScope
### Comparing Machine Learning Models for Breast Cancer Classification

## About the Project
NucleiScope is an educational machine learning research project that compares different classification models using the Breast Cancer Wisconsin Diagnostic dataset.

The project investigates how Logistic Regression and Random Forest perform compared with a Dummy Classifier baseline, with a focus on predictive performance, reliability, and model limitations.

## Research Question
How do different machine learning models compare in classifying benign and malignant breast cancer samples, and how reliable are their predictions under cross-validation?

## Dataset
- Source: Scikit-learn Breast Cancer Wisconsin Diagnostic dataset
- Samples: 569
- Features: 30 numerical features
- Classes: 357 benign and 212 malignant

## Methodology
- 80/20 stratified train-test split
- 5-fold stratified cross-validation on the training set
- Models: Dummy Classifier, Logistic Regression, and Random Forest
- Evaluation metrics: Accuracy, Precision, Recall, F1-score, and ROC-AUC

## Test Results
| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.6316 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 |
| Random Forest | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9960 |

## Key Findings
Both machine learning models achieved higher test accuracy than the baseline. Logistic Regression achieved higher malignant-class recall in this test split, while Random Forest achieved higher precision. These results illustrate why model evaluation should consider multiple metrics rather than accuracy alone.

## Limitations and Responsible Use
This project is an educational experiment, not a medical diagnostic tool. The dataset is relatively small, and the results do not establish clinical validity or real-world diagnostic reliability. Further testing with independent datasets and expert review would be necessary before any clinical application.

## Tools and Technologies
Python, Google Colab, Scikit-learn, Pandas, NumPy, and Matplotlib.

## Reproducibility
The notebook contains the code for data loading, model training, cross-validation, and test evaluation. Random states are fixed to support reproducibility.

## Author
Kenjiro Arkananta
