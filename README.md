# NucleiScope
### An educational study in machine-learning model comparison

NucleiScope explores how classical machine-learning classifiers perform on the **Breast Cancer Wisconsin Diagnostic** benchmark dataset. The repository contains the original research notebook and an interactive web interface for inspecting the experiment.

> **Research prototype only.** NucleiScope is not a medical device, screening service, diagnostic system, or substitute for professional medical care.

## Research question

How do Logistic Regression and Random Forest compare when classifying benign and malignant records, and how consistent are their results under stratified cross-validation?

## Dataset

- Source: Breast Cancer Wisconsin Diagnostic dataset distributed with scikit-learn
- Observations: 569
- Numerical input features: 30
- Class distribution: 357 benign and 212 malignant
- Target mapping: 0 = benign; 1 = malignant

## Method

- Stratified 80/20 train-test split (random_state=42)
- Stratified 5-fold cross-validation on the training partition
- Logistic Regression with StandardScaler in a scikit-learn Pipeline
- Random Forest with 200 estimators and balanced class weights
- Metrics: accuracy, malignant-class precision, malignant-class recall, F1-score, and ROC-AUC
- A Dummy Classifier baseline is included in the research notebook and saved evaluation results

## Interactive web application

The Streamlit app provides:
- A research overview with dataset information and metrics recalculated from the fixed split
- A prediction interface using held-out benchmark examples or a CSV containing all 30 required features
- A methods, limitations, and responsible-use section

The app runs the fitted scikit-learn models. It does not use fabricated prediction outputs. The malignant-class score is a model output for this dataset setup, **not a calibrated clinical risk estimate**.

### Run locally

Python 3.10 or newer is recommended.

1. Clone this repository.
2. Install the dependencies.
3. Start the Streamlit app.

\`\`\`bash
git clone https://github.com/kjrark/NucleiScope.git
cd NucleiScope
python -m pip install -r requirements.txt
streamlit run app.py
\`\`\`

Streamlit will print a local URL, usually http://localhost:8501.

### Deploy with Streamlit Community Cloud

1. Sign in to Streamlit Community Cloud with the GitHub account that can access this repository.
2. Create a new app and select kjrark/NucleiScope.
3. Set the branch to main and the main file path to app.py.
4. Deploy. The service will install packages from requirements.txt.

## Evaluation

The notebook and app use the same stratified split and evaluation definitions. The CSV files in the repository contain the saved results from the notebook run. Re-run the notebook to regenerate them after changing the research code.

The positive class for precision, recall, and F1 is **malignant (1)**. These are benchmark classification metrics, not clinical units or evidence of clinical benefit.

## Who benefits, and who could be harmed?

This project may benefit students and researchers learning how to compare classification models and interpret evaluation metrics. It could harm or mislead patients and non-specialists if a model output is interpreted as a diagnosis, screening result, or personal cancer-risk estimate. The interface therefore labels its outputs as educational model results and repeatedly states that it is not for clinical use.

## Limitations

- The dataset is relatively small and comes from a single benchmark source.
- No external validation, prospective study, clinical workflow evaluation, or clinician review has been performed.
- Performance may not generalize to other hospitals, populations, equipment, or measurement processes.
- Model probability outputs have not been established as calibrated clinical risks.
- The app is intended for research demonstration and education only.

## Repository contents

- app.py — Streamlit research interface
- NucleiScope_Research.ipynb — notebook with data loading, training, cross-validation, and test evaluation
- requirements.txt — Python dependencies
- cross_validation_results.csv — saved cross-validation results
- test_results.csv — saved held-out test results

## Author

Kenjiro Arkananta
