# NucleiScope
### An educational machine-learning research interface

NucleiScope is a hands-on research prototype for exploring classical machine-learning models on the **Breast Cancer Wisconsin Diagnostic** benchmark dataset. It combines the research notebook with a web application that lets visitors run a model on held-out benchmark records or on a correctly formatted CSV.

> **Research and education only.** NucleiScope is not a medical device, diagnostic system, screening service, or substitute for professional medical care.

## What you can do in the app

The application opens on **Try the model**, so the interactive experiment is immediately visible.

- **Run a held-out example:** choose a test-set record, select Logistic Regression or Random Forest, set a classification threshold, and run the model. The app then displays the model output, its malignant-class score, and the dataset's reference label for comparison.
- **Upload a CSV:** download a blank template or a three-row example, then upload a CSV containing the exact 30 feature columns. The app validates column names and numeric values before running predictions. Results can be downloaded as a CSV.
- **Explore model performance:** compare the Dummy Baseline, Logistic Regression, and Random Forest across stratified cross-validation and the fixed held-out test set. Adjust the test-set threshold and inspect the confusion matrix.
- **Explore the dataset:** view the class distribution and inspect feature distributions by benchmark class.
- **Read the methods and limitations:** review the split, models, metrics, intended benefits, possible harms, and limitations of this experiment.

The malignant-class score is a model output for class 1 in this dataset setup. It is **not** a calibrated clinical risk estimate or a personal probability of disease. The uploaded CSV is used for inference only; it does not retrain the models.

## Dataset

- Source: Breast Cancer Wisconsin Diagnostic dataset distributed with scikit-learn
- Observations: 569
- Numerical input features: 30
- Class distribution: 357 benign and 212 malignant
- Target mapping in this project: 0 = benign; 1 = malignant

The interactive sample selector uses the fixed held-out test partition. Its reference label is shown only after the model has produced an output; the reference label is not passed into the model as an input.

## Research method

- Stratified 80/20 train-test split with `random_state=42`
- Stratified 5-fold cross-validation on the training partition only
- Logistic Regression with `StandardScaler` in a scikit-learn Pipeline
- Random Forest with 200 trees, `random_state=42`, and balanced class weights
- Most-frequent-class Dummy Classifier as a baseline
- Metrics: accuracy, malignant-class precision, malignant-class recall, F1-score, and ROC-AUC
- Default classification threshold: 0.50; the interactive threshold control changes the class assignment, not the fitted model

## Run locally

Python 3.10 or newer is recommended.

1. Clone this repository.
2. Install the dependencies.
3. Start the Streamlit app.

```bash
git clone https://github.com/kjrark/NucleiScope.git
cd NucleiScope
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually http://localhost:8501.

## Deploy with Streamlit Community Cloud

1. Sign in to Streamlit Community Cloud with the GitHub account that can access this repository.
2. Create a new app and select `kjrark/NucleiScope`.
3. Set the branch to `main` and the main file path to `app.py`.
4. Deploy. The service installs the packages listed in `requirements.txt`.

The app source is maintained in GitHub. New commits to the connected branch are picked up by Streamlit Community Cloud and trigger an app update.

## Evaluation

The app recalculates the model results from the same fixed split and evaluation definitions used in the research notebook. The saved CSV files in the repository preserve the notebook's recorded results. Re-run the notebook to regenerate those result files after changing the research workflow.

The positive class for precision, recall, and F1 is **malignant (1)**. These are benchmark classification metrics, not clinical units or evidence of clinical benefit.

## Who may benefit, and who could be harmed?

This project may benefit students and researchers learning how to compare classification models, inspect data, and interpret evaluation metrics. It could mislead patients or non-specialists if a model output is interpreted as a diagnosis, screening result, or personal cancer-risk estimate. The interface therefore labels its outputs as educational model results and repeatedly states that it is not for clinical use.

## Limitations

- The dataset is relatively small and comes from a single benchmark source.
- No external validation, prospective study, clinical workflow evaluation, or clinician review has been performed.
- Performance may not generalize to other hospitals, populations, equipment, or measurement processes.
- Model probability outputs have not been established as calibrated clinical risks.
- Uploaded CSV files must follow the exact feature schema. Do not upload identifiable patient information.
- The app is intended for research demonstration and education only.

## Repository contents

- `app.py` — interactive Streamlit research interface
- `NucleiScope_Research.ipynb` — notebook with data loading, training, cross-validation, and test evaluation
- `requirements.txt` — Python dependencies
- `.streamlit/config.toml` — consistent dark interface theme
- `cross_validation_results.csv` — saved cross-validation results
- `test_results.csv` — saved held-out test results

## Author

Kenjiro Arkananta
