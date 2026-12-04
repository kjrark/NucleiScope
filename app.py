from __future__ import annotations

import hashlib
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, make_scorer,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="NucleiScope | Machine Learning Lab",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&display=swap');
    :root {
        --page:#0b1420; --panel:#111e2c; --panel-soft:#152536;
        --line:#29394a; --text:#edf2f6; --muted:#9eacba; --accent:#8ed4bd;
    }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:var(--page); color:var(--text); }
    .block-container { max-width:1380px; padding-top:1.7rem; padding-bottom:3.2rem; }
    h1,h2,h3 { color:var(--text); letter-spacing:-.035em; }
    h1 { font-weight:700; }
    p,li { line-height:1.65; }
    [data-testid="stSidebar"] { background:#0e1a27; border-right:1px solid var(--line); }
    .eyebrow { color:var(--accent); font-family:'DM Mono',monospace; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; }
    .lead { color:#b6c2cd; max-width:850px; line-height:1.75; font-size:1.02rem; }
    .topline { border-bottom:1px solid var(--line); padding-bottom:1.25rem; margin-bottom:1.35rem; }
    .section-intro { color:var(--muted); max-width:900px; margin-top:-.45rem; }
    .quiet { color:var(--muted); font-size:.86rem; }
    div[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-radius:9px; padding:.95rem 1rem; }
    div[data-testid="stMetricLabel"] { color:var(--muted); }
    div[data-testid="stMetricValue"] { color:var(--text); }
    .stButton>button,.stDownloadButton>button { border-radius:7px; min-height:2.65rem; font-weight:650; }
    .stButton>button[kind="primary"] { background:var(--accent); border:1px solid var(--accent); color:#09201c; }
    .stButton>button[kind="primary"]:hover { background:#b1e5d4; border-color:#b1e5d4; color:#09201c; }
    .stDownloadButton>button { background:var(--panel-soft); border:1px solid #496072; color:var(--text); }
    div[role="radiogroup"] { gap:.55rem; }
    div[role="radiogroup"] label { background:#132233; border:1px solid var(--line); padding:.45rem .75rem; border-radius:7px; }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:8px; }
    .stAlert { border-radius:8px; }
    hr { border-color:var(--line); }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
CANDIDATE_MODELS = ["Logistic Regression", "Random Forest"]


@st.cache_resource(show_spinner="Preparing the dataset and training the models...")
def load_study() -> dict[str, Any]:
    """Load the benchmark, create the fixed split, fit models, and evaluate them."""
    raw = load_breast_cancer()
    features = pd.DataFrame(raw.data, columns=raw.feature_names)
    # scikit-learn uses 0=malignant and 1=benign; this project maps 1=malignant.
    target = pd.Series((raw.target == 0).astype(int), index=features.index, name="target")
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, random_state=42, stratify=target
    )

    models = {
        "Dummy Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    cv_rows, test_rows = [], []
    test_probabilities = {}
    for name, model in models.items():
        cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        cv_rows.append({
            "Model": name,
            "Accuracy": cv_scores["test_accuracy"].mean(),
            "Precision": cv_scores["test_precision"].mean(),
            "Recall": cv_scores["test_recall"].mean(),
            "F1-score": cv_scores["test_f1"].mean(),
            "ROC-AUC": cv_scores["test_roc_auc"].mean(),
        })
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        test_probabilities[name] = probabilities
        test_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        })

    return {
        "X": features, "y": target,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "models": models,
        "cv_results": pd.DataFrame(cv_rows),
        "test_results": pd.DataFrame(test_rows),
        "test_probabilities": test_probabilities,
        "feature_names": list(features.columns),
    }


study = load_study()
X, y = study["X"], study["y"]
X_test, y_test = study["X_test"], study["y_test"]
models = study["models"]


def class_name(label: int) -> str:
    return "Malignant-class output" if int(label) == 1 else "Benign-class output"


def score_table(frame: pd.DataFrame):
    return frame.set_index("Model")[METRIC_COLUMNS].style.format("{:.3f}")


def explain_feature(feature_name: str) -> str:
    if feature_name.startswith("mean "):
        return "Mean: the average value of this measured cell-nucleus characteristic."
    if feature_name.startswith("worst "):
        return "Worst: the largest or most extreme value recorded for this characteristic."
    if feature_name.endswith(" error"):
        return "Error: a measure of variation in this characteristic."
    return "A numerical measurement describing a cell-nucleus characteristic."


def validate_upload(uploaded_file: Any) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate an uploaded CSV without guessing column names or values."""
    try:
        incoming = pd.read_csv(uploaded_file)
    except Exception:
        return None, ["The file could not be read as a CSV. Please use the provided template."]
    if incoming.empty:
        return None, ["The CSV has a header but contains no data rows."]
    if len(incoming) > 5000:
        return None, ["Please upload no more than 5,000 rows at a time."]
    if incoming.columns.duplicated().any():
        return None, ["The CSV contains duplicate column names. Each feature name must appear once."]

    expected = study["feature_names"]
    missing = [col for col in expected if col not in incoming.columns]
    unexpected = [col for col in incoming.columns if col not in expected]
    if missing or unexpected:
        errors = []
        if missing:
            errors.append(f"Missing required columns ({len(missing)}): {', '.join(missing[:4])}{' …' if len(missing) > 4 else ''}")
        if unexpected:
            errors.append(f"Unexpected columns ({len(unexpected)}): {', '.join(map(str, unexpected[:4]))}{' …' if len(unexpected) > 4 else ''}")
        errors.append("Column names must match the downloaded template exactly. Do not include a target/diagnosis column.")
        return None, errors

    numeric = incoming.loc[:, expected].apply(pd.to_numeric, errors="coerce")
    invalid_count = int(numeric.isna().sum().sum())
    if invalid_count:
        return None, [f"Found {invalid_count} empty or non-numeric cell(s). Every feature value must be a finite number."]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        return None, ["The CSV contains an infinite or otherwise invalid numeric value."]
    return numeric.astype(float), []


# The main navigation stays visible instead of hiding the interactive tool in a sidebar.
nav = st.radio(
    "Main navigation",
    ["Try the model", "Model performance", "Explore the dataset", "Methods & limits"],
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation",
)

st.markdown('<div class="eyebrow">COMPUTATIONAL PATHOLOGY · EDUCATIONAL RESEARCH</div>', unsafe_allow_html=True)
st.title("NucleiScope")
st.markdown(
    '<div class="topline"><p class="lead">A hands-on research interface for exploring how two machine-learning classifiers behave on the Breast Cancer Wisconsin Diagnostic benchmark. Choose a held-out example, run a model, and inspect the result.</p></div>',
    unsafe_allow_html=True,
)

if nav == "Try the model":
    st.subheader("Run an experiment")
    st.markdown(
        '<p class="section-intro">Start with a sample the models did not see during training, or upload a CSV with the 30 required measurements. No coding is needed.</p>',
        unsafe_allow_html=True,
    )
    st.warning(
        "Educational experiment only. This model is not a medical test and must not be used to diagnose, screen, or make health decisions."
    )
    input_source = st.radio(
        "Choose your data",
        ["Use a test-set sample", "Upload my own CSV"],
        horizontal=True,
        key="input_source",
    )

    if input_source == "Use a test-set sample":
        st.markdown("#### 1 · Choose an example")
        st.caption("These records come from the fixed 20% test partition. They were held out from model training.")
        with st.form("sample_prediction_form"):
            col_a, col_b = st.columns([1.2, 1])
            with col_a:
                sample_id = st.selectbox(
                    "Test record",
                    options=list(X_test.index),
                    format_func=lambda value: f"Record {int(value) + 1:03d}",
                )
                model_name = st.selectbox("Model", CANDIDATE_MODELS)
            with col_b:
                threshold = st.slider(
                    "Classification threshold", 0.10, 0.90, 0.50, 0.05,
                    help="The output is malignant when the model score is at or above this threshold. The model itself is not retrained.",
                )
                st.markdown(
                    '<div class="quiet">Default threshold: 0.50. Changing it changes the class label, not the underlying model score.</div>',
                    unsafe_allow_html=True,
                )
            run_sample = st.form_submit_button(
                "Run model on this sample", type="primary", use_container_width=True
            )

        if run_sample:
            row = X_test.loc[[sample_id]]
            malignant_score = float(models[model_name].predict_proba(row)[0, 1])
            predicted = int(malignant_score >= threshold)
            reference = int(y_test.loc[sample_id])
            st.markdown("#### 2 · Read the result")
            result_cols = st.columns(3)
            result_cols[0].metric("Model output", class_name(predicted))
            result_cols[1].metric("Malignant-class model score", f"{malignant_score:.1%}")
            result_cols[2].metric("Dataset reference label", class_name(reference))
            if predicted == reference:
                st.success("For this held-out benchmark example, the model output matches the dataset reference label.")
            else:
                st.info("For this held-out benchmark example, the model output differs from the dataset reference label. This is one example, not a measure of overall performance.")
            st.caption(
                "The score is the model's output for class 1 (malignant) in this dataset setup. It is not a calibrated clinical risk or a personal probability of disease."
            )
            with st.expander("Inspect the 30 input measurements"):
                st.dataframe(row.T.rename(columns={sample_id: "Feature value"}), use_container_width=True)

        with st.expander("What am I doing here?"):
            st.markdown(
                "1. Choose one record from the held-out test set.\n"
                "2. Select Logistic Regression or Random Forest.\n"
                "3. Run the model and compare its output with the known benchmark label.\n\n"
                "The reference label is only shown after the model has made its prediction. It is not passed into the model."
            )

    else:
        st.markdown("#### 1 · Prepare your CSV")
        st.markdown(
            "Your file must contain **exactly the 30 feature columns** from the template. Each row is one record. Do not add a diagnosis, target, or label column."
        )
        blank_template = pd.DataFrame(columns=study["feature_names"])
        example_template = X_test.iloc[:3].copy()
        dl_a, dl_b = st.columns(2)
        with dl_a:
            st.download_button(
                "Download blank CSV template",
                blank_template.to_csv(index=False).encode("utf-8"),
                file_name="nucleiscope_blank_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl_b:
            st.download_button(
                "Download 3-row example CSV",
                example_template.to_csv(index=False).encode("utf-8"),
                file_name="nucleiscope_example_data.csv",
                mime="text/csv",
                use_container_width=True,
            )
        uploaded = st.file_uploader(
            "Upload feature data (.csv)", type=["csv"],
            help="Maximum 5,000 rows. The app requires exact feature names and numeric values.",
            key="feature_csv_upload",
        )

        if uploaded is not None:
            signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.session_state.get("upload_signature") != signature:
                st.session_state["upload_signature"] = signature
                st.session_state.pop("upload_predictions", None)
            parsed, validation_errors = validate_upload(uploaded)
            if validation_errors:
                for error in validation_errors:
                    st.error(error)
            elif parsed is not None:
                st.success(f"File accepted: {len(parsed):,} row(s) and all 30 required features are valid.")
                with st.expander("Preview uploaded measurements"):
                    st.dataframe(parsed.head(5), use_container_width=True)
                control_a, control_b = st.columns(2)
                with control_a:
                    upload_model_name = st.selectbox("Model for uploaded data", CANDIDATE_MODELS, key="upload_model")
                with control_b:
                    upload_threshold = st.slider(
                        "Classification threshold for upload", 0.10, 0.90, 0.50, 0.05,
                        key="upload_threshold",
                    )
                if st.button("Run predictions on uploaded data", type="primary", use_container_width=True):
                    probabilities = models[upload_model_name].predict_proba(parsed)[:, 1]
                    predictions = (probabilities >= upload_threshold).astype(int)
                    output = pd.DataFrame({
                        "Record": np.arange(1, len(parsed) + 1),
                        "Model output": [class_name(value) for value in predictions],
                        "Malignant-class model score": probabilities,
                    })
                    st.session_state["upload_predictions"] = {
                        "signature": signature, "model": upload_model_name,
                        "threshold": upload_threshold, "output": output,
                    }

                saved = st.session_state.get("upload_predictions")
                if saved and saved.get("signature") == signature:
                    output = saved["output"]
                    st.markdown("#### 2 · Prediction results")
                    counts = output["Model output"].value_counts()
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Records processed", f"{len(output):,}")
                    m2.metric("Malignant-class outputs", f"{int(counts.get('Malignant-class output', 0)):,}")
                    m3.metric("Benign-class outputs", f"{int(counts.get('Benign-class output', 0)):,}")
                    st.dataframe(
                        output.style.format({"Malignant-class model score": "{:.1%}"}),
                        use_container_width=True, hide_index=True,
                    )
                    st.download_button(
                        "Download prediction results",
                        output.to_csv(index=False).encode("utf-8"),
                        file_name="nucleiscope_predictions.csv", mime="text/csv",
                    )
                    st.caption(
                        f"Model: {saved['model']} · Threshold: {saved['threshold']:.2f}. The score is a model output, not a calibrated clinical risk estimate."
                    )
        st.info(
            "Uploaded files are processed in this app session. This application code does not intentionally save uploaded files to a database or repository. Do not upload identifiable patient information."
        )

elif nav == "Model performance":
    st.subheader("How well did the models perform?")
    st.markdown(
        '<p class="section-intro">The scores below are calculated from the fixed research split. Cross-validation uses only the training partition; the separate test partition is used for the final comparison.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Cross-validation · training partition")
    st.caption("Mean score across five stratified folds. Positive class for precision, recall, and F1 is malignant (1).")
    st.dataframe(score_table(study["cv_results"]), use_container_width=True)
    st.markdown("#### Held-out test set")
    st.caption("Scores on the same fixed 20% test partition. The threshold is 0.50 for this comparison.")
    st.dataframe(score_table(study["test_results"]), use_container_width=True)
    st.bar_chart(study["test_results"].set_index("Model")[METRIC_COLUMNS], height=300)

    st.divider()
    st.markdown("#### Explore the confusion matrix")
    cm_model = st.selectbox("Choose a model", CANDIDATE_MODELS, key="cm_model")
    cm_threshold = st.slider("Test-set classification threshold", 0.10, 0.90, 0.50, 0.05, key="cm_threshold")
    cm_predictions = (study["test_probabilities"][cm_model] >= cm_threshold).astype(int)
    matrix = confusion_matrix(y_test, cm_predictions, labels=[0, 1])
    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual benign", "Actual malignant"],
        columns=["Predicted benign", "Predicted malignant"],
    )
    st.dataframe(matrix_df, use_container_width=True)
    tn, fp, fn, tp = matrix.ravel()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Correct benign", int(tn))
    c2.metric("Benign flagged malignant", int(fp))
    c3.metric("Malignant missed", int(fn))
    c4.metric("Correct malignant", int(tp))
    st.caption("Rows are the dataset reference labels; columns are model outputs. Changing the threshold changes the class assignments, not the trained model.")
    with st.expander("What do these metrics mean?"):
        st.markdown(
            "- **Accuracy:** share of all records classified correctly.\n"
            "- **Precision:** among records predicted malignant, the share whose reference label is malignant.\n"
            "- **Recall:** among malignant records in the dataset, the share the model identified.\n"
            "- **F1-score:** a combined measure of precision and recall.\n"
            "- **ROC-AUC:** how well the model ranks malignant records above benign records across thresholds.\n\n"
            "No single metric tells the full story. These are benchmark results, not evidence that the model is safe for clinical use."
        )

elif nav == "Explore the dataset":
    st.subheader("Explore the benchmark data")
    st.markdown(
        '<p class="section-intro">See the class distribution, inspect the 30 numerical measurements, and compare how one selected feature is distributed across the two benchmark classes.</p>',
        unsafe_allow_html=True,
    )
    benign_count, malignant_count = int((y == 0).sum()), int((y == 1).sum())
    d1, d2, d3 = st.columns(3)
    d1.metric("Total records", f"{len(X):,}")
    d2.metric("Benign reference labels", f"{benign_count:,}")
    d3.metric("Malignant reference labels", f"{malignant_count:,}")
    st.markdown("#### Class distribution")
    st.bar_chart(pd.DataFrame({"Records": [benign_count, malignant_count]}, index=["Benign", "Malignant"]))

    st.markdown("#### Feature explorer")
    selected_feature = st.selectbox("Choose one feature", study["feature_names"])
    st.caption(explain_feature(selected_feature))
    feature_frame = X[[selected_feature]].copy()
    feature_frame["Reference class"] = y.map({0: "Benign", 1: "Malignant"})
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for group_name, group_data in feature_frame.groupby("Reference class", sort=True):
        ax.hist(group_data[selected_feature], bins=22, alpha=0.58, label=group_name)
    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Number of records")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    with st.expander("Preview dataset records"):
        preview = X.head(12).copy()
        preview.insert(0, "Reference class", y.head(12).map({0: "Benign", 1: "Malignant"}))
        st.dataframe(preview, use_container_width=True)
    st.caption("Dataset: Breast Cancer Wisconsin Diagnostic, distributed with scikit-learn. The reference labels are benchmark labels, not new diagnoses.")

else:
    st.subheader("Methods, definitions & responsible use")
    st.markdown(
        '<p class="section-intro">This page explains what the app does, where its numbers come from, and what should not be inferred from them.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Study design")
    st.markdown(
        "- **Dataset:** Breast Cancer Wisconsin Diagnostic, distributed with scikit-learn. It contains 569 records and 30 numerical features.\n"
        "- **Target mapping:** 0 = benign and 1 = malignant. The positive class is malignant.\n"
        "- **Partition:** stratified 80/20 train-test split with random_state=42.\n"
        "- **Cross-validation:** stratified 5-fold validation on the training partition only, with shuffling and random_state=42.\n"
        "- **Logistic Regression:** StandardScaler and LogisticRegression(max_iter=3000) in a pipeline.\n"
        "- **Random Forest:** 200 trees, random_state=42, and balanced class weights.\n"
        "- **Baseline:** a most-frequent-class Dummy Classifier, included for context in the benchmark comparison."
    )
    st.markdown("#### What happens when I click Run?")
    st.markdown(
        "The app loads the benchmark dataset, applies the fixed split, and fits the models on the training partition. When you select a held-out record or provide a valid CSV, the selected fitted model calculates a class-1 score. The decision threshold is then used to assign the displayed class. The uploaded CSV is not used to retrain the model."
    )
    st.markdown("#### Who may benefit, and who could be harmed?")
    st.markdown(
        "This prototype may help students and researchers learn about classification, test partitions, metrics, and model limitations. It could mislead patients or non-specialists if a model output is mistaken for a diagnosis, a screening result, or a reliable estimate of an individual's cancer risk."
    )
    st.markdown("#### Limitations")
    st.markdown(
        "- This is a relatively small benchmark dataset from a single source.\n"
        "- No external validation, prospective study, clinical workflow evaluation, or clinician review has been performed.\n"
        "- Performance may not generalize to other hospitals, populations, equipment, or measurement processes.\n"
        "- Model scores are not presented as calibrated clinical risks.\n"
        "- This application is an educational research prototype, not a medical device or diagnostic system."
    )
    st.markdown("#### Reproducibility")
    st.code(
        "train_test_split(test_size=0.20, random_state=42, stratify=y)\n"
        "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
        "classification threshold = 0.50 (default)",
        language="python",
    )

st.divider()
footer_left, footer_right = st.columns([2, 1])
with footer_left:
    st.markdown('<div class="eyebrow">NUCLEISCOPE · RESEARCH INTERFACE</div>', unsafe_allow_html=True)
    st.caption("Python · scikit-learn · Streamlit · Breast Cancer Wisconsin Diagnostic")
with footer_right:
    st.caption("Educational use only · Not for clinical use")
