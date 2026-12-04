import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer

st.set_page_config(page_title="NucleiScope | Research Interface", page_icon="N", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&display=swap');
:root { --muted:#9aa8b8; --line:#263648; --panel:#101d2b; --accent:#75c9b3; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#0a1420; color:#e9edf2; }
[data-testid="stSidebar"] { background:#0d1926; border-right:1px solid var(--line); }
.block-container { padding-top:2.1rem; padding-bottom:3rem; max-width:1400px; }
h1,h2,h3 { letter-spacing:-.035em; color:#f2f5f8; }
.eyebrow { font-family:'DM Mono',monospace; color:var(--accent); font-size:.72rem; letter-spacing:.13em; }
.hero { border-bottom:1px solid var(--line); padding:1rem 0 1.6rem; margin-bottom:1.5rem; }
.hero p,.small-note { color:var(--muted); line-height:1.7; }
.hero p { max-width:780px; font-size:1rem; }
.small-note { font-size:.83rem; }
div[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); padding:1rem; border-radius:8px; }
.stButton>button { background:#75c9b3; color:#08151c; border:0; border-radius:5px; font-weight:700; min-height:2.7rem; }
.stButton>button:hover { background:#9adbc9; color:#08151c; }
.stDownloadButton>button { border:1px solid #496273; color:#dce5ec; background:#142434; border-radius:5px; }
hr { border-color:var(--line); }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_study():
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = (raw.target == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000))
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
        "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"
    }
    cv_rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        cv_rows.append({
            "Model": name, "Accuracy": scores["test_accuracy"].mean(),
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1-score": scores["test_f1"].mean(),
            "ROC-AUC": scores["test_roc_auc"].mean()
        })
    test_rows = []
    for name, model in models.items():
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        test_rows.append({
            "Model": name, "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob)
        })
    return X, y, X_test, models, pd.DataFrame(cv_rows), pd.DataFrame(test_rows)

X, y, X_test, models, cv_results, test_results = load_study()

with st.sidebar:
    st.markdown('<div class="eyebrow">NUCLEISCOPE / RESEARCH</div>', unsafe_allow_html=True)
    st.title("Workspace")
    page = st.radio("Section", ["Overview", "Interactive analysis", "Methods & limits"], label_visibility="collapsed")
    st.divider()
    st.caption("Breast Cancer Wisconsin Diagnostic")
    st.caption("569 observations · 30 numerical features")
    st.divider()
    st.markdown('<div class="small-note">Educational research prototype. Not intended for clinical use.</div>', unsafe_allow_html=True)

st.markdown('<div class="eyebrow">COMPUTATIONAL PATHOLOGY · MODEL COMPARISON</div>', unsafe_allow_html=True)
st.title("NucleiScope")
st.markdown('<div class="hero"><p>A transparent research interface for comparing classical machine-learning classifiers on the Wisconsin Diagnostic dataset. Explore model performance, inspect predictions, and review the limits of this experiment.</p></div>', unsafe_allow_html=True)

if page == "Overview":
    st.subheader("Study at a glance")
    a, b, c, d = st.columns(4)
    a.metric("Observations", f"{len(X):,}")
    b.metric("Input features", str(X.shape[1]))
    c.metric("Benign records", f"{int((y == 0).sum()):,}")
    d.metric("Malignant records", f"{int((y == 1).sum()):,}")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("### Cross-validation performance")
        st.caption("Mean scores across stratified 5-fold CV on the training partition.")
        st.dataframe(cv_results.set_index("Model").style.format("{:.3f}"), use_container_width=True)
    with right:
        st.markdown("### Held-out test comparison")
        st.caption("Fixed, stratified 20% test partition.")
        st.bar_chart(test_results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]], height=270)
    st.markdown("### Reading the results")
    st.markdown("""
- Precision and recall refer to the malignant class (label 1).
- Cross-validation is performed on the training partition; the held-out test set is kept separate.
- Model scores describe performance on this benchmark dataset only. They do not establish clinical validity or generalization to new populations.
""")
    st.info("Metrics are calculated when the application starts using the dataset and fixed research split.")

elif page == "Interactive analysis":
    st.subheader("Run a model prediction")
    st.write("Choose a held-out example or upload a CSV containing the 30 model input features.")
    st.warning("Research demonstration only. Outputs are model classifications, not medical findings or a diagnosis.")
    mode = st.radio("Input source", ["Held-out example", "Upload feature data"], horizontal=True)
    sample = None
    if mode == "Held-out example":
        ids = list(X_test.index)
        chosen = st.selectbox("Held-out example ID", ids)
        sample = X_test.loc[[chosen]].copy()
        st.caption("This example comes from the fixed test partition. Its reference label is not supplied to the model.")
        with st.expander("Inspect input measurements"):
            st.dataframe(sample.T.rename(columns={chosen: "Value"}), use_container_width=True)
    else:
        st.download_button(
            "Download CSV template", pd.DataFrame(columns=X.columns).to_csv(index=False).encode("utf-8"),
            file_name="nucleiscope_input_template.csv", mime="text/csv"
        )
        upload = st.file_uploader("Upload CSV with exact feature column names", type=["csv"])
        if upload is not None:
            try:
                incoming = pd.read_csv(upload)
                missing = [c for c in X.columns if c not in incoming.columns]
                extra = [c for c in incoming.columns if c not in X.columns]
                if missing or extra:
                    st.error(f"Column mismatch. Missing columns: {len(missing)}; unexpected columns: {len(extra)}. Use the template.")
                elif incoming.empty:
                    st.error("The uploaded file contains no rows.")
                else:
                    sample = incoming.loc[:, X.columns].apply(pd.to_numeric, errors="coerce")
                    if sample.isna().any().any() or not np.isfinite(sample.to_numpy()).all():
                        st.error("All 30 feature values must be valid finite numbers.")
                        sample = None
                    else:
                        st.caption(f"{len(sample)} row(s) ready for analysis.")
            except Exception as exc:
                st.error(f"Could not read this CSV: {exc}")
    chosen_model = st.selectbox("Model", list(models.keys()))
    if sample is not None and st.button("Run analysis", type="primary", use_container_width=True):
        model = models[chosen_model]
        prediction = model.predict(sample)
        probability = model.predict_proba(sample)[:, 1]
        output = pd.DataFrame({
            "Model output": ["Malignant-class output" if int(v) == 1 else "Benign-class output" for v in prediction],
            "Malignant-class score": probability
        })
        st.markdown("### Analysis output")
        st.dataframe(output.style.format({"Malignant-class score": "{:.1%}"}), use_container_width=True)
        st.caption("This is the model score for class 1 in this dataset setup, not a calibrated clinical risk estimate.")
        metric = test_results.loc[test_results["Model"] == chosen_model].iloc[0]
        x1, x2, x3 = st.columns(3)
        x1.metric("Held-out accuracy", f"{metric['Accuracy']:.1%}")
        x2.metric("Malignant recall", f"{metric['Recall']:.1%}")
        x3.metric("ROC-AUC", f"{metric['ROC-AUC']:.3f}")
        st.info("Do not use this output to make health decisions. The model has not been clinically validated and may fail on data from other settings.")

else:
    st.subheader("Methods")
    st.markdown("""
**Dataset.** Breast Cancer Wisconsin Diagnostic dataset distributed with scikit-learn: 569 observations and 30 numerical features. The target is mapped as 1 = malignant and 0 = benign.

**Partitioning.** Stratified 80/20 train/test split with random_state 42. Five-fold stratified cross-validation is performed on the training partition only.

**Models.** Logistic Regression with StandardScaler in a Pipeline, and Random Forest with 200 trees and balanced class weights. The research notebook also includes a Dummy Classifier baseline.

**Evaluation.** Accuracy, malignant-class precision, malignant-class recall, F1-score, and ROC-AUC.
""")
    st.subheader("Who benefits — and who could be harmed?")
    st.write("This prototype may benefit students and researchers learning how classification models are evaluated. It could mislead patients or non-specialists if its output is mistaken for a diagnosis, screening result, or reliable estimate of personal cancer risk. It is therefore presented strictly as an educational experiment.")
    st.subheader("Limitations")
    st.markdown("""
- The dataset is relatively small and comes from a single benchmark source.
- No external validation, prospective study, clinical workflow evaluation, or clinician review has been performed.
- Results may not generalize to different hospitals, populations, equipment, or measurement processes.
- Probability outputs are not presented as calibrated clinical risks.
- Uploaded data is processed in the app session and is not intentionally stored by this application.
""")
    st.subheader("Reproducibility")
    st.code("train_test_split(test_size=0.20, random_state=42, stratify=y)\nStratifiedKFold(n_splits=5, shuffle=True, random_state=42)", language="python")

st.divider()
st.markdown('<div class="small-note">NUCLEISCOPE · Educational machine-learning research · Python / scikit-learn / Streamlit · Not for clinical use.</div>', unsafe_allow_html=True)
