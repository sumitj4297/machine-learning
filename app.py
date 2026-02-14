"""
Online Shoppers Purchasing Intention - Streamlit Web Application
=================================================================
Interactive ML dashboard demonstrating 6 classification models
trained on the UCI Online Shoppers Purchasing Intention Dataset.

App Features (as required by assignment):
  a. Dataset upload option (CSV) - for test data
  b. Model selection dropdown
  c. Display of evaluation metrics
  d. Confusion matrix and classification report
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os

import matplotlib
matplotlib.use('Agg')  # headless backend for Streamlit Cloud
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

# ── Page Configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="Shopper Intent Classifier",
    page_icon=":shopping_trolley:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1a5276;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #666;
        text-align: center;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Paths ───────────────────────────────────────────────────────
SAVED_DIR = 'model'

MODEL_FILES = {
    'Logistic Regression': 'logistic_regression.pkl',
    'Decision Tree': 'decision_tree.pkl',
    'K-Nearest Neighbors': 'k-nearest_neighbors.pkl',
    'Naive Bayes (Gaussian)': 'naive_bayes_gaussian.pkl',
    'Random Forest': 'random_forest.pkl',
    'XGBoost': 'xgboost.pkl'
}

CLASS_LABELS = ['No Purchase', 'Purchase']


# ── Cached Loaders ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Load all pre-trained models."""
    loaded = {}
    for name, filename in MODEL_FILES.items():
        path = os.path.join(SAVED_DIR, filename)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                loaded[name] = pickle.load(f)
    return loaded


@st.cache_resource
def load_scaler():
    """Load the fitted StandardScaler."""
    path = os.path.join(SAVED_DIR, 'scaler.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_results():
    """Load pre-computed evaluation results."""
    path = os.path.join(SAVED_DIR, 'results.json')
    with open(path, 'r') as f:
        return json.load(f)


@st.cache_data
def load_feature_names():
    """Load feature column names."""
    path = os.path.join(SAVED_DIR, 'feature_names.json')
    with open(path, 'r') as f:
        return json.load(f)


@st.cache_data
def load_dataset_info():
    """Load dataset metadata."""
    path = os.path.join(SAVED_DIR, 'dataset_info.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None


# ── Load All Artifacts ──────────────────────────────────────────
try:
    models = load_models()
    scaler = load_scaler()
    results = load_results()
    feature_names = load_feature_names()
    dataset_info = load_dataset_info()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.info("Please ensure all model files are present in the model/ directory.")
    st.stop()

if not models:
    st.error("No models could be loaded. Please retrain by running: python model/train_models.py")
    st.stop()


# ── Header ──────────────────────────────────────────────────────
st.markdown(
    '<p class="main-header">Online Shopper Purchase Prediction</p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="sub-header">Interactive ML Dashboard &mdash; 6 Classification Models on the '
    '<a href="https://archive.ics.uci.edu/dataset/468/online-shoppers-purchasing-intention-dataset" '
    'target="_blank">UCI Online Shoppers Dataset</a></p>',
    unsafe_allow_html=True
)


# ── Sidebar ─────────────────────────────────────────────────────
st.sidebar.header("Configuration")

# (b) Model selection dropdown [1 mark]
selected_model = st.sidebar.selectbox(
    "Select Classification Model",
    list(models.keys()),
    help="Choose a model to view its details in the 'Model Details' tab and use for predictions in 'Upload & Predict'."
)

st.sidebar.info(f"**Selected:** {selected_model}")

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Info")
if dataset_info:
    st.sidebar.markdown(f"""
- **Source:** UCI ML Repository
- **Instances:** {dataset_info['total_instances']:,}
- **Features:** {dataset_info['num_features']}
- **Task:** Binary Classification
- **Target:** Purchase (Revenue) vs No Purchase
""")

st.sidebar.markdown("---")
st.sidebar.caption(
    "Models: Logistic Regression, Decision Tree, KNN, "
    "Naive Bayes, Random Forest, XGBoost"
)

# ── Tabs ────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "Model Comparison",
    "Model Details",
    "Upload & Predict"
])


# ═══════════════════════════════════════════════════════════════
# TAB 1: Model Comparison  — (c) Display of evaluation metrics
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.header("Model Performance Comparison")
    st.markdown(
        "All 6 models evaluated on the **same hold-out test set** "
        "(20% of the dataset, stratified split)."
    )

    # Build comparison DataFrame
    rows = []
    for model_name, res in results.items():
        row = {'Model': model_name}
        row.update(res['metrics'])
        rows.append(row)
    df_cmp = pd.DataFrame(rows).set_index('Model')

    # (c) Display metrics table with selected model highlighted
    def highlight_selected(row):
        if row.name == selected_model:
            return ['background-color: #fff3cd'] * len(row)
        return [''] * len(row)

    st.dataframe(
        df_cmp.style
        .apply(highlight_selected, axis=1)
        .highlight_max(axis=0, props='color: #155724; font-weight: bold')
        .highlight_min(axis=0, props='color: #721c24')
        .format("{:.4f}"),
        use_container_width=True,
        height=280
    )
    st.caption("Bold green text = best | Red text = worst | Yellow row = selected model")

    # Bar chart comparison
    st.subheader("Visual Comparison")
    fig, ax = plt.subplots(figsize=(14, 6))
    x_pos = np.arange(len(df_cmp.index))
    bar_width = 0.12
    metric_cols = df_cmp.columns.tolist()
    palette = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc948']

    for i, (metric, color) in enumerate(zip(metric_cols, palette)):
        ax.bar(x_pos + i * bar_width, df_cmp[metric], bar_width,
               label=metric, color=color)

    ax.set_xticks(x_pos + bar_width * (len(metric_cols) - 1) / 2)
    ax.set_xticklabels(df_cmp.index, rotation=25, ha='right', fontsize=10)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('All Models - Metric Comparison', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Best model per metric
    st.subheader("Best Model per Metric")
    best_cols = st.columns(3)
    for idx, metric in enumerate(metric_cols):
        best_model = df_cmp[metric].idxmax()
        best_val = df_cmp[metric].max()
        best_cols[idx % 3].success(f"**{metric}**: {best_model} ({best_val:.4f})")


# ═══════════════════════════════════════════════════════════════
# TAB 2: Individual Model  — (c) metrics + (d) confusion matrix
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.header(f"Model: {selected_model}")
    st.caption("Change the model using the dropdown in the sidebar to view different results.")
    st.markdown("---")

    model_metrics = results[selected_model]['metrics']

    # (c) Display evaluation metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{model_metrics['Accuracy']:.4f}")
    col2.metric("AUC Score", f"{model_metrics['AUC']:.4f}")
    col3.metric("Precision", f"{model_metrics['Precision']:.4f}")

    col4, col5, col6 = st.columns(3)
    col4.metric("Recall", f"{model_metrics['Recall']:.4f}")
    col5.metric("F1 Score", f"{model_metrics['F1 Score']:.4f}")
    col6.metric("MCC Score", f"{model_metrics['MCC']:.4f}")

    st.markdown("---")

    left_col, right_col = st.columns(2)

    # (d) Confusion Matrix
    with left_col:
        st.subheader("Confusion Matrix")
        cm = np.array(results[selected_model]['confusion_matrix'])
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            linewidths=0.5
        )
        ax_cm.set_xlabel('Predicted Label', fontsize=11)
        ax_cm.set_ylabel('True Label', fontsize=11)
        ax_cm.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    # (d) Classification Report
    with right_col:
        st.subheader("Classification Report")
        report = results[selected_model]['classification_report']
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(
            report_df.style.format("{:.4f}"),
            use_container_width=True,
            height=280
        )

    # Horizontal bar chart of this model's metrics
    st.subheader("Metrics Overview")
    fig_bar, ax_bar = plt.subplots(figsize=(10, 4))
    m_names = list(model_metrics.keys())
    m_vals = list(model_metrics.values())
    bar_colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc948']
    bars = ax_bar.barh(m_names, m_vals, color=bar_colors, edgecolor='white')
    for bar, val in zip(bars, m_vals):
        ax_bar.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=10)
    ax_bar.set_xlim(0, 1.15)
    ax_bar.set_title(f'{selected_model} - All Metric Scores', fontsize=13, fontweight='bold')
    ax_bar.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_bar)
    plt.close(fig_bar)


# ═══════════════════════════════════════════════════════════════
# TAB 3: Upload & Predict  — (a) Dataset upload option (CSV)
# ═══════════════════════════════════════════════════════════════
with tab3:
    st.header("Upload Test Data & Predict")

    st.info(
        f"Upload a **CSV file** with the following **{len(feature_names)} feature columns**:\n\n"
        f"`{', '.join(feature_names)}`\n\n"
        "Optionally include a **`Revenue`** column (0 or 1) to compute evaluation metrics."
    )

    # Download sample test data
    sample_path = os.path.join(SAVED_DIR, 'test_data.csv')
    if os.path.exists(sample_path):
        with open(sample_path, 'r') as f:
            sample_csv = f.read()
        st.download_button(
            label="Download Sample Test CSV",
            data=sample_csv,
            file_name="sample_test_data.csv",
            mime="text/csv",
            help="Download the test split to try out the upload feature."
        )

    # (a) File upload
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload test data for prediction."
    )

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.success(f"Uploaded successfully — **{data.shape[0]} rows, {data.shape[1]} columns**")

            st.write("**Data Preview:**")
            st.dataframe(data.head(10), use_container_width=True)

            # Validate required columns
            missing = [c for c in feature_names if c not in data.columns]
            if missing:
                st.error(f"Missing required feature columns: **{missing}**")
                st.stop()

            has_target = 'Revenue' in data.columns

            # Prepare features and scale
            X_upload = data[feature_names]
            X_scaled = scaler.transform(X_upload)

            # Get predictions from selected model
            model = models[selected_model]
            preds = model.predict(X_scaled)
            probs = model.predict_proba(X_scaled)[:, 1]

            # Build output
            out_df = data.copy()
            out_df['Prediction'] = preds
            out_df['Prediction_Label'] = out_df['Prediction'].map(
                {0: 'No Purchase', 1: 'Purchase'}
            )
            out_df['Probability_Purchase'] = np.round(probs, 4)

            st.markdown("---")
            st.subheader(f"Predictions — {selected_model}")
            st.dataframe(out_df, use_container_width=True)

            # If target column exists, show evaluation metrics
            if has_target:
                y_true = data['Revenue']
                st.markdown("---")
                st.subheader("Evaluation on Uploaded Data")

                # (c) Metrics display
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{accuracy_score(y_true, preds):.4f}")
                c2.metric("AUC Score", f"{roc_auc_score(y_true, probs):.4f}")
                c3.metric("Precision", f"{precision_score(y_true, preds, zero_division=0):.4f}")

                c4, c5, c6 = st.columns(3)
                c4.metric("Recall", f"{recall_score(y_true, preds, zero_division=0):.4f}")
                c5.metric("F1 Score", f"{f1_score(y_true, preds, zero_division=0):.4f}")
                c6.metric("MCC Score", f"{matthews_corrcoef(y_true, preds):.4f}")

                # (d) Confusion matrix on uploaded data
                lc, rc = st.columns(2)
                with lc:
                    st.subheader("Confusion Matrix")
                    cm_up = confusion_matrix(y_true, preds)
                    fig_up, ax_up = plt.subplots(figsize=(5, 4))
                    sns.heatmap(
                        cm_up, annot=True, fmt='d', cmap='Blues', ax=ax_up,
                        xticklabels=CLASS_LABELS,
                        yticklabels=CLASS_LABELS,
                        linewidths=0.5
                    )
                    ax_up.set_xlabel('Predicted Label')
                    ax_up.set_ylabel('True Label')
                    ax_up.set_title(f'Confusion Matrix — {selected_model}')
                    plt.tight_layout()
                    st.pyplot(fig_up)
                    plt.close(fig_up)

                with rc:
                    st.subheader("Classification Report")
                    rpt = classification_report(y_true, preds, output_dict=True)
                    rpt_df = pd.DataFrame(rpt).transpose()
                    st.dataframe(
                        rpt_df.style.format("{:.4f}"),
                        use_container_width=True,
                        height=250
                    )

            # Download predictions
            csv_out = out_df.to_csv(index=False)
            st.download_button(
                label="Download Predictions CSV",
                data=csv_out,
                file_name="predictions.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Error processing uploaded file: {str(e)}")
            st.info(
                f"Ensure your CSV contains these columns: "
                f"{', '.join(feature_names)}"
            )


# ── Footer ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#999; font-size:0.85rem;'>"
    "Online Shopper Purchase Prediction | ML Assignment 2 | "
    "BITS Pilani — M.Tech (AIML/DSE) | Built with Streamlit"
    "</div>",
    unsafe_allow_html=True
)
