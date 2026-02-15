"""
Heart Disease Classification - Streamlit Web Application
ML Assignment 2 - BITS Pilani M.Tech (AIML/DSE)

Models: Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest, XGBoost
Dataset: Heart Disease UCI Dataset
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)
import warnings
import gc

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Heart Disease Classification",
    page_icon="<3",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">Heart Disease Classification</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">ML Assignment 2 - Comparing 6 Classification Models</p>', unsafe_allow_html=True)
st.markdown("---")


@st.cache_data
def preprocess_data(df):
    """Preprocess the uploaded dataset"""
    data = df.copy()

    # Drop id and dataset columns if present
    cols_to_drop = ['id', 'dataset']
    for col in cols_to_drop:
        if col in data.columns:
            data = data.drop(col, axis=1)

    # Handle target column
    if 'num' in data.columns:
        data['target'] = (data['num'] > 0).astype(int)
        data = data.drop('num', axis=1)

    # Drop rows with missing values
    data = data.dropna()

    # Encode categorical variables
    le = LabelEncoder()
    categorical_cols = data.select_dtypes(include=['object', 'bool']).columns
    for col in categorical_cols:
        if col != 'target':
            data[col] = le.fit_transform(data[col].astype(str))

    return data


def get_model(model_name):
    """Return the selected classification model"""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=42,
                                  use_label_encoder=False, eval_metric='logloss', n_jobs=-1)
    }
    return models[model_name]


def calculate_metrics(y_true, y_pred, y_prob=None):
    """Calculate all evaluation metrics"""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'MCC': matthews_corrcoef(y_true, y_pred)
    }

    if y_prob is not None:
        try:
            if len(y_prob.shape) > 1:
                metrics['AUC'] = roc_auc_score(y_true, y_prob[:, 1])
            else:
                metrics['AUC'] = roc_auc_score(y_true, y_prob)
        except:
            metrics['AUC'] = 0.0
    else:
        metrics['AUC'] = 0.0

    return metrics


def plot_confusion_matrix(cm, model_name):
    """Create confusion matrix plot"""
    plt.close('all')
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'],
                annot_kws={"size": 14})
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14)
    plt.tight_layout()
    return fig


def plot_comparison_chart(results_df):
    """Create bar chart comparing all models"""
    plt.close('all')
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics_to_plot = ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']
    x = np.arange(len(results_df))
    width = 0.12

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    for i, metric in enumerate(metrics_to_plot):
        ax.bar(x + i * width, results_df[metric], width, label=metric, color=colors[i])

    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14)
    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    return fig


# Sidebar
st.sidebar.header("Data Upload")
uploaded_file = st.sidebar.file_uploader(
    "Upload Heart Disease CSV file",
    type=['csv'],
    help="Upload test data in CSV format"
)

st.sidebar.header("Model Selection")
model_options = ['Logistic Regression', 'Decision Tree', 'KNN',
                 'Naive Bayes', 'Random Forest', 'XGBoost']
selected_model = st.sidebar.selectbox(
    "Select Classification Model",
    model_options,
    help="Choose a model to train and evaluate"
)

# Main content
if uploaded_file is not None:
    # Load and preprocess data
    raw_data = pd.read_csv(uploaded_file)
    data = preprocess_data(raw_data)

    st.sidebar.success("Data uploaded successfully!")

    # Dataset Information
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Dataset Information")
        st.write(f"**Total Samples:** {data.shape[0]}")
        st.write(f"**Total Features:** {data.shape[1] - 1}")
        st.write("**Target Distribution:**")
        target_counts = data['target'].value_counts()
        st.write(f"- No Disease (0): {target_counts.get(0, 0)}")
        st.write(f"- Disease (1): {target_counts.get(1, 0)}")

    with col2:
        st.subheader("Data Preview")
        st.dataframe(data.head(10), use_container_width=True)

    st.markdown("---")

    # Single Model Training
    st.subheader(f"Train {selected_model}")

    if st.button("Train Selected Model", type="primary"):
        with st.spinner(f"Training {selected_model}..."):
            # Prepare data
            X = data.drop('target', axis=1)
            y = data['target']

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train model
            model = get_model(selected_model)
            model.fit(X_train_scaled, y_train)

            # Predictions
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled) if hasattr(model, 'predict_proba') else None

            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred, y_prob)
            cm = confusion_matrix(y_test, y_pred)

        st.success(f"{selected_model} trained successfully!")

        # Display Metrics
        st.subheader("Evaluation Metrics")
        metric_cols = st.columns(6)
        metric_names = ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']

        for i, metric in enumerate(metric_names):
            with metric_cols[i]:
                st.metric(label=metric, value=f"{metrics[metric]:.4f}")

        st.markdown("---")

        # Confusion Matrix and Classification Report
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Confusion Matrix")
            fig = plot_confusion_matrix(cm, selected_model)
            st.pyplot(fig)
            plt.close('all')

        with col2:
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True,
                                           target_names=['No Disease', 'Disease'])
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

        # Cleanup
        del model, X_train_scaled, X_test_scaled
        gc.collect()

    st.markdown("---")

    # Compare All Models
    st.subheader("Compare All Models")

    if st.button("Run All Models Comparison", type="secondary"):
        with st.spinner("Training all 6 models..."):
            X = data.drop('target', axis=1)
            y = data['target']

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            results = []
            progress_bar = st.progress(0)

            for idx, model_name in enumerate(model_options):
                model = get_model(model_name)
                model.fit(X_train_scaled, y_train)

                y_pred = model.predict(X_test_scaled)
                y_prob = model.predict_proba(X_test_scaled) if hasattr(model, 'predict_proba') else None

                metrics = calculate_metrics(y_test, y_pred, y_prob)
                metrics['Model'] = model_name
                results.append(metrics)

                progress_bar.progress((idx + 1) / len(model_options))

            results_df = pd.DataFrame(results)
            results_df = results_df[['Model', 'Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']]

        st.success("All models trained successfully!")

        # Display comparison table
        st.subheader("Model Comparison Table")
        st.dataframe(
            results_df.style.highlight_max(
                subset=['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC'],
                color='lightgreen'
            ).format({col: "{:.4f}" for col in ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']}),
            use_container_width=True
        )

        # Bar chart comparison
        st.subheader("Performance Comparison Chart")
        fig = plot_comparison_chart(results_df)
        st.pyplot(fig)
        plt.close('all')

        # Best model summary
        st.subheader("Best Model by Metric")
        best_models = {}
        for metric in ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']:
            best_idx = results_df[metric].idxmax()
            best_models[metric] = f"{results_df.loc[best_idx, 'Model']} ({results_df.loc[best_idx, metric]:.4f})"

        col1, col2, col3 = st.columns(3)
        with col1:
            st.write(f"**Best Accuracy:** {best_models['Accuracy']}")
            st.write(f"**Best AUC:** {best_models['AUC']}")
        with col2:
            st.write(f"**Best Precision:** {best_models['Precision']}")
            st.write(f"**Best Recall:** {best_models['Recall']}")
        with col3:
            st.write(f"**Best F1:** {best_models['F1']}")
            st.write(f"**Best MCC:** {best_models['MCC']}")

        # Cleanup
        gc.collect()

else:
    # Instructions when no file is uploaded
    st.info("Please upload a CSV file to get started.")

    st.markdown("### Dataset Requirements")
    st.markdown("""
    Upload the **Heart Disease UCI Dataset** with the following columns:

    | Column | Description |
    |--------|-------------|
    | age | Age in years |
    | sex | Sex (Male/Female) |
    | cp | Chest pain type |
    | trestbps | Resting blood pressure (mm Hg) |
    | chol | Serum cholesterol (mg/dl) |
    | fbs | Fasting blood sugar > 120 mg/dl |
    | restecg | Resting ECG results |
    | thalch | Maximum heart rate achieved |
    | exang | Exercise induced angina |
    | oldpeak | ST depression induced by exercise |
    | slope | Slope of peak exercise ST segment |
    | ca | Number of major vessels colored by fluoroscopy |
    | thal | Thalassemia type |
    | num | Target variable (0 = no disease, >0 = disease) |
    """)

    st.markdown("### Models Implemented")
    st.markdown("""
    1. **Logistic Regression** - Linear classification model
    2. **Decision Tree** - Tree-based classifier
    3. **K-Nearest Neighbors (KNN)** - Instance-based learning
    4. **Naive Bayes (Gaussian)** - Probabilistic classifier
    5. **Random Forest** - Ensemble of decision trees
    6. **XGBoost** - Gradient boosting ensemble
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p><strong>ML Assignment 2</strong> | BITS Pilani M.Tech (AIML/DSE)</p>
        <p>Dataset: Heart Disease UCI | Features: 13 | Instances: 920</p>
    </div>
    """,
    unsafe_allow_html=True
)
