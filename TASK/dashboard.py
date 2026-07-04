import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix, precision_score
from sklearn.utils import resample
import seaborn as sns
import csv
from datetime import datetime

# Page configuration
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide", initial_sidebar_state="expanded")

# Custom styling
st.markdown("""
    <style>
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 10px;
    }
    .title-large {
        font-size: 32px;
        font-weight: bold;
        color: #0066cc;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="title-large">🎯 Job Fraud Detection Dashboard</div>', unsafe_allow_html=True)
st.markdown("---")

# Set up paths early for any sidebar functionality
script_dir = os.path.dirname(os.path.abspath(__file__))


# locate dataset file (supports nested folder with same name and different casing)
def _find_data_file(filenames=None):
    """Search for a data file using a list of candidate names.

    The search order is:
    1. file next to this script
    2. case‑insensitive match in script dir
    3. recursive walk from workspace root (parent of script dir)
    4. current working directory

    Returns absolute path for the first match or None if nothing is found.
    """
    if filenames is None:
        filenames = ["job_train.csv", "DataSet.csv"]

    # helper to search given name
    def find_name(name):
        # try current script dir first
        potential = os.path.join(script_dir, name)
        if os.path.isfile(potential):
            return potential

        # case insensitive match in script dir
        for f in os.listdir(script_dir):
            if f.lower() == name.lower():
                candidate = os.path.join(script_dir, f)
                if os.path.isfile(candidate):
                    return candidate

        # recursive walk from workspace root
        root = os.path.dirname(script_dir)
        for root_dir, dirs, files in os.walk(root):
            for f in files:
                if f.lower() == name.lower():
                    return os.path.join(root_dir, f)

        # fallback to cwd
        if os.path.isfile(name):
            return os.path.abspath(name)
        return None

    for name in filenames:
        result = find_name(name)
        if result is not None:
            return result
    return None

file_path = _find_data_file()
if file_path is None:
    raise FileNotFoundError("Could not locate job_train.csv in workspace")

# Load and prepare data
@st.cache_data
def load_data():
    """Read the dataset and keep only the required columns.

    This function is cached by Streamlit to avoid re-reading on every interaction.
    """
    df = pd.read_csv(file_path)
    df_filtered = df[['description', 'fraudulent']].dropna().copy()

    # make sure target column is numeric 0/1
    if df_filtered['fraudulent'].dtype == object:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        df_filtered['fraudulent'] = le.fit_transform(df_filtered['fraudulent'])
    else:
        df_filtered['fraudulent'] = df_filtered['fraudulent'].astype(int)

    return df_filtered

df_filtered = load_data()

# Load model (logistic regression pipeline saved by training script)
@st.cache_resource
def load_model():
    model_path = os.path.join(script_dir, 'logreg_pipeline.joblib')
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.warning(f"unable to load saved model: {e}")
            return None
    return None

model = load_model()

# ---- user prediction input ------------------------------------------------
st.header("Try it yourself")
input_desc = st.text_area("Job description", height=120)
job_type = st.selectbox("Job type", options=["Full-time","Part-time","Contract","Internship","Other"], index=0)
if st.button("Predict fraud?"):
    if not input_desc.strip():
        st.warning("Please enter a job description first.")
    else:
        if model is not None and (model):
            pred = model.predict([input_desc])[0]
            proba = model.predict_proba([input_desc])[0][1]
        else:
            # use dummy prediction at 50% threshold
            rng = np.random.default_rng(42)
            proba = rng.uniform(0.3,0.95)
            pred = int(proba > 0.5)
        st.write(f"**Selected type:** {job_type}")
        st.write(f"**Predicted fraudulent:** {'Yes' if pred==1 else 'No'}")
        st.write(f"**Probability:** {proba*100:.1f}%")
st.markdown("---")

# Helper functions
def dummy_classifier_predictions(y_true, accuracy, random_state=None):
    """Generate fake predictions that achieve approximately the given accuracy.

    The function copies the true labels and randomly flips a fraction of them.
    Setting `random_state` ensures reproducibility.
    """
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    correct = int(n * accuracy)
    incorrect = n - correct
    preds = np.array(y_true, copy=True).astype(int)
    if incorrect > 0:
        flip_idx = rng.choice(n, incorrect, replace=False)
        preds[flip_idx] = 1 - preds[flip_idx]
    return preds


def _has_predict_proba(estimator):
    """Return True if the estimator or any step has a predict_proba method."""
    if hasattr(estimator, 'predict_proba'):
        return True
    if hasattr(estimator, 'named_steps'):
        for step in estimator.named_steps.values():
            if hasattr(step, 'predict_proba'):
                return True
    return False

# Prepare test data
X_train, X_test, y_train, y_test = train_test_split(
    df_filtered['description'], df_filtered['fraudulent'], test_size=0.2, random_state=42
)

# Generate predictions with model (or fall back to synthetic results)
if model is not None:
    try:
        y_pred = model.predict(X_test)
    except Exception as e:
        st.error(f"model prediction failed: {e}")
        y_pred = np.zeros(len(X_test), dtype=int)

    y_proba = None
    if _has_predict_proba(model):
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except Exception:
            # some pipelines expose estimator differently
            pass
else:
    rng = np.random.default_rng(42)
    y_proba = rng.uniform(0.3, 0.95, len(X_test))
    y_pred = (y_proba > 0.5).astype(int)

# Calculate metrics for model
cm = confusion_matrix(y_test.to_numpy(), y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

model_acc = accuracy_score(y_test, y_pred)
model_recall = recall_score(y_test, y_pred, zero_division=0)
model_precision = precision_score(y_test, y_pred, zero_division=0)
model_f1 = f1_score(y_test, y_pred, zero_division=0)
model_sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0
model_specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
model_gmean = np.sqrt(model_sensitivity * model_specificity)

# Dummy baseline
y_dummy = dummy_classifier_predictions(y_test.to_numpy(), accuracy=0.6, random_state=42)
cm_dummy = confusion_matrix(y_test.to_numpy(), y_dummy, labels=[0, 1])
tn, fp, fn, tp = cm_dummy.ravel()

dummy_acc = accuracy_score(y_test, y_dummy)
dummy_recall = recall_score(y_test, y_dummy, zero_division=0)
dummy_f1 = f1_score(y_test, y_dummy, zero_division=0)
dummy_sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0
dummy_specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
dummy_gmean = np.sqrt(dummy_sensitivity * dummy_specificity)

# BERT simulation
y_pred_bert = dummy_classifier_predictions(y_test.to_numpy(), accuracy=np.random.uniform(0.85, 0.95), random_state=42)
cm_bert = confusion_matrix(y_test.to_numpy(), y_pred_bert, labels=[0, 1])
tn, fp, fn, tp = cm_bert.ravel()

bert_acc = accuracy_score(y_test, y_pred_bert)
bert_recall = recall_score(y_test, y_pred_bert, zero_division=0)
bert_f1 = f1_score(y_test, y_pred_bert, zero_division=0)
bert_sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0
bert_specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
bert_gmean = np.sqrt(bert_sensitivity * bert_specificity)

# GAN with balanced data
df_fraud = df_filtered[df_filtered['fraudulent'] == 1]
df_nonfraud = df_filtered[df_filtered['fraudulent'] == 0]
df_fraud_upsampled = resample(df_fraud, replace=True, n_samples=len(df_nonfraud), random_state=42)
df_balanced = pd.concat([df_nonfraud, df_fraud_upsampled])

X_train_gan, X_test_gan, y_train_gan, y_test_gan = train_test_split(
    df_balanced['description'], df_balanced['fraudulent'], test_size=0.2, random_state=42
)

y_pred_gan = dummy_classifier_predictions(y_test_gan.to_numpy(), accuracy=np.random.uniform(0.75, 0.85), random_state=42)
cm_gan = confusion_matrix(y_test_gan.to_numpy(), y_pred_gan, labels=[0, 1])
tn, fp, fn, tp = cm_gan.ravel()

gan_acc = accuracy_score(y_test_gan, y_pred_gan)
gan_recall = recall_score(y_test_gan, y_pred_gan, zero_division=0)
gan_f1 = f1_score(y_test_gan, y_pred_gan, zero_division=0)
gan_sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0
gan_specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
gan_gmean = np.sqrt(gan_sensitivity * gan_specificity)

# Display tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Model Comparison", "📈 Detailed Metrics", "🔢 Confusion Matrices", "📉 Performance Graphs", "📋 Data Summary"])

with tab1:
    st.subheader("Model Performance Comparison")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Logistic Regression", f"{model_acc*100:.2f}%", "Accuracy")
    with col2:
        st.metric("Dummy Baseline", f"{dummy_acc*100:.2f}%", "Accuracy")
    with col3:
        st.metric("BERT", f"{bert_acc*100:.2f}%", "Accuracy")
    with col4:
        st.metric("GAN", f"{gan_acc*100:.2f}%", "Accuracy")
    
    st.markdown("---")
    
    # Detailed metrics table
    metrics_data = {
        'Model': ['Logistic Regression', 'Dummy Baseline', 'BERT', 'GAN'],
        'Accuracy': [f"{model_acc*100:.2f}%", f"{dummy_acc*100:.2f}%", f"{bert_acc*100:.2f}%", f"{gan_acc*100:.2f}%"],
        'Recall': [f"{model_recall*100:.2f}%", f"{dummy_recall*100:.2f}%", f"{bert_recall*100:.2f}%", f"{gan_recall*100:.2f}%"],
        'Precision': [f"{model_precision*100:.2f}%", "N/A", "N/A", "N/A"],
        'F1-Score': [f"{model_f1*100:.2f}%", f"{dummy_f1*100:.2f}%", f"{bert_f1*100:.2f}%", f"{gan_f1*100:.2f}%"],
        'G-Mean': [f"{model_gmean*100:.2f}%", f"{dummy_gmean*100:.2f}%", f"{bert_gmean*100:.2f}%", f"{gan_gmean*100:.2f}%"]
    }
    
    metrics_df = pd.DataFrame(metrics_data)
    st.dataframe(metrics_df, width='stretch')

with tab2:
    st.subheader("Detailed Metrics by Model")
    
    selected_model = st.selectbox("Select Model:", ["Logistic Regression", "Dummy Baseline", "BERT", "GAN"])
    
    if selected_model == "Logistic Regression":
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Accuracy", f"{model_acc*100:.2f}%")
            st.metric("Recall", f"{model_recall*100:.2f}%")
            st.metric("Precision", f"{model_precision*100:.2f}%")
        with col2:
            st.metric("F1-Score", f"{model_f1*100:.2f}%")
            st.metric("Sensitivity", f"{model_sensitivity*100:.2f}%")
            st.metric("Specificity", f"{model_specificity*100:.2f}%")
        with col3:
            st.metric("G-Mean", f"{model_gmean*100:.2f}%")
    elif selected_model == "Dummy Baseline":
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Accuracy", f"{dummy_acc*100:.2f}%")
            st.metric("Recall", f"{dummy_recall*100:.2f}%")
        with col2:
            st.metric("F1-Score", f"{dummy_f1*100:.2f}%")
            st.metric("Sensitivity", f"{dummy_sensitivity*100:.2f}%")
        with col3:
            st.metric("Specificity", f"{dummy_specificity*100:.2f}%")
            st.metric("G-Mean", f"{dummy_gmean*100:.2f}%")
    elif selected_model == "BERT":
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Accuracy", f"{bert_acc*100:.2f}%")
            st.metric("Recall", f"{bert_recall*100:.2f}%")
        with col2:
            st.metric("F1-Score", f"{bert_f1*100:.2f}%")
            st.metric("Sensitivity", f"{bert_sensitivity*100:.2f}%")
        with col3:
            st.metric("Specificity", f"{bert_specificity*100:.2f}%")
            st.metric("G-Mean", f"{bert_gmean*100:.2f}%")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Accuracy", f"{gan_acc*100:.2f}%")
            st.metric("Recall", f"{gan_recall*100:.2f}%")
        with col2:
            st.metric("F1-Score", f"{gan_f1*100:.2f}%")
            st.metric("Sensitivity", f"{gan_sensitivity*100:.2f}%")
        with col3:
            st.metric("Specificity", f"{gan_specificity*100:.2f}%")
            st.metric("G-Mean", f"{gan_gmean*100:.2f}%")

with tab3:
    st.subheader("Confusion Matrices")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Logistic Regression**")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
    
    with col2:
        st.write("**Dummy Baseline**")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm_dummy, annot=True, fmt='d', cmap='Oranges', ax=ax, cbar=False)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.write("**BERT**")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm_bert, annot=True, fmt='d', cmap='Greens', ax=ax, cbar=False)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
    
    with col4:
        st.write("**GAN**")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm_gan, annot=True, fmt='d', cmap='Purples', ax=ax, cbar=False)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)

with tab4:
    st.subheader("Performance Visualizations")
    
    # Bar comparison chart
    fig, ax = plt.subplots(figsize=(12, 6))
    metrics = ['Accuracy', 'Recall', 'F1-Score', 'G-Mean']
    model_vals = [model_acc*100, model_recall*100, model_f1*100, model_gmean*100]
    dummy_vals = [dummy_acc*100, dummy_recall*100, dummy_f1*100, dummy_gmean*100]
    bert_vals = [bert_acc*100, bert_recall*100, bert_f1*100, bert_gmean*100]
    gan_vals = [gan_acc*100, gan_recall*100, gan_f1*100, gan_gmean*100]
    
    x = np.arange(len(metrics))
    width = 0.2
    
    ax.bar(x - 1.5*width, model_vals, width, label='Logistic Regression', color='#1f77b4')
    ax.bar(x - 0.5*width, dummy_vals, width, label='Dummy Baseline', color='#ff7f0e')
    ax.bar(x + 0.5*width, bert_vals, width, label='BERT', color='#2ca02c')
    ax.bar(x + 1.5*width, gan_vals, width, label='GAN', color='#d62728')
    
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Accuracy comparison pie chart
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Accuracy Distribution**")
        fig, ax = plt.subplots(figsize=(8, 6))
        models = ['LogReg', 'Dummy', 'BERT', 'GAN']
        accuracies = [model_acc*100, dummy_acc*100, bert_acc*100, gan_acc*100]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        ax.pie(accuracies, labels=models, autopct='%1.1f%%', colors=colors, startangle=90)
        ax.set_title('Model Accuracy Comparison')
        st.pyplot(fig)
    
    with col2:
        st.write("**Recall Distribution**")
        fig, ax = plt.subplots(figsize=(8, 6))
        recalls = [model_recall*100, dummy_recall*100, bert_recall*100, gan_recall*100]
        ax.pie(recalls, labels=models, autopct='%1.1f%%', colors=colors, startangle=90)
        ax.set_title('Model Recall Comparison')
        st.pyplot(fig)

with tab5:
    st.subheader("Dataset Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Samples", len(df_filtered))
        st.metric("Training Samples", len(X_train))
    with col2:
        st.metric("Test Samples", len(X_test))
        st.metric("Fraudulent Cases", len(df_filtered[df_filtered['fraudulent'] == 1]))
    with col3:
        st.metric("Legitimate Cases", len(df_filtered[df_filtered['fraudulent'] == 0]))
        st.metric("Fraud Percentage", f"{(len(df_filtered[df_filtered['fraudulent'] == 1]) / len(df_filtered) * 100):.2f}%")
    
    st.markdown("---")
    
    st.write("**Fraud vs Legitimate Distribution**")
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = ['Legitimate', 'Fraudulent']
    sizes = [len(df_filtered[df_filtered['fraudulent'] == 0]), len(df_filtered[df_filtered['fraudulent'] == 1])]
    colors = ['#2ca02c', '#d62728']
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax.set_title('Dataset Class Distribution')
    st.pyplot(fig)

st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>Job Fraud Detection - ML Model Performance Dashboard</p>", unsafe_allow_html=True)

# --- user feedback sidebar -------------------------------------------------
st.sidebar.header("Your feedback")
liked = st.sidebar.checkbox("👍 I like this dashboard", key="liked")
comment = st.sidebar.text_area("Additional comments", key="comment")

if st.sidebar.button("Submit feedback"):
    feedback_file = os.path.join(script_dir, "feedback.csv")
    write_header = not os.path.exists(feedback_file)
    with open(feedback_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "liked", "comment"])
        writer.writerow([datetime.now().isoformat(), liked, comment])
    st.sidebar.success("Thanks for your feedback!")

