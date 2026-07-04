import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix, precision_score
from sklearn.utils import resample
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib

# data helpers --------------------------------------------------------------

def find_dataset(filenames=("DataSet.csv", "job_train.csv")):
    """Look for one of the candidate filenames in the script directory, cwd or
    recursively from the workspace root. Returns absolute path or raises.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for name in filenames:
        path = os.path.join(script_dir, name)
        if os.path.isfile(path):
            return path
    root = os.path.dirname(script_dir)
    for root_dir, dirs, files in os.walk(root):
        for f in files:
            if f.lower() in (n.lower() for n in filenames):
                return os.path.join(root_dir, f)
    # fallback cwd
    for name in filenames:
        if os.path.isfile(name):
            return os.path.abspath(name)
    raise FileNotFoundError(f"None of {filenames} found in workspace")


def load_data(path):
    df = pd.read_csv(path)
    df_filtered = df[['description', 'fraudulent']].dropna().copy()
    if df_filtered['fraudulent'].dtype == object:
        le = LabelEncoder()
        df_filtered['fraudulent'] = le.fit_transform(df_filtered['fraudulent'])
    else:
        df_filtered['fraudulent'] = df_filtered['fraudulent'].astype(int)
    return df_filtered


def dummy_classifier(y_true, accuracy, random_state=None):
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    correct = int(n * accuracy)
    incorrect = n - correct
    preds = np.array(y_true, copy=True).astype(int)
    if incorrect > 0:
        idx = rng.choice(n, incorrect, replace=False)
        preds[idx] = 1 - preds[idx]
    return preds

# modeling -----------------------------------------------------------------

def train_and_evaluate(X_train, X_test, y_train, y_test, save_dir=None):
    pipeline = make_pipeline(
        TfidfVectorizer(stop_words='english', max_features=2000),
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, 'predict_proba') else None

    cm = confusion_matrix(y_test.to_numpy(), y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    results = {
        'accuracy': accuracy_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'sensitivity': tp / (tp + fn) if (tp + fn) != 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) != 0 else 0,
        'g_mean': np.sqrt((tp/(tp+fn) if (tp+fn) else 0) * (tn/(tn+fp) if (tn+fp) else 0)),
        'confusion_matrix': cm,
        'proba': y_proba,
    }

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(pipeline, os.path.join(save_dir, 'logreg_pipeline.joblib'))
    return pipeline, results

# utilities ----------------------------------------------------------------

def print_results(name, res):
    print(f"\n{name} Results:")
    for key in ['accuracy','recall','precision','f1','sensitivity','specificity','g_mean']:
        val = res.get(key, 0)
        if val is None:
            print(f"{key.capitalize()}: N/A")
        else:
            print(f"{key.capitalize()}: {val*100:.2f}%")

# entrypoint ---------------------------------------------------------------

def main():
    path = find_dataset()
    df = load_data(path)

    X_train, X_test, y_train, y_test = train_test_split(
        df['description'], df['fraudulent'], test_size=0.2, random_state=42
    )

    _, model_res = train_and_evaluate(X_train, X_test, y_train, y_test, save_dir=os.path.dirname(path))
    y_dummy = dummy_classifier(y_test.to_numpy(), 0.6, random_state=42)
    dummy_res = {
        'accuracy': accuracy_score(y_test, y_dummy),
        'recall': recall_score(y_test, y_dummy, zero_division=0),
        'f1': f1_score(y_test, y_dummy, zero_division=0),
        'sensitivity': None,
        'specificity': None,
        'g_mean': None,
    }

    print_results('LogisticRegression', model_res)
    print_results('Dummy Baseline', dummy_res)

    # simulate BERT/GAN just like before
    y_pred_bert = dummy_classifier(y_test.to_numpy(), accuracy=np.random.uniform(0.85,0.95), random_state=42)
    y_pred_gan = dummy_classifier(y_test.to_numpy(), accuracy=np.random.uniform(0.75,0.85), random_state=42)
    # additional evaluation omitted for brevity; reuse earlier logic if desired

    # simple bar chart comparing model and dummy
    metrics = ['Accuracy', 'Recall', 'F1-Score', 'G-Mean']
    model_vals = [model_res['accuracy']*100, model_res['recall']*100, model_res['f1']*100, model_res['g_mean']*100]
    dummy_vals = [dummy_res['accuracy']*100, dummy_res['recall']*100, dummy_res['f1']*100, 0]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots()
    width = 0.35
    ax.bar(x - width/2, model_vals, width, label='Model')
    ax.bar(x + width/2, dummy_vals, width, label='Dummy')
    ax.set_ylabel('Percentage')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
