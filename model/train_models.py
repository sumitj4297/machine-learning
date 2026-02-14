"""
Online Shoppers Purchasing Intention - Model Training Script
=============================================================
Loads the UCI Online Shoppers Purchasing Intention dataset,
preprocesses categorical and numerical features, trains 6
classification models, evaluates them on all required metrics,
and saves trained models + results for the Streamlit app.
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

# Paths (relative to project root)
SAVED_MODELS_DIR = 'model'
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

# ============================================================
# Step 1: Load and Prepare the Dataset
# ============================================================
print("=" * 60)
print("Step 1: Loading Online Shoppers Purchasing Intention dataset...")
print("=" * 60)

# Load dataset (downloaded from UCI ML Repository)
# Source: https://archive.ics.uci.edu/dataset/468/online-shoppers-purchasing-intention-dataset
data_path = os.path.join('model', 'online_shoppers.csv')
shoppers_data = pd.read_csv(data_path)

print(f"  Total samples: {len(shoppers_data)}")
print(f"  Columns:       {shoppers_data.shape[1]}")

# ── Encode categorical features ──────────────────────────────
# Month: ordinal encoding (Jan=1 … Dec=12)
month_map = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'June': 6,
    'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
}
shoppers_data['Month'] = shoppers_data['Month'].map(month_map)

# VisitorType: label encode (Returning_Visitor=0, New_Visitor=1, Other=2)
visitor_encoder = LabelEncoder()
shoppers_data['VisitorType'] = visitor_encoder.fit_transform(shoppers_data['VisitorType'])

# Weekend: boolean to integer
shoppers_data['Weekend'] = shoppers_data['Weekend'].astype(int)

# Target: Revenue (boolean -> int)
shoppers_data['Revenue'] = shoppers_data['Revenue'].astype(int)

# Drop rows with NaN (Month mapping may produce NaN for unexpected values)
shoppers_data.dropna(inplace=True)

# Define feature columns (all except target)
feature_cols = [col for col in shoppers_data.columns if col != 'Revenue']
X = shoppers_data[feature_cols]
y = shoppers_data['Revenue']

print(f"\n  Cleaned dataset shape: {shoppers_data.shape}")
print(f"  Number of features:   {len(feature_cols)}")
print(f"  Features: {feature_cols}")
print(f"\n  Target distribution:")
print(f"    No Purchase (0): {(y == 0).sum()}")
print(f"    Purchase    (1): {(y == 1).sum()}")

# Save dataset info
dataset_info = {
    'name': 'UCI Online Shoppers Purchasing Intention Dataset',
    'source': 'https://archive.ics.uci.edu/dataset/468/online-shoppers-purchasing-intention-dataset',
    'total_instances': int(len(shoppers_data)),
    'num_features': len(feature_cols),
    'features': feature_cols,
    'target': 'Binary: Purchase (Revenue=True) vs No Purchase (Revenue=False)',
    'class_distribution': {
        'No Purchase (0)': int((y == 0).sum()),
        'Purchase (1)': int((y == 1).sum())
    }
}

# ============================================================
# Step 2: Train/Test Split
# ============================================================
print("\n" + "=" * 60)
print("Step 2: Splitting data (80% train, 20% test)...")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Training set: {X_train.shape[0]} samples")
print(f"  Test set:     {X_test.shape[0]} samples")

# ============================================================
# Step 3: Feature Scaling
# ============================================================
print("\n" + "=" * 60)
print("Step 3: Scaling features with StandardScaler...")
print("=" * 60)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
scaler_path = os.path.join(SAVED_MODELS_DIR, 'scaler.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"  Scaler saved to: {scaler_path}")

# Save test data for the Streamlit app demo
test_data = X_test.copy()
test_data['Revenue'] = y_test.values
test_data.to_csv(os.path.join(SAVED_MODELS_DIR, 'test_data.csv'), index=False)
print(f"  Test data saved to: {SAVED_MODELS_DIR}/test_data.csv")

# Save feature names
feature_path = os.path.join(SAVED_MODELS_DIR, 'feature_names.json')
with open(feature_path, 'w') as f:
    json.dump(feature_cols, f)

# Save dataset info
with open(os.path.join(SAVED_MODELS_DIR, 'dataset_info.json'), 'w') as f:
    json.dump(dataset_info, f, indent=2)

# ============================================================
# Step 4: Define Classification Models
# ============================================================
print("\n" + "=" * 60)
print("Step 4: Defining 6 classification models...")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, random_state=42, C=1.0
    ),
    'Decision Tree': DecisionTreeClassifier(
        random_state=42, max_depth=10
    ),
    'K-Nearest Neighbors': KNeighborsClassifier(
        n_neighbors=5, weights='uniform'
    ),
    'Naive Bayes (Gaussian)': GaussianNB(),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, random_state=42, max_depth=15
    ),
    'XGBoost': XGBClassifier(
        n_estimators=100, random_state=42, eval_metric='logloss',
        max_depth=6, learning_rate=0.1
    )
}

for name in models:
    print(f"  - {name}")

# ============================================================
# Step 5: Train, Evaluate, and Save Each Model
# ============================================================
print("\n" + "=" * 60)
print("Step 5: Training and evaluating models...")
print("=" * 60)

results = {}

for name, model in models.items():
    print(f"\n  Training: {name}...")

    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    # Calculate all 6 evaluation metrics
    metrics = {
        'Accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
        'AUC': round(float(roc_auc_score(y_test, y_prob)), 4),
        'Precision': round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        'Recall': round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        'F1 Score': round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        'MCC': round(float(matthews_corrcoef(y_test, y_pred)), 4)
    }

    # Confusion matrix and classification report
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True)
    # Convert numpy types in report to native Python types
    for key in report:
        if isinstance(report[key], dict):
            report[key] = {k: round(float(v), 4) for k, v in report[key].items()}
        else:
            report[key] = round(float(report[key]), 4)

    results[name] = {
        'metrics': metrics,
        'confusion_matrix': cm,
        'classification_report': report
    }

    # Save the trained model
    safe_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    model_path = os.path.join(SAVED_MODELS_DIR, f'{safe_name}.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    print(f"    Accuracy: {metrics['Accuracy']:.4f}  |  AUC: {metrics['AUC']:.4f}  |  "
          f"Precision: {metrics['Precision']:.4f}  |  Recall: {metrics['Recall']:.4f}  |  "
          f"F1: {metrics['F1 Score']:.4f}  |  MCC: {metrics['MCC']:.4f}")
    print(f"    Model saved to: {model_path}")

# Save all results
results_path = os.path.join(SAVED_MODELS_DIR, 'results.json')
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("TRAINING COMPLETE - Summary")
print("=" * 60)

print(f"\n{'Model':<30} {'Accuracy':>10} {'AUC':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'MCC':>10}")
print("-" * 90)
for name, result in results.items():
    m = result['metrics']
    print(f"{name:<30} {m['Accuracy']:>10.4f} {m['AUC']:>10.4f} {m['Precision']:>10.4f} "
          f"{m['Recall']:>10.4f} {m['F1 Score']:>10.4f} {m['MCC']:>10.4f}")

print(f"\nAll models and results saved in: {SAVED_MODELS_DIR}/")
print(f"Test data saved in: model/test_data.csv")
print("\nYou can now run the Streamlit app with: streamlit run app.py")
