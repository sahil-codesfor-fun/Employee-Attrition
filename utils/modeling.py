import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
from sklearn.calibration import calibration_curve
from statsmodels.stats.outliers_influence import variance_inflation_factor

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

def train_and_save_models(X_train, y_train):
    """
    Trains LR, LDA, QDA and saves them to models directory.
    """
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Linear Discriminant Analysis': LinearDiscriminantAnalysis(),
        'Quadratic Discriminant Analysis': QuadraticDiscriminantAnalysis()
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        # Save model
        filename = name.replace(' ', '_').lower() + '.pkl'
        joblib.dump(model, os.path.join(MODELS_DIR, filename))
        
    return trained_models

def load_trained_model(model_name):
    """
    Loads a specific trained model.
    """
    filename = model_name.replace(' ', '_').lower() + '.pkl'
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        return joblib.load(path)
    return None

def evaluate_model(model, X_test, y_test):
    """
    Evaluates a model and returns metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob),
        'Confusion Matrix': confusion_matrix(y_test, y_pred),
        'Classification Report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    metrics['ROC Curve'] = (fpr, tpr, thresholds)
    
    # Calculate Calibration curve
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    metrics['Calibration Curve'] = (prob_true, prob_pred)
    
    return metrics

def calculate_vif(X):
    """
    Calculates Variance Inflation Factor for a dataframe X.
    Returns a DataFrame with VIF scores.
    """
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X.columns
    
    # Handling potential errors in VIF calculation
    try:
        # Calculating VIF for each feature
        vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
    except Exception as e:
        vif_data["VIF"] = np.nan
        
    return vif_data.sort_values(by='VIF', ascending=False)

import streamlit as st
from utils.data_loader import load_data
from utils.preprocessing import preprocess_data, get_train_test_split

@st.cache_resource
def get_trained_models_and_metrics():
    df = load_data()
    X_scaled, y, scaler, cols = preprocess_data(df)
    X_train, X_test, y_train, y_test = get_train_test_split(X_scaled, y)
    
    models = train_and_save_models(X_train, y_train)
    
    metrics_dict = {}
    for name, model in models.items():
        metrics_dict[name] = evaluate_model(model, X_test, y_test)
        
    return models, metrics_dict, y_test
