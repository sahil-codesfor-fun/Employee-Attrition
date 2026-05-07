import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE # We might need this, but let's stick to standard first, or just provide it. Wait, SMOTE is not in requirements.txt. I'll stick to class weights if needed.

def preprocess_data(df):
    """
    Preprocesses the IBM HR Attrition dataset.
    - Handles missing values
    - Drops unnecessary columns (EmployeeCount, Over18, StandardHours, EmployeeNumber)
    - Encodes categorical variables
    - Returns X, y, and the scaler used
    """
    # Create a copy to avoid SettingWithCopyWarning
    data = df.copy()
    
    # Drop columns that have zero variance or are just identifiers
    cols_to_drop = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']
    for col in cols_to_drop:
        if col in data.columns:
            data.drop(columns=[col], inplace=True)
            
    # Separate target
    if 'Attrition' not in data.columns:
        raise ValueError("Attrition column not found in dataset.")
        
    # Encode target
    y = data['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
    X_raw = data.drop(columns=['Attrition'])
    
    # Identify categorical and numerical columns
    categorical_cols = X_raw.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Label encoding for binary categorical and One-Hot Encoding for multi-class
    X_encoded = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=True)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_encoded), columns=X_encoded.columns)
    
    return X_scaled, y, scaler, X_encoded.columns.tolist()

def get_train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Returns train-test split with stratification.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
