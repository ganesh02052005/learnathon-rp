"""
data_preprocessing.py
---------------------
Loads the HR dataset, cleans and preprocesses it, and returns
train/test splits ready for model training.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib, os

# Columns that carry no information for prediction
DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]

def load_and_preprocess(filepath="data/HR_Employee_Attrition.csv", test_size=0.2, save=True):
    """
    Load HR data, encode categoricals, scale numerics, and split.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names
    """
    print("=" * 60)
    print("  DATA PREPROCESSING")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"[✓] Loaded dataset   : {df.shape[0]} rows × {df.shape[1]} columns")

    # 1. Drop useless columns
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)
    print(f"[✓] Dropped columns  : {DROP_COLS}")

    # 2. Check & handle missing values
    missing = df.isnull().sum().sum()
    if missing:
        df.fillna(df.median(numeric_only=True), inplace=True)
        print(f"[✓] Imputed {missing} missing value(s) with column median")
    else:
        print("[✓] No missing values found")

    # 3. Encode target variable
    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
    y = df["Attrition"].values

    # 4. Encode nominal categorical features with Label Encoding
    encoders = {}
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    print(f"[✓] Label-encoded    : {cat_cols}")

    X = df.drop(columns=["Attrition"]).values
    feature_names = df.drop(columns=["Attrition"]).columns.tolist()

    # 5. Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    print("[✓] Features standardized (zero mean, unit variance)")

    # 6. Train / test split (stratified to preserve class ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"[✓] Train samples    : {X_train.shape[0]}")
    print(f"[✓] Test  samples    : {X_test.shape[0]}")
    print(f"[✓] Attrition rate   : {y.mean()*100:.1f}%")

    # 7. Save preprocessed artifacts
    if save:
        os.makedirs("models", exist_ok=True)
        joblib.dump(scaler, "models/scaler.pkl")
        joblib.dump(feature_names, "models/feature_names.pkl")
        joblib.dump(encoders, "models/encoders.pkl")
        print("[✓] Scaler, feature names & encoders saved to models/")

    print("=" * 60)
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = load_and_preprocess()
    print(f"\nFeatures ({len(features)}): {features[:5]} ... ")
