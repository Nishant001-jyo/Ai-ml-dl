"""
Customer Churn Prediction Platform — Level 2 (Intermediate)
Topic   : Classification -> productionized as a served model
Dataset : Telco Customer Churn (data/telco_churn.csv) — real IBM dataset

train.py : trains Logistic Regression + XGBoost, picks the best by F1, saves
           the pipeline + the exact feature schema the API needs.
Run      : python train.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")


def main():
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df = df.drop(columns=["customerID"])

    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])

    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss", random_state=42,
        ),
    }

    best_name, best_pipe, best_f1, best_metrics = None, None, -1, {}
    for name, model in candidates.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        f1 = f1_score(y_test, preds)
        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "f1": f1,
            "roc_auc": roc_auc_score(y_test, proba),
        }
        print(f"[{name}] {metrics}")
        if f1 > best_f1:
            best_name, best_pipe, best_f1, best_metrics = name, pipe, f1, metrics

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "churn_pipeline.joblib"))

    schema = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_values": {c: sorted(X[c].dropna().unique().tolist()) for c in categorical_features},
        "best_model": best_name,
        "metrics": best_metrics,
    }
    with open(os.path.join(MODEL_DIR, "schema.json"), "w") as f:
        json.dump(schema, f, indent=2)

    print(f"\nBest model: {best_name} (F1={best_f1:.4f})")
    print(f"Saved -> {MODEL_DIR}/churn_pipeline.joblib, {MODEL_DIR}/schema.json")


if __name__ == "__main__":
    main()
