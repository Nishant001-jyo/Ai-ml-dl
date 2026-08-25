
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} customers")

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

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]

    print(f"\nAccuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"F1       : {f1_score(y_test, preds):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, proba):.4f}")
    print(classification_report(y_test, preds, target_names=["Stay", "Churn"]))

    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    top = sorted(zip(feature_names, coefs), key=lambda t: abs(t[1]), reverse=True)[:10]
    print("Top 10 drivers of churn (by |coefficient|):")
    for name, coef in top:
        direction = "↑ churn risk" if coef > 0 else "↓ churn risk"
        print(f"  {name:35s} {coef:+.3f}  {direction}")

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipe, os.path.join("model", "churn_model.joblib"))
    print("\nSaved -> model/churn_model.joblib")


if __name__ == "__main__":
    main()
