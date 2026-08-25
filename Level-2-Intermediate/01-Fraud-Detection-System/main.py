"""
Fraud Detection System — Level 2 (Intermediate)
Topic   : Classification -> XGBoost on highly imbalanced data
Dataset : Synthetic transaction data (realistic ~2% fraud rate, generated with
          sklearn.datasets.make_classification — the real Kaggle "Credit Card
          Fraud" dataset is 150MB+ and not fetchable in this sandbox; swap in
          the real CSV by editing load_data() if you have it locally.)

Pipeline: generate data -> train/test split -> XGBoost with scale_pos_weight
          -> evaluate with PR-AUC (better than accuracy for imbalanced data)
          -> pick threshold -> save model
Run     : python main.py
"""
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

FEATURE_NAMES = [
    "amount", "hour_of_day", "distance_from_home", "distance_from_last_txn",
    "ratio_to_median_spend", "merchant_risk_score", "num_txns_last_hour",
    "is_foreign_country", "is_new_merchant", "card_age_days",
] + [f"anon_feature_{i}" for i in range(10)]


def load_data(n_samples=50000, fraud_rate=0.02, random_state=42):
    n_features = len(FEATURE_NAMES)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=4,
        weights=[1 - fraud_rate],
        flip_y=0.001,
        class_sep=1.2,
        random_state=random_state,
    )
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    # Make features vaguely realistic in scale
    df["amount"] = np.abs(df["amount"] * 80 + 120)
    df["hour_of_day"] = (df["hour_of_day"] * 4 + 12) % 24
    df["card_age_days"] = np.abs(df["card_age_days"] * 300 + 500)
    return df, pd.Series(y, name="is_fraud")


def main():
    X, y = load_data()
    print(f"Generated {len(X)} transactions, fraud rate = {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, proba)
    roc_auc = roc_auc_score(y_test, proba)
    print(f"\nPR-AUC   : {pr_auc:.4f}  (primary metric for imbalanced fraud data)")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    precisions, recalls, thresholds = precision_recall_curve(y_test, proba)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1s)
    best_threshold = thresholds[max(best_idx - 1, 0)]
    print(f"Best F1 threshold: {best_threshold:.3f}  (F1={f1s[best_idx]:.3f})")

    preds = (proba >= best_threshold).astype(int)
    print("\n" + classification_report(y_test, preds, target_names=["legit", "fraud"]))
    cm = confusion_matrix(y_test, preds)
    print(f"Confusion matrix [[TN,FP],[FN,TP]]:\n{cm}")

    importances = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
    print("\nTop 5 fraud signals:")
    print(importances.sort_values(ascending=False).head(5))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recalls, precisions)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve (PR-AUC={pr_auc:.3f})")
    os.makedirs("output", exist_ok=True)
    fig.savefig("output/pr_curve.png", dpi=120)

    joblib.dump({"model": model, "threshold": best_threshold}, "output/fraud_model.joblib")
    print("\nSaved -> output/pr_curve.png, output/fraud_model.joblib")


if __name__ == "__main__":
    main()
