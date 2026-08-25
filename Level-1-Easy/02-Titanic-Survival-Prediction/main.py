
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "titanic.csv")
TARGET = "Survived"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")
    rare = df["Title"].value_counts()[df["Title"].value_counts() < 10].index
    df["Title"] = df["Title"].replace(rare, "Rare")
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    return df


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} passengers")
    df = engineer_features(df)

    features = ["Pclass", "Sex", "Age", "Fare", "Embarked", "Title",
                "FamilySize", "IsAlone", "HasCabin"]
    X = df[features]
    y = df[TARGET]

    numeric_features = ["Age", "Fare", "FamilySize"]
    categorical_features = ["Pclass", "Sex", "Embarked", "Title", "IsAlone", "HasCabin"]

    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("scale", StandardScaler())]), numeric_features),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
    }

    best_name, best_pipe, best_f1 = None, None, -1
    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, proba)
        print(f"\n[{name}]")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1       : {f1:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(classification_report(y_test, preds, target_names=["Died", "Survived"]))

        if f1 > best_f1:
            best_name, best_pipe, best_f1 = name, pipe, f1

    os.makedirs("model", exist_ok=True)
    joblib.dump(best_pipe, os.path.join("model", "titanic_model.joblib"))
    print(f"Best model: {best_name} (F1={best_f1:.4f}) -> saved to model/titanic_model.joblib")


if __name__ == "__main__":
    main()
