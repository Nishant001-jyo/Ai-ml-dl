
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "housing.csv")
TARGET = "median_house_value"


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def build_pipeline(numeric_features, categorical_features, model):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def main():
    df = load_data()
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=1.0)": Ridge(alpha=1.0),
    }

    best_name, best_pipe, best_r2 = None, None, -np.inf
    for name, model in models.items():
        pipe = build_pipeline(numeric_features, categorical_features, model)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"\n[{name}]")
        print(f"  RMSE : {rmse:,.2f}")
        print(f"  MAE  : {mae:,.2f}")
        print(f"  R^2  : {r2:.4f}")

        if r2 > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2

    os.makedirs("model", exist_ok=True)
    joblib.dump(best_pipe, os.path.join("model", "house_price_model.joblib"))
    print(f"\nBest model: {best_name} (R^2={best_r2:.4f}) -> saved to model/house_price_model.joblib")

    sample = X_test.iloc[[0]]
    pred = best_pipe.predict(sample)[0]
    actual = y_test.iloc[0]
    print(f"\nSample prediction: {pred:,.0f}  (actual: {actual:,.0f})")


if __name__ == "__main__":
    main()
