"""
Sentiment Analysis — Level 1 (Easy)
Topic   : NLP -> Bag of Words / TF-IDF + Logistic Regression
Dataset : IMDB movie reviews (data/imdb_reviews_2000.csv) — real dataset,
          balanced 2,000-row sample (1000 positive / 1000 negative)

Pipeline: load -> TF-IDF vectorize -> Logistic Regression -> evaluate
          -> show most polarizing words -> save pipeline
Run     : python main.py
"""
import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "imdb_reviews_2000.csv")


def clean_html(text: str) -> str:
    return re.sub(r"<.*?>", " ", text)


def main():
    df = pd.read_csv(DATA_PATH)
    df["review"] = df["review"].apply(clean_html)
    print(f"Loaded {len(df)} reviews  |  classes: {df['sentiment'].value_counts().to_dict()}")

    X = df["review"]
    y = (df["sentiment"] == "positive").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2),
                                   stop_words="english", min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    print(f"\nAccuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"F1       : {f1_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["negative", "positive"]))

    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coefs = pipe.named_steps["clf"].coef_[0]
    top_pos = vocab[np.argsort(coefs)[-10:]][::-1]
    top_neg = vocab[np.argsort(coefs)[:10]]
    print("Most positive n-grams:", ", ".join(top_pos))
    print("Most negative n-grams:", ", ".join(top_neg))

    samples = [
        "This movie was an absolute masterpiece, I loved every second of it!",
        "Waste of time. Boring plot and terrible acting.",
    ]
    for s in samples:
        pred = pipe.predict([s])[0]
        proba = pipe.predict_proba([s])[0][pred]
        label = "positive" if pred == 1 else "negative"
        print(f"\n'{s}' -> {label} ({proba:.2%} confidence)")

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipe, os.path.join("model", "sentiment_model.joblib"))
    print("\nSaved -> model/sentiment_model.joblib")


if __name__ == "__main__":
    main()
