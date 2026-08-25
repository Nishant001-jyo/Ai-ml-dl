"""
Spam Detection — Level 1 (Easy)
Topic   : NLP -> Naive Bayes
Dataset : SMS Spam Collection (data/sms_spam.tsv) — real dataset, 5,574 messages

Pipeline: load -> TF-IDF -> Multinomial Naive Bayes -> evaluate -> try live examples
Run     : python main.py
"""
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "sms_spam.tsv")


def main():
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "message"])
    print(f"Loaded {len(df)} messages  |  classes: {df['label'].value_counts().to_dict()}")

    X = df["message"]
    y = (df["label"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
        ("clf", MultinomialNB()),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    print(f"\nAccuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"F1       : {f1_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["ham", "spam"]))
    print("Confusion matrix [[TN,FP],[FN,TP]]:")
    print(confusion_matrix(y_test, preds))

    samples = [
        "Congratulations! You've won a FREE cruise. Call 08001234567 now to claim!!!",
        "Hey, are we still meeting for lunch tomorrow at 1pm?",
    ]
    for s in samples:
        pred = pipe.predict([s])[0]
        proba = pipe.predict_proba([s])[0][pred]
        label = "SPAM" if pred == 1 else "ham"
        print(f"\n'{s[:60]}...' -> {label} ({proba:.2%})")

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipe, os.path.join("model", "spam_model.joblib"))
    print("\nSaved -> model/spam_model.joblib")


if __name__ == "__main__":
    main()
