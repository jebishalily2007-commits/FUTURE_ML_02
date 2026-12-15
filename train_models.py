
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 65)
print("SMARTSUPPORT AI - MACHINE LEARNING MODEL TRAINING")
print("=" * 65)

# Create model directory
os.makedirs("models", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("data/cleaned_support_tickets.csv")

X = df["Cleaned Text"].fillna("")

targets = {
    "category": df["Ticket Type"],
    "priority": df["Ticket Priority"]
}

# Split data into training and testing sets
X_train, X_test, y_train_category, y_test_category = train_test_split(
    X,
    targets["category"],
    test_size=0.20,
    random_state=42,
    stratify=targets["category"]
)

_, _, y_train_priority, y_test_priority = train_test_split(
    X,
    targets["priority"],
    test_size=0.20,
    random_state=42,
    stratify=targets["priority"]
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train category classifier
category_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

category_model.fit(X_train_tfidf, y_train_category)

# Train priority predictor
priority_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

priority_model.fit(X_train_tfidf, y_train_priority)

# Evaluation function
def evaluate_model(name, model, y_test):
    predictions = model.predict(X_test_tfidf)

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("\nAccuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Evaluate both models
evaluate_model(
    "TICKET CATEGORY CLASSIFICATION",
    category_model,
    y_test_category
)

evaluate_model(
    "TICKET PRIORITY PREDICTION",
    priority_model,
    y_test_priority
)

# Save trained models
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
joblib.dump(category_model, "models/category_model.pkl")
joblib.dump(priority_model, "models/priority_model.pkl")

print("\n" + "=" * 65)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 65)
print("Saved:")
print("- models/tfidf_vectorizer.pkl")
print("- models/category_model.pkl")
print("- models/priority_model.pkl")
