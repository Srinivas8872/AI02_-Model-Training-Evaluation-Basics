
# ============================================================
# AI02 LAB: TICKET PRIORITY CLASSIFIER
# TF-IDF + Logistic Regression
# ============================================================

# 1. IMPORT LIBRARIES

import re
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report
)


# 2. PROJECT PATHS AND CONFIGURATION

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "tickets_labelled.csv"
MODEL_PATH = ROOT / "artifacts" / "ticket_priority_model.joblib"

RANDOM_STATE = 42


# 3. TEXT CLEANING FUNCTION

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# 4. LOAD AND INSPECT DATASET

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing Values:\n", df.isnull().sum())

required_columns = ["title", "description", "priority"]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Dataset is missing required columns.")

if df["priority"].isnull().any():
    raise ValueError("Priority column contains missing labels.")

print("\nPriority Distribution:")
print(df["priority"].value_counts())


# 5. PREPARE TEXT FEATURES AND TARGET LABELS

X = (
    df["title"].fillna("") + " " +
    df["description"].fillna("")
).apply(clean_text)

y = df["priority"].astype(str).str.strip().str.title()

if (X == "").any():
    raise ValueError("Some tickets have empty text descriptions.")

if y.value_counts().min() < 5:
    raise ValueError("Each priority class needs at least 5 records.")

print("\nTotal Usable Records:", len(df))
print("Priority Classes:", sorted(y.unique()))


# 6. STRATIFIED TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE
)

print("\n========== DATA SPLIT ==========")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# 7. BUILD TF-IDF + LOGISTIC REGRESSION PIPELINE

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])


# 8. FIVE-FOLD STRATIFIED CROSS-VALIDATION

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = [
    "precision_macro",
    "recall_macro",
    "f1_macro"
]

cv_results = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring
)

print("\n========== CROSS-VALIDATION ==========")

for metric in scoring:
    scores = cv_results[f"test_{metric}"]
    print(
        f"{metric}: "
        f"{scores.mean():.4f} "
        f"(+/- {scores.std():.4f})"
    )


# 9. TRAIN THE MODEL

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")


# 10. TEST MODEL EVALUATION

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")
print(f"Test Accuracy: {accuracy:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# 11. ERROR ANALYSIS

error_analysis = pd.DataFrame({
    "Ticket": X_test,
    "Actual Priority": y_test,
    "Predicted Priority": predictions
})

errors = error_analysis[
    error_analysis["Actual Priority"]
    != error_analysis["Predicted Priority"]
]

print("\n========== ERROR ANALYSIS ==========")
print("Total Misclassified Tickets:", len(errors))

print("\nFirst 20 Misclassified Tickets:")
print(errors.head(20).to_string(index=False))


# 12. SAVE TRAINED MODEL

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully!")
print("Model Location:", MODEL_PATH)


# 13. RELOAD AND VERIFY MODEL

loaded_model = joblib.load(MODEL_PATH)

sample_tickets = [
    "Application server is completely unavailable",
    "Employee cannot access their account",
    "Software application is responding slowly",
    "Minor display issue in the application"
]

sample_predictions = loaded_model.predict(sample_tickets)

print("\n========== SAMPLE PREDICTIONS ==========")

for ticket, priority in zip(
    sample_tickets,
    sample_predictions
):
    print(f"Ticket: {ticket}")
    print(f"Predicted Priority: {priority}\n")

print("Model Reload Verification: SUCCESS")
