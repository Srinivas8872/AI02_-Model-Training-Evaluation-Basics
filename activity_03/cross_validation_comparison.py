# AI02 Activity 03
# K-Fold Cross-Validation and Model Comparison

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Step 1: Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Display dataset information
print("--- Dataset Information ---")
print("Dataset Name: Breast Cancer Wisconsin")
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
print("Target Classes:", data.target_names)
print("Total Samples:", len(y))

# Step 2: Logistic Regression with 5-Fold Cross-Validation

logistic_model = LogisticRegression(max_iter=5000)

logistic_scores = cross_val_score(
    logistic_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\n--- Logistic Regression Results ---")
print("Fold Scores:", logistic_scores)
print("Mean Accuracy:", logistic_scores.mean())
print("Standard Deviation:", logistic_scores.std())

# Step 3: Random Forest with 5-Fold Cross-Validation

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_scores = cross_val_score(
    random_forest_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\n--- Random Forest Results ---")
print("Fold Scores:", rf_scores)
print("Mean Accuracy:", rf_scores.mean())
print("Standard Deviation:", rf_scores.std())

# Step 4: Compare Both Models

print("\n--- Model Comparison ---")

print("Logistic Regression:")
print("Mean Accuracy:", logistic_scores.mean())
print("Standard Deviation:", logistic_scores.std())

print("\nRandom Forest:")
print("Mean Accuracy:", rf_scores.mean())
print("Standard Deviation:", rf_scores.std())

if logistic_scores.mean() > rf_scores.mean():
    print("\nBetter Model: Logistic Regression")
elif rf_scores.mean() > logistic_scores.mean():
    print("\nBetter Model: Random Forest")
else:
    print("\nBoth models have equal mean accuracy.")

    # Step 5: Random Forest Hyperparameter Tuning

depth_values = [3, 5, 10, None]

print("\n--- Random Forest Parameter Tuning ---")

for depth in depth_values:
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=depth,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=5,
        scoring="accuracy"
    )

    print(
        f"Max Depth: {depth} | "
        f"Mean Accuracy: {scores.mean():.4f} | "
        f"Standard Deviation: {scores.std():.4f}"
    )