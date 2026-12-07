# Step 1: Import required libraries

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    make_scorer
)
from sklearn.metrics import classification_report

# Step 2: Load the dataset

data = load_breast_cancer()

X = data.data
y = data.target

# Step 3: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 4: Display dataset information

print("--- Dataset Information ---")
print("Total Samples:", len(y))
print("Total Features:", X.shape[1])
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Classes:", data.target_names)

# Step 5: Create Decision Tree model

model = DecisionTreeClassifier(random_state=42)

# Step 6: Define hyperparameter combinations

param_grid = {
    "max_depth": [2, 3, 4, 5, 6, None],
    "min_samples_split": [2, 5, 10]
}

print("\n--- Model Configuration ---")
print("Model:", model)
print("Parameter Grid:", param_grid)

# Step 7: Configure multiple evaluation metrics

# Treat malignant (class 0) as the positive class
scoring = {
    "precision": make_scorer(precision_score, pos_label=0),
    "recall": make_scorer(recall_score, pos_label=0),
    "f1": make_scorer(f1_score, pos_label=0)
}

print("\n--- Multi-Metric Scoring Configuration ---")
print("Scoring Metrics:", list(scoring.keys()))
print("Positive Class: Malignant (0)")

# Step 8: Configure GridSearchCV

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring=scoring,
    refit="recall",
    cv=5,
    n_jobs=-1,
    verbose=1
)

# Step 9: Train and evaluate model combinations

print("\n--- Starting GridSearchCV ---")

grid_search.fit(X_train, y_train)

print("\n--- GridSearchCV Results ---")
print("Best Parameters:", grid_search.best_params_)
print("Best Recall Score:", round(grid_search.best_score_, 4))

# Step 10: Display best model and multi-metric results

print("\n--- Best Model Details ---")
print("Best Estimator:", grid_search.best_estimator_)
print("Best Parameters:", grid_search.best_params_)

# Get the results for the selected parameter combination
best_index = grid_search.best_index_

print("\n--- Cross-Validation Metrics ---")
print(
    "Precision:",
    round(grid_search.cv_results_["mean_test_precision"][best_index], 4)
)
print(
    "Recall:",
    round(grid_search.cv_results_["mean_test_recall"][best_index], 4)
)
print(
    "F1 Score:",
    round(grid_search.cv_results_["mean_test_f1"][best_index], 4)
)

# Step 11: Predict using the best selected model

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

# Step 12: Generate classification report

print("\n--- Final Classification Report ---")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=data.target_names,
        zero_division=0
    )
)

print("--- Final Evaluation Completed ---")
