# AI02 - Activity 01
# Scikit-learn Model Training Workflow

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Load Breast Cancer Wisconsin dataset
data = load_breast_cancer()

# Separate features and target
X = data.data
y = data.target

# Display dataset information
print("Dataset Name:", data.DESCR.splitlines()[0])
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nTarget Classes:", data.target_names)
print("Class Distribution:", {
    data.target_names[i]: int((y == i).sum())
    for i in range(len(data.target_names))
})

# Step 2: Split dataset into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display split information
print("\n--- Train-Test Split Results ---")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

print("\nTraining Class Distribution:", {
    str(data.target_names[i]): int((y_train == i).sum())
    for i in range(len(data.target_names))
})

print("Testing Class Distribution:", {
    str(data.target_names[i]): int((y_test == i).sum())
    for i in range(len(data.target_names))
})

# Step 3: Create Machine Learning Pipeline

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Create pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# Display pipeline configuration
print("\n--- Pipeline Configuration ---")
print(pipeline)

# Step 4: Hyperparameter Tuning using GridSearchCV

from sklearn.model_selection import GridSearchCV

# Define hyperparameter values
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

# Configure GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

# Train and perform hyperparameter tuning
grid_search.fit(X_train, y_train)

# Get the best model
best_model = grid_search.best_estimator_

# Display results
print("\n--- GridSearchCV Results ---")
print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Accuracy:", grid_search.best_score_)

# Step 5: Evaluate the Best Model

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Predict using test data
y_pred = best_model.predict(X_test)

# Calculate test accuracy
test_accuracy = accuracy_score(y_test, y_pred)

print("\n--- Model Evaluation Results ---")
print("Test Accuracy:", test_accuracy)

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))