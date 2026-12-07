# AI02 - Activity 02
# Model Evaluation Metrics and Overfitting

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
from sklearn.model_selection import learning_curve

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

# Step 2: Split dataset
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

# Step 3: Train Decision Trees with different depths
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

depths = range(1, 16)
train_accuracies = []
test_accuracies = []

print("\n--- Decision Tree Accuracy Results ---")

for depth in depths:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)

    print(
        f"Depth: {depth:2d} | "
        f"Train Accuracy: {train_acc:.4f} | "
        f"Test Accuracy: {test_acc:.4f}"
    )

# Step 4: Plot Training vs Testing Accuracy
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.plot(
    list(depths),
    train_accuracies,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    list(depths),
    test_accuracies,
    marker="s",
    label="Testing Accuracy"
)

plt.xlabel("Decision Tree max_depth")
plt.ylabel("Accuracy")
plt.title("Training vs Testing Accuracy at Different Tree Depths")

plt.xticks(list(depths))
plt.grid(True)
plt.legend()
plt.tight_layout()

# Save the graph
plt.savefig("decision_tree_accuracy.png", dpi=300)

plt.show()

# Step 5: Evaluate the best Decision Tree model

best_depth = 4

best_model = DecisionTreeClassifier(
    max_depth=best_depth,
    random_state=42
)

best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)

# Confusion Matrix
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))

# Evaluation Metrics
print("--- Evaluation Metrics ---")
print("Precision:", precision_score(y_test, y_pred, average="macro"))
print("Recall:", recall_score(y_test, y_pred, average="macro"))
print("F1 Score:", f1_score(y_test, y_pred, average="macro"))

# Step 6: Generate Learning Curve

train_sizes, train_scores, validation_scores = learning_curve(
    best_model,
    X,
    y,
    cv=5,
    scoring="accuracy",
    train_sizes=np.linspace(0.1, 1.0, 5),
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
validation_mean = validation_scores.mean(axis=1)

plt.figure(figsize=(10, 6))

plt.plot(train_sizes, train_mean, marker="o",
         label="Training Score")

plt.plot(train_sizes, validation_mean, marker="s",
         label="Validation Score")

plt.xlabel("Number of Training Samples")
plt.ylabel("Accuracy")
plt.title("Learning Curve - Decision Tree Classifier")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("learning_curve.png", dpi=300)
plt.show()