# AI02 Activity 04
# ROC Curve, AUC and Precision-Recall Analysis

from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import RocCurveDisplay, roc_auc_score
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Step 1: Load the dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Step 2: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 3: Create and train the Decision Tree model
model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

# Display dataset information
print("--- Dataset Information ---")
print("Total Samples:", len(y))
print("Features:", X.shape[1])
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Classes:", data.target_names)

# Step 4: Generate probability predictions

# Get probabilities for each class
y_prob = model.predict_proba(X_test)

# Class 0 represents Malignant
malignant_probabilities = y_prob[:, 0]

print("\n--- Probability Predictions ---")

for i in range(5):
    print(
        f"Patient {i + 1}: "
        f"Malignant Probability = "
        f"{malignant_probabilities[i]:.4f}"
    )

    # Step 5: ROC Curve and AUC

# Convert target labels:
# Malignant (0) = Positive class
# Benign (1) = Negative class
y_test_malignant = (y_test == 0).astype(int)

# Calculate AUC
roc_auc = roc_auc_score(
    y_test_malignant,
    malignant_probabilities
)

print("\n--- ROC Curve and AUC ---")
print("ROC AUC Score:", round(roc_auc, 4))

# Plot ROC curve
RocCurveDisplay.from_predictions(
    y_test_malignant,
    malignant_probabilities,
    name="Decision Tree"
)

plt.title("ROC Curve - Breast Cancer Classification")
plt.savefig("roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

# Step 6: Precision-Recall Curve

# Calculate Average Precision
average_precision = average_precision_score(
    y_test_malignant,
    malignant_probabilities
)

print("\n--- Precision-Recall Results ---")
print("Average Precision Score:", round(average_precision, 4))

# Plot Precision-Recall curve
PrecisionRecallDisplay.from_predictions(
    y_test_malignant,
    malignant_probabilities,
    name="Decision Tree"
)

plt.title("Precision-Recall Curve - Breast Cancer Classification")
plt.savefig(
    "precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# Step 7: Compare classification thresholds

thresholds = [0.10, 0.20, 0.30, 0.40, 0.50,
              0.60, 0.70, 0.80, 0.90]

valid_results = []

print("\n--- Threshold Comparison ---")

for threshold in thresholds:

    y_pred = (malignant_probabilities >= threshold).astype(int)

    cm = confusion_matrix(
        y_test_malignant,
        y_pred,
        labels=[0, 1]
    )

    precision = precision_score(
        y_test_malignant, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test_malignant, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test_malignant, y_pred, zero_division=0
    )

    print(f"\nThreshold: {threshold:.2f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    if recall >= 0.90:
        valid_results.append(
            (threshold, precision, recall, f1)
        )

# Select the threshold with the highest precision
# while maintaining recall >= 0.90

print("\n--- Selected Threshold ---")

if valid_results:
    selected = max(
        valid_results,
        key=lambda result: (result[1], result[0])
    )

    print(f"Threshold: {selected[0]:.2f}")
    print(f"Precision: {selected[1]:.4f}")
    print(f"Recall: {selected[2]:.4f}")
    print(f"F1 Score: {selected[3]:.4f}")
else:
    print("No tested threshold achieved recall >= 0.90.")