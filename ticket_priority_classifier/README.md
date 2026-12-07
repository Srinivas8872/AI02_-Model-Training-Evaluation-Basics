# Ticket Priority Classifier (Seanergy.ai AI02 Practical Lab)

A Scikit-learn text classification pipeline (`TfidfVectorizer` + `LogisticRegression`) trained on the instructor-provided labelled ticket dataset (`800` records across `Critical`, `High`, `Medium`, and `Low` priorities).

## Project Structure

```text
ticket_priority_classifier/
├── data/
│   └── tickets_labelled.csv            # Dataset loaded by ticket_priority_classifier.py (800 rows, 5 columns)
├── artifacts/
│   └── ticket_priority_model.joblib    # Saved trained TF-IDF + LogisticRegression pipeline
├── ticket_priority_classifier.py       # End-to-end training, 5-fold CV, evaluation, error analysis, persistence
├── model_card.md                       # Model card documenting configuration, metrics, errors, and limitations
├── README.md                           # Project overview and usage instructions
└── requirements.txt                    # Python package dependencies
```

## Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the end-to-end pipeline (dataset inspection, stratified 80/20 split, 5-fold stratified cross-validation on training data, test evaluation, error analysis, model saving, and reload verification):

```bash
python ticket_priority_classifier.py
```

### Inference with the Saved Model

Load `artifacts/ticket_priority_model.joblib` directly with `joblib` (avoid importing `ticket_priority_classifier`, as the script executes top-level statements when imported):

```python
import re
import joblib

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()

model = joblib.load("artifacts/ticket_priority_model.joblib")
tickets = [
    "Application server is completely unavailable",
    "Employee cannot access their account",
    "Software application is responding slowly",
    "Minor display issue in the application",
]
predictions = model.predict([clean_text(t) for t in tickets])
for ticket, pred in zip(tickets, predictions):
    print(f"{ticket} -> {pred}")
```

## Verified Results

- **Dataset (`data/tickets_labelled.csv`):** 800 records, 5 columns (`ticket_id`, `title`, `description`, `channel`, `priority`), 0 missing values
- **Classes (800 total):** `Critical`: 69, `High`: 183, `Medium`: 304, `Low`: 244
- **Stratified Split (`test_size=0.20`, `random_state=42`):** 640 training records / 160 testing records
- **Pipeline:** `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression(max_iter=1000, random_state=42)`
- **5-Fold Stratified Cross-Validation (Training data only):**
  - Macro Precision: `0.9462` (`+/- 0.0120`)
  - Macro Recall: `0.9354` (`+/- 0.0107`)
  - Macro F1: `0.9400` (`+/- 0.0093`)
- **Test Set Evaluation (160 records):**
  - Test Accuracy: `0.8938`
  - `Critical` (support 14): Precision `0.92`, Recall `0.86`, F1 `0.89`
  - `High` (support 36): Precision `0.85`, Recall `0.81`, F1 `0.83`
  - `Low` (support 49): Precision `0.92`, Recall `0.98`, F1 `0.95`
  - `Medium` (support 61): Precision `0.89`, Recall `0.89`, F1 `0.89`
  - Macro Avg: Precision `0.90`, Recall `0.88`, F1 `0.89`
  - Weighted Avg: Precision `0.89`, Recall `0.89`, F1 `0.89`
- **Error Analysis:** `17` misclassified test records
- **Saved Artifact:** `artifacts/ticket_priority_model.joblib`
- **Model Reload Verification:** `SUCCESS` (sample predictions: `High`, `High`, `High`, `Low`)

See [model_card.md](model_card.md) for the full error analysis, dataset details, and model limitations.
