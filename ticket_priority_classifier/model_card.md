# Model Card: Support Ticket Priority Classifier

## 1. Model Name
`Ticket Priority Classifier (TF-IDF + Logistic Regression)`

## 2. Objective
Automatically classify support tickets into their priority tier (`Critical`, `High`, `Medium`, `Low`) from combined `title` and `description` text to assist support ticket triage.

## 3. Intended Use
- **Primary use:** Seanergy.ai AI02 Practical Lab deliverable and baseline automated ticket priority classification on support tickets matching the structure of the instructor-provided dataset.
- **Intended users:** ML practitioners, instructors/reviewers, and support operations teams (with human review for `Critical` and `High` tickets).
- **Out-of-scope uses:** Fully autonomous incident escalation without human oversight, or deployment on unrelated domains/ticket schemas without retraining.

## 4. Dataset Source – Instructor-provided dataset
- **Dataset file loaded by script:** `data/tickets_labelled.csv`
- **Format:** CSV (`ticket_id,title,description,channel,priority`)

## 5. Dataset Description
The dataset loaded from `data/tickets_labelled.csv` contains **800** support ticket records across **5** columns:
- `ticket_id`: Ticket identifier
- `title`: Short ticket title/summary
- `description`: Detailed ticket description
- `channel`: Intake channel (loaded in the DataFrame; not used as a model feature)
- `priority`: Ground-truth priority label (`Critical`, `High`, `Medium`, `Low`)

Observed data quality output from `ticket_priority_classifier.py`:
- **Missing values:** `0` across all 5 columns (`ticket_id: 0`, `title: 0`, `description: 0`, `channel: 0`, `priority: 0`)
- **Required columns check:** Verified presence of `title`, `description`, and `priority`
- **Empty text check:** Verified `0` empty cleaned ticket texts (`(X == "").any()` is False)
- **Minimum class size check:** Verified `y.value_counts().min() >= 5`

## 6. Dataset Size and Class Distribution
- **Total records:** 800
- **Total usable records:** 800
- **Priority distribution:**
  - `Critical`: 69
  - `High`: 183
  - `Medium`: 304
  - `Low`: 244
- **Stratified Train-Test Split (80% / 20%, `random_state=42`, `stratify=y`):**
  - **Training samples:** 640
  - **Testing samples:** 160

## 7. Preprocessing
Implemented directly in `ticket_priority_classifier.py`:
- Concatenated `title` and `description`: `df["title"].fillna("") + " " + df["description"].fillna("")`.
- Applied `clean_text(text)`: converted to string, lowercased (`.lower()`), collapsed repeated whitespace (`re.sub(r"\s+", " ", text)`), and stripped leading/trailing spaces (`.strip()`).
- Normalized `priority` labels via `.astype(str).str.strip().str.title()`, yielding `['Critical', 'High', 'Low', 'Medium']`.
- Placed `TfidfVectorizer` inside a Scikit-learn `Pipeline` so vocabulary fitting and IDF calculation occur strictly on training folds / training data without test leakage.

## 8. Model Architecture
Scikit-learn `Pipeline`:
1. `"tfidf"`: `TfidfVectorizer(ngram_range=(1, 2))`
2. `"classifier"`: `LogisticRegression(max_iter=1000, random_state=42)`

## 9. Training Configuration
- **Data split:** `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` (640 train / 160 test)
- **Cross-validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` executed on `X_train` and `y_train` only
- **TF-IDF configuration:** `ngram_range=(1, 2)`
- **Logistic Regression configuration:** `max_iter=1000`, `random_state=42`
- **Random seed:** `RANDOM_STATE = 42`

## 10. Cross-Validation Results
5-fold Stratified Cross-Validation on the 640 training records (`cross_validate` mean +/- std):

| Metric | Mean | Std |
| :--- | :---: | :---: |
| `precision_macro` | 0.9462 | +/- 0.0120 |
| `recall_macro` | 0.9354 | +/- 0.0107 |
| `f1_macro` | 0.9400 | +/- 0.0093 |

## 11. Test Evaluation Metrics
Evaluated on the 160 untouched test records:
- **Test Accuracy:** `0.8938`

**Classification Report (exact terminal output):**

| Class | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Critical` | 0.92 | 0.86 | 0.89 | 14 |
| `High` | 0.85 | 0.81 | 0.83 | 36 |
| `Low` | 0.92 | 0.98 | 0.95 | 49 |
| `Medium` | 0.89 | 0.89 | 0.89 | 61 |
| **accuracy** | — | — | **0.89** | **160** |
| **macro avg** | **0.90** | **0.88** | **0.89** | **160** |
| **weighted avg** | **0.89** | **0.89** | **0.89** | **160** |

## 12. Error Analysis
- **Total misclassified tickets:** `17` out of `160` test records.
- **Misclassified test examples observed in terminal output:**
  1. `slow checkout checkout takes over 30 seconds during evening hours not sure if it's related.` — Actual: `Medium` | Predicted: `High`
  2. `add dark mode request to add a dark mode option in settings not sure if it's related.` — Actual: `Medium` | Predicted: `Low`
  3. `email notifications delayed order confirmation emails arrive an hour late please help.` — Actual: `High` | Predicted: `Medium`
  4. `orders not syncing to warehouse no orders have reached the warehouse system since last night, dispatch is blocked` — Actual: `High` | Predicted: `Critical`
  5. `wrong delivery date shown order o100132 shows the wrong expected delivery date raised by support team.` — Actual: `High` | Predicted: `Medium`
  6. `report export slow the monthly sales export takes 5 minutes seen since morning.` — Actual: `High` | Predicted: `Medium`
  7. `wrong delivery date shown order o100895 shows the wrong expected delivery date not sure if it's related.` — Actual: `High` | Predicted: `Medium`
  8. `search results not relevant searching for "mouse" shows bedsheets first thanks.` — Actual: `Low` | Predicted: `Medium`
  9. `profile photo upload fails uploading a png profile photo shows an error seen since morning.` — Actual: `High` | Predicted: `Medium`
  10. `invoice amounts wrong gst is calculated twice on invoices for some orders not sure if it's related.` — Actual: `Critical` | Predicted: `High`
  11. `slow checkout checkout takes over 30 seconds during evening hours urgent!!` — Actual: `Medium` | Predicted: `High`
  12. `email notifications delayed order confirmation emails arrive an hour late` — Actual: `High` | Predicted: `Medium`
  13. `footer link outdated the footer still links to last year's offers page urgent please fix today` — Actual: `Medium` | Predicted: `Low`
  14. `login fails for some users users on older android versions cannot log in raised by support team.` — Actual: `Medium` | Predicted: `High`
  15. `invoice amounts wrong gst is calculated twice on invoices for some orders urgent!!` — Actual: `Critical` | Predicted: `High`
  16. `footer link outdated the footer still links to last year's offers page urgent please fix today` — Actual: `Medium` | Predicted: `Low`
  17. `footer link outdated the footer still links to last year's offers page thanks.` — Actual: `Medium` | Predicted: `Low`
- **Likely causes of misclassification:**
  - **Conflicting labels on recurring templates:** Identical or near-identical issue texts appear with different ground-truth labels in the dataset (for example, `footer link outdated ... urgent please fix today` appears with `Medium` in test despite most footer-link tickets being `Low`, and `invoice amounts wrong` appears as `Critical` in two test records whereas most invoice tickets are `High`).
  - **Weak/ambiguous urgency cues:** Remarks such as `urgent!!`, `urgent please fix today`, `please help.`, `not sure if it's related.`, and `thanks.` appear across multiple priority tiers and do not reliably distinguish minority overrides from the base issue pattern.
  - **Adjacent-tier ambiguity:** All 17 errors occur between neighboring severity levels (`Critical`/`High`, `High`/`Medium`, `Medium`/`Low`).

## 13. Model Limitations
- **Text-only input features:** The pipeline uses concatenated `title` and `description` text only and ignores `channel`.
- **Bag-of-n-grams vocabulary dependence:** `TfidfVectorizer(ngram_range=(1, 2))` relies on word/bigram overlap with training tickets. During sample reload verification, the novel phrasing `"Application server is completely unavailable"` was predicted as `High` rather than `Critical` because training `Critical` examples use different phrasing (e.g., `"production site not loading"`, `"payment gateway down"`, `"orders not syncing to warehouse"`).
- **Cross-validation vs. test gap:** 5-fold CV macro F1 on the 640 training samples (`0.9400`) is higher than test macro F1 (`0.89`), reflecting variance across splits and conflicting labels on recurring ticket templates in the 160-record test set.
- **Class imbalance:** `Critical` has the fewest samples (69 total; 14 in test), making `Critical` metrics more sensitive to individual misclassifications (`Critical` recall `0.86`).
- **Script structure:** `ticket_priority_classifier.py` executes as a top-level script without an `if __name__ == "__main__":` guard, so importing it triggers a full training run.
- **Inference preprocessing note:** The reload verification block passes raw strings directly to `loaded_model.predict(sample_tickets)` without calling `clean_text(...)`; `TfidfVectorizer` still lowercases text by default, though callers should normalize whitespace if inputs contain irregular spacing.

## 14. Ethical Considerations
- **Missed high-severity escalations:** Misclassifying `Critical` tickets as `High` (e.g., double-GST invoicing errors) or `High` tickets as `Medium` could delay urgent customer remediation if deployed without human review.
- **Tone/remark bias:** Relying on surface wording (`urgent!!`, `thanks.`) risks inconsistent prioritization depending on how a customer or agent phrased the request rather than actual business impact.
- **Recommended safeguard:** Use predictions as decision-support suggestions alongside human triage and explicit incident/SLA rules.

## 15. Reproducibility
- Fixed `RANDOM_STATE = 42` for `train_test_split`, `StratifiedKFold(shuffle=True)`, and `LogisticRegression`.
- Dataset remains unmodified in `data/tickets_labelled.csv`.
- Reproduce the terminal run from `ticket_priority_classifier/`:
  ```bash
  python ticket_priority_classifier.py
  ```

## 16. Saved Model Location
`artifacts/ticket_priority_model.joblib` (verified via `joblib.load` with `Model Reload Verification: SUCCESS`).
