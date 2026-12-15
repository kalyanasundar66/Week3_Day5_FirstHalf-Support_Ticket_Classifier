# Support Ticket Classifier

## 1. Project Overview

This project focuses on developing a machine learning-based text classification system for customer support tickets.

The objective is to classify customer support tickets based on two targets:

- **Category:** Billing, Technical Support, Account Access, Shipping and Product.
- **Priority:** Low, Medium and High.

## 2. Dataset Description

A synthetic customer support ticket dataset was generated using Python.

The dataset contains 600 support tickets with the following columns:

| Column | Description |
|---|---|
| ticket_id | Unique ticket identifier |
| text | Customer support ticket description |
| category | Support ticket category |
| priority | Ticket priority level |

### Dataset Source

Source: Custom synthetic dataset generated using Python.

The dataset was created for educational purposes. It contains realistic examples of customer support issues and does not contain actual customer information.

### Dataset Summary

- Total records: 600
- Total features: 1 text feature
- Target variables: 2
- Categories: 5
- Priority levels: 3
- Missing values: 0
- Duplicate descriptions: 0

## 3. Category Distribution

| Category | Count |
|---|---:|
| Account Access | 120 |
| Billing | 120 |
| Product | 120 |
| Shipping | 120 |
| Technical Support | 120 |
| **Total** | **600** |

## 4. Priority Distribution

| Priority | Count |
|---|---:|
| High | 200 |
| Low | 200 |
| Medium | 200 |
| **Total** | **600** |

Both classification targets have balanced class distributions.

## 5. Data Cleaning

The following preprocessing steps were performed:

1. Loaded the raw CSV dataset using Pandas.
2. Checked missing values.
3. Converted ticket text to lowercase.
4. Removed leading and trailing spaces.
5. Removed duplicate ticket descriptions.
6. Checked category and priority class balance.

No missing values or duplicate descriptions were found in the generated dataset.

## 6. Train, Validation and Test Split

The cleaned dataset was divided using stratified sampling.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 420 | 70% |
| Validation | 90 | 15% |
| Testing | 90 | 15% |
| **Total** | **600** | **100%** |

Stratification was performed using combined category and priority labels to preserve their joint distribution.

- Random state: 42
- Training data: 70%
- Validation data: 15%
- Testing data: 15%

## 7. Project Structure

```text
Support_Ticket_Classifier/
├── data/
│   ├── raw/
│   │   └── support_tickets.csv
│   └── processed/
│       ├── cleaned_tickets.csv
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
├── models/
│   ├── baseline_models.joblib
│   └── char_ngram_models.joblib
├── reports/
│   ├── dataset_summary.txt
│   ├── baseline_metrics.csv
│   ├── char_ngram_comparison.csv
│   ├── category_confusion_matrix.csv
│   ├── priority_confusion_matrix.csv
│   ├── category_error_analysis.csv
│   ├── priority_error_analysis.csv
│   ├── test_metrics.csv
│   ├── test_category_confusion_matrix.csv
│   └── test_priority_confusion_matrix.csv
├── src/
│   ├── generate_dataset.py
│   ├── prepare_data.py
│   ├── train_baseline.py
│   ├── compare_char_ngrams.py
│   └── evaluate_test.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- VS Code
- Git and GitHub

## 9. How to Run

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Generate the Dataset

```bash
python -m src.generate_dataset
```

### Step 3: Clean and Prepare the Dataset

```bash
python -m src.prepare_data
```

### Step 4: Train Baseline Models

```bash
python -m src.train_baseline
```

### Step 5: Compare Word and Character N-grams

```bash
python -m src.compare_char_ngrams
```

### Step 6: Evaluate Baseline Models on Test Data

```bash
python -m src.evaluate_test
```

This step evaluates the trained category and priority classifiers using the separate test dataset and generates final evaluation reports.

**Note:** The test dataset should remain separate from model training, cross-validation and hyperparameter selection.

## 10. Output Files

### Dataset Files

- `data/raw/support_tickets.csv`
- `data/processed/cleaned_tickets.csv`
- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/processed/test.csv`

### Model Files

- `models/baseline_models.joblib`
- `models/char_ngram_models.joblib`

### Report Files

- `reports/dataset_summary.txt`
- `reports/baseline_metrics.csv`
- `reports/char_ngram_comparison.csv`
- `reports/category_confusion_matrix.csv`
- `reports/priority_confusion_matrix.csv`
- `reports/category_error_analysis.csv`
- `reports/priority_error_analysis.csv`
- `reports/test_metrics.csv`
- `reports/test_category_confusion_matrix.csv`
- `reports/test_priority_confusion_matrix.csv`

## 11. Baseline Model Results

Two TF-IDF + Logistic Regression classifiers were trained:

- Category classification
- Priority classification

### Validation Performance

| Target | Accuracy | Macro F1 |
|---|---:|---:|
| Category | 100% | 1.00 |
| Priority | 100% | 1.00 |

Five-fold stratified cross-validation was used for hyperparameter tuning.

### Error Analysis

Both classifiers produced zero incorrect predictions on the validation set.

The 10 least-confident correct predictions were saved for manual review:

- `reports/category_error_analysis.csv`
- `reports/priority_error_analysis.csv`

Since there were no incorrect predictions, the error analysis files contain the least-confident correct predictions rather than misclassified examples.

The `possible_reason` column provides heuristic suggestions for manual review. These suggestions are not confirmed explanations of the model's decisions.

## 12. Character N-gram Bonus

Compared word-based TF-IDF with combined word and character TF-IDF features.

| Target | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Category | Word TF-IDF | 100% | 1.00 |
| Category | Word + Character TF-IDF | 100% | 1.00 |
| Priority | Word TF-IDF | 100% | 1.00 |
| Priority | Word + Character TF-IDF | 100% | 1.00 |

Character n-grams matched the baseline performance but did not improve the validation metrics.

## 13. Limitations

- The dataset contains 600 synthetically generated support tickets.
- The perfect validation and test results should not be interpreted as guaranteed real-world performance.
- Predefined synthetic text templates may make classification easier than real-world support tickets.
- Evaluation on diverse, independently collected real-world support tickets is needed to assess generalization.

## 14. Conclusion

The project successfully generated and prepared 600 synthetic customer support tickets.

Data cleaning, preprocessing, class distribution checks and stratified dataset splitting were completed.

Two baseline text classification models were developed using TF-IDF and Logistic Regression to predict ticket categories and priorities.

Hyperparameter tuning, five-fold cross-validation, validation evaluation, confusion matrices and error analysis were completed.

A bonus experiment comparing word-based TF-IDF with combined word and character n-gram features was also completed.

The final test-set evaluation was performed using 90 unseen test records for both classification targets.

The project demonstrates an end-to-end introductory machine learning workflow for customer support ticket classification.

## 15. Final Test Set Evaluation

The baseline models were evaluated on a separate test dataset containing 90 support tickets.

### Test Performance

| Classification Target | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Category | 100% | 1.0000 |
| Priority | 100% | 1.0000 |

### Category Classification

- Test samples: 90
- Correct predictions: 90
- Incorrect predictions: 0
- All five categories achieved precision, recall and F1-score of 1.00.

### Priority Classification

- Test samples: 90
- Correct predictions: 90
- Incorrect predictions: 0
- All three priority classes achieved precision, recall and F1-score of 1.00.

### Test Evaluation Reports

- `reports/test_metrics.csv`
- `reports/test_category_confusion_matrix.csv`
- `reports/test_priority_confusion_matrix.csv`

### Dataset Limitation

The dataset used in this project is synthetically generated using predefined support-ticket templates. The high evaluation scores reflect performance on this controlled dataset and should not be interpreted as guaranteed performance on real-world support tickets.

Evaluation on diverse, independently collected real-world data is necessary to assess generalization.