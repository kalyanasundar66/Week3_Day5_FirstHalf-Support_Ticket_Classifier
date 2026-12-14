# Support Ticket Classifier

## 1. Project Overview

This project focuses on preparing a customer support ticket dataset for text classification.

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
│   └── processed/
├── reports/
├── src/
│   ├── generate_dataset.py
│   └── prepare_data.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- VS Code
- Git and GitHub

## 9. How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Generate the dataset:

```bash
python -m src.generate_dataset
```

Clean and prepare the dataset:

```bash
python -m src.prepare_data
```

## 10. Output Files

- `data/raw/support_tickets.csv`
- `data/processed/cleaned_tickets.csv`
- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/processed/test.csv`
- `reports/dataset_summary.txt`

## 11. Conclusion

The dataset preparation process successfully generated 600 customer support tickets.

The dataset was cleaned, missing values and duplicates were checked, and class distributions were verified.

Stratified training, validation and testing datasets were successfully created using a 70/15/15 split.

The prepared dataset can be used in the next stage to develop a machine learning-based support ticket classification system.
