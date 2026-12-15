
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "baseline_models.joblib"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load unseen test dataset
test_df = pd.read_csv(TEST_PATH)

X_test = test_df["text"].astype(str)

print("=" * 65)
print("FINAL TEST SET EVALUATION")
print("=" * 65)
print("Test records:", len(test_df))

# Load trained baseline models
models = joblib.load(MODEL_PATH)

results = []

for target in ["category", "priority"]:

    print("\n" + "=" * 65)
    print(f"{target.upper()} CLASSIFIER")
    print("=" * 65)

    y_test = test_df[target].astype(str)
    model = models[target]

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    print("\nTest Accuracy:", round(accuracy, 4))
    print("Test Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test, predictions, zero_division=0
        )
    )

    labels = model.named_steps["classifier"].classes_

    matrix = confusion_matrix(
        y_test, predictions, labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    print("\nConfusion Matrix:")
    print(matrix_df)

    matrix_df.to_csv(
        REPORT_DIR / f"test_{target}_confusion_matrix.csv"
    )

    results.append({
        "target": target,
        "test_accuracy": round(accuracy, 4),
        "test_macro_f1": round(macro_f1, 4),
    })

# Save final test metrics
results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "test_metrics.csv",
    index=False,
)

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nTest evaluation reports saved successfully!")
