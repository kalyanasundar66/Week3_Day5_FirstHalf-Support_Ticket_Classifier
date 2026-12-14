
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
VALIDATION_PATH = BASE_DIR / "data" / "processed" / "validation.csv"

REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("=" * 65)
print("SUPPORT TICKET BASELINE MODEL")
print("=" * 65)

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train = train_df["text"].astype(str)
X_validation = validation_df["text"].astype(str)

print("\nTraining records:", len(train_df))
print("Validation records:", len(validation_df))


# ==========================================================
# 3. CREATE TF-IDF + LOGISTIC REGRESSION PIPELINE
# ==========================================================

def create_pipeline():

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                max_features=10000
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        )
    ])

    return pipeline


# ==========================================================
# 4. HYPERPARAMETER TUNING
# ==========================================================

parameter_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1, 10]
}

cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================================
# 5. EXPLAIN POSSIBLE CONFUSION
# ==========================================================

def explain_confusion(row, target_name):

    ticket = row["ticket_text"].lower()

    if target_name == "category":

        if any(word in ticket for word in [
            "billing", "payment", "invoice", "refund", "charge"
        ]):
            return (
                "Payment-related wording may overlap with "
                "account information or subscription issues."
            )

        elif any(word in ticket for word in [
            "account", "login", "password", "access", "verification"
        ]):
            return (
                "Account access wording may overlap with "
                "technical problems such as login failures."
            )

        elif any(word in ticket for word in [
            "delivery", "shipping", "package", "shipment", "address"
        ]):
            return (
                "Delivery-related wording may overlap with "
                "product complaints or order issues."
            )

        elif any(word in ticket for word in [
            "product", "defective", "replacement", "quality"
        ]):
            return (
                "Product quality problems may overlap with "
                "technical support issues."
            )

        elif any(word in ticket for word in [
            "website", "application", "system", "software", "dashboard"
        ]):
            return (
                "Technical symptoms may have multiple possible causes."
            )

        else:
            return (
                "The ticket wording may be similar to another "
                "category and needs manual review."
            )

    else:

        if any(word in ticket for word in [
            "immediate", "urgent", "blocking", "cannot continue",
            "major disruption", "escalate"
        ]):
            return (
                "Urgency-related wording may make the priority "
                "classification less certain."
            )

        elif any(word in ticket for word in [
            "convenient", "normal support hours", "manageable",
            "when convenient"
        ]):
            return (
                "The wording suggests a lower urgency, but the "
                "actual business impact may need review."
            )

        elif any(word in ticket for word in [
            "as soon as possible", "earliest", "inconvenience",
            "delaying"
        ]):
            return (
                "The ticket describes an impact that may fall "
                "between medium and high priority."
            )

        else:
            return (
                "The urgency and business impact may not be "
                "clearly expressed in the ticket."
            )


# ==========================================================
# 6. TRAIN AND EVALUATE EACH CLASSIFIER
# ==========================================================

models = {}
results = []


def train_classifier(target_name):

    print("\n" + "=" * 65)
    print(f"TRAINING {target_name.upper()} CLASSIFIER")
    print("=" * 65)

    y_train = train_df[target_name].astype(str)
    y_validation = validation_df[target_name].astype(str)

    grid_search = GridSearchCV(
        estimator=create_pipeline(),
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=cross_validation,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    models[target_name] = best_model

    predictions = best_model.predict(X_validation)

    # ------------------------------------------------------
    # Evaluation metrics
    # ------------------------------------------------------

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro"
    )

    results.append({
        "target": target_name,
        "best_parameters": str(grid_search.best_params_),
        "cross_validation_macro_f1": round(
            grid_search.best_score_, 4
        ),
        "validation_accuracy": round(accuracy, 4),
        "validation_macro_f1": round(macro_f1, 4)
    })

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-Validation Macro F1:")
    print(round(grid_search.best_score_, 4))

    print("\nValidation Accuracy:")
    print(round(accuracy, 4))

    print("\nValidation Macro F1:")
    print(round(macro_f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_validation,
            predictions,
            zero_division=0
        )
    )

    # ------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------

    labels = best_model.named_steps["classifier"].classes_

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    print("\nConfusion Matrix:")
    print(matrix_df)

    matrix_df.to_csv(
        REPORTS_DIR / f"{target_name}_confusion_matrix.csv"
    )

    # ------------------------------------------------------
    # Prediction confidence and error analysis
    # ------------------------------------------------------

    probabilities = best_model.predict_proba(X_validation)

    class_labels = best_model.named_steps["classifier"].classes_

    analysis_rows = []
    error_rows = []
    correct_rows = []

    for index, (actual, predicted) in enumerate(
        zip(y_validation, predictions)
    ):

        sorted_indices = probabilities[index].argsort()[::-1]

        top_class = class_labels[sorted_indices[0]]
        second_class = class_labels[sorted_indices[1]]

        top_confidence = probabilities[index, sorted_indices[0]]
        second_confidence = probabilities[index, sorted_indices[1]]

        margin = top_confidence - second_confidence

        row = {
            "ticket_text": X_validation.iloc[index],
            "actual": actual,
            "predicted": predicted,
            "top_predicted_class": top_class,
            "second_class": second_class,
            "prediction_confidence": round(top_confidence, 4),
            "second_class_confidence": round(second_confidence, 4),
            "confidence_margin": round(margin, 4),
            "correct_prediction": actual == predicted
        }

        analysis_rows.append(row)

        if actual != predicted:
            error_rows.append(row)
        else:
            correct_rows.append(row)

    # ------------------------------------------------------
    # Select up to 10 confusing examples.
    # Incorrect predictions are preferred.
    # If fewer than 10 errors exist, supplement with the
    # least-confident correct predictions.
    # ------------------------------------------------------

    error_df = pd.DataFrame(error_rows)
    correct_df = pd.DataFrame(correct_rows)

    if not error_df.empty:
        error_df = error_df.sort_values(
            by="confidence_margin",
            ascending=True
        )

    if not correct_df.empty:
        correct_df = correct_df.sort_values(
            by="confidence_margin",
            ascending=True
        )

    selected_rows = []

    if not error_df.empty:
        selected_rows.extend(
            error_df.to_dict("records")
        )

    remaining = 10 - len(selected_rows)

    if remaining > 0 and not correct_df.empty:
        selected_rows.extend(
            correct_df.head(remaining).to_dict("records")
        )

    analysis_df = pd.DataFrame(selected_rows)

    # ------------------------------------------------------
    # Add possible explanation and review note
    # ------------------------------------------------------

    if not analysis_df.empty:

        analysis_df["possible_reason"] = analysis_df.apply(
            lambda row: explain_confusion(row, target_name),
            axis=1
        )

        analysis_df["review_note"] = analysis_df[
            "correct_prediction"
        ].apply(
            lambda correct:
                "Least-confident correct prediction; manually review."
                if correct
                else "Incorrect prediction; manually review."
        )

    # ------------------------------------------------------
    # Save error analysis
    # ------------------------------------------------------

    analysis_path = (
        REPORTS_DIR / f"{target_name}_error_analysis.csv"
    )

    analysis_df.to_csv(
        analysis_path,
        index=False
    )

    print("\nIncorrect predictions:", len(error_rows))

    if len(error_rows) == 0:
        print(
            "\nNo incorrect predictions. "
            "Showing the 10 least-confident correct predictions."
        )
    else:
        print("\nShowing incorrect predictions first.")

    print("\nSelected Error Analysis Examples:")
    print(analysis_df.to_string(index=False))

    print("\nError analysis saved to:")
    print(analysis_path)


# ==========================================================
# 7. TRAIN BOTH CLASSIFIERS
# ==========================================================

train_classifier("category")
train_classifier("priority")


# ==========================================================
# 8. SAVE BASELINE MODELS USING JOBLIB
# ==========================================================

model_path = MODELS_DIR / "baseline_models.joblib"

joblib.dump(models, model_path)

print("\nBaseline models saved to:")
print(model_path)


# ==========================================================
# 9. SAVE FINAL METRICS
# ==========================================================

results_df = pd.DataFrame(results)

metrics_path = REPORTS_DIR / "baseline_metrics.csv"

results_df.to_csv(
    metrics_path,
    index=False
)

print("\nFINAL VALIDATION RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nMetrics saved to:")
print(metrics_path)

print("\nBaseline training completed successfully!")