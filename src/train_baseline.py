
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


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
VALIDATION_PATH = BASE_DIR / "data" / "processed" / "validation.csv"

REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("=" * 65)
print("SUPPORT TICKET BASELINE MODEL")
print("=" * 65)

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train = train_df["text"].astype(str)
X_validation = validation_df["text"].astype(str)

print("\nTraining records:", len(train_df))
print("Validation records:", len(validation_df))


# --------------------------------------------------
# 3. CREATE TF-IDF + LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------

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


# --------------------------------------------------
# 4. HYPERPARAMETER TUNING
# --------------------------------------------------

parameter_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1, 10]
}

cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 5. TRAIN AND EVALUATE EACH CLASSIFIER
# --------------------------------------------------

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
    # Store the trained model
    models[target_name] = best_model
    predictions = best_model.predict(X_validation)

    # Evaluation metrics
    accuracy = accuracy_score(y_validation, predictions)

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro"
    )
    
    # Store evaluation metrics
    results.append({
    "target": target_name,
    "best_parameters": str(grid_search.best_params_),
    "cross_validation_macro_f1": round(grid_search.best_score_, 4),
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

    # Confusion matrix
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

    
    # Save prediction analysis
    probabilities = best_model.predict_proba(X_validation)
    class_labels = best_model.named_steps["classifier"].classes_

    analysis_rows = []
    error_rows = []

    for index, (actual, predicted) in enumerate(
        zip(y_validation, predictions)
    ):
        # Sort probabilities from highest to lowest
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
            "second_predicted_class": second_class,
            "prediction_confidence": round(top_confidence, 4),
            "second_class_confidence": round(second_confidence, 4),
            "confidence_margin": round(margin, 4),
            "correct_prediction": actual == predicted
        }

        analysis_rows.append(row)

        if actual != predicted:
            error_rows.append(row)

    # Prefer incorrect predictions when they exist
    if error_rows:
        analysis_df = pd.DataFrame(error_rows)
        analysis_df = analysis_df.sort_values(
            by="confidence_margin",
            ascending=True
        ).head(10)

        analysis_type = "Incorrect predictions"

    else:
        # If no errors exist, show the 10 least-confident predictions
        analysis_df = pd.DataFrame(analysis_rows)
        analysis_df = analysis_df.sort_values(
            by="confidence_margin",
            ascending=True
        ).head(10)

        analysis_type = "10 least-confident correct predictions"

    # Add a review note without inventing an explanation
    analysis_df["review_note"] = (
        "Correct prediction; manually inspect wording and "
        "possible overlap with the second predicted class."
        if not error_rows
        else "Incorrect prediction; manually inspect the ticket "
             "wording and competing class."
    )

    analysis_df.to_csv(
        REPORTS_DIR / f"{target_name}_error_analysis.csv",
        index=False
    )

    print("\nIncorrect predictions:", len(error_rows))
    print("\nError Analysis:", analysis_type)
    print(analysis_df.to_string(index=False))


# --------------------------------------------------
# 6. TRAIN BOTH CLASSIFIERS
# --------------------------------------------------

train_classifier("category")
train_classifier("priority")


# --------------------------------------------------
# 7. SAVE BASELINE MODELS
# --------------------------------------------------

model_path = MODELS_DIR / "baseline_models.joblib"

joblib.dump(models, model_path)

print("\nBaseline models saved to:")
print(model_path)


# --------------------------------------------------
# 8. SAVE FINAL METRICS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORTS_DIR / "baseline_metrics.csv",
    index=False
)

print("\nFINAL VALIDATION RESULTS")
print("=" * 65)
print(results_df.to_string(index=False))

print("\nBaseline training completed successfully!")
