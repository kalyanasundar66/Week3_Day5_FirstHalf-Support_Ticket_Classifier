
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
validation_df = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_df["text"].astype(str)
X_validation = validation_df["text"].astype(str)

print("=" * 65)
print("WORD TF-IDF VS WORD + CHARACTER TF-IDF")
print("=" * 65)

print("Training records:", len(train_df))
print("Validation records:", len(validation_df))


# --------------------------------------------------
# 3. CREATE MODELS
# --------------------------------------------------

def create_word_model(ngram_range):

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                max_features=10000,
                ngram_range=ngram_range
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=0.1,
                max_iter=2000,
                random_state=42
            )
        )
    ])


def create_word_char_model():

    combined_features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=10000
            )
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=20000
            )
        )
    ])

    return Pipeline([
        ("features", combined_features),
        (
            "classifier",
            LogisticRegression(
                C=0.1,
                max_iter=2000,
                random_state=42
            )
        )
    ])


# --------------------------------------------------
# 4. TRAIN AND COMPARE
# --------------------------------------------------

targets = {
    "category": {
        "ngram_range": (1, 2)
    },
    "priority": {
        "ngram_range": (1, 1)
    }
}

results = []
saved_models = {}

for target_name, settings in targets.items():

    print("\n" + "=" * 65)
    print(f"TARGET: {target_name.upper()}")
    print("=" * 65)

    y_train = train_df[target_name].astype(str)
    y_validation = validation_df[target_name].astype(str)

    models = {
        "Word TF-IDF": create_word_model(
            settings["ngram_range"]
        ),
        "Word + Character TF-IDF": create_word_char_model()
    }

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        accuracy = accuracy_score(
            y_validation,
            predictions
        )

        macro_f1 = f1_score(
            y_validation,
            predictions,
            average="macro"
        )

        print("Validation Accuracy:", round(accuracy, 4))
        print("Validation Macro F1:", round(macro_f1, 4))

        print("\nClassification Report:")
        print(
            classification_report(
                y_validation,
                predictions,
                zero_division=0
            )
        )

        results.append({
            "target": target_name,
            "model": model_name,
            "validation_accuracy": accuracy,
            "validation_macro_f1": macro_f1
        })

        saved_models[f"{target_name}_{model_name}"] = model


# --------------------------------------------------
# 5. SAVE COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = REPORTS_DIR / "char_ngram_comparison.csv"

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# Save trained models
model_path = MODELS_DIR / "char_ngram_models.joblib"

joblib.dump(saved_models, model_path)

print("\nComparison report saved to:")
print(results_path)

print("\nComparison models saved to:")
print(model_path)

print("\nCharacter n-gram comparison completed successfully!")
