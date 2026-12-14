
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "support_tickets.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Load raw dataset
df = pd.read_csv(RAW_FILE)

print("=" * 55)
print("SUPPORT TICKET DATA PREPARATION")
print("=" * 55)

print("\nOriginal dataset shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())


# Remove records with missing text or labels
df = df.dropna(subset=["text", "category", "priority"])

# Clean text and labels
for column in ["text", "category", "priority"]:
    df[column] = df[column].astype(str).str.strip().str.lower()

# Remove empty text
df = df[df["text"] != ""]

# Remove duplicate ticket descriptions
before_cleaning = len(df)

df = df.drop_duplicates(subset=["text"])

duplicates_removed = before_cleaning - len(df)

df = df.reset_index(drop=True)

print("\nCleaned dataset shape:", df.shape)
print("Duplicates removed:", duplicates_removed)


# Check category balance
category_counts = df["category"].value_counts().sort_index()

print("\nCategory distribution:")
print(category_counts)


# Check priority balance
priority_counts = df["priority"].value_counts().sort_index()

print("\nPriority distribution:")
print(priority_counts)


# Save cleaned dataset
df.to_csv(
    PROCESSED_DIR / "cleaned_tickets.csv",
    index=False
)


# Create combined stratification label
df["stratify_label"] = (
    df["category"] + "_" + df["priority"]
)


# Split 70% training and 30% temporary data
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["stratify_label"]
)


# Split remaining 30% equally into validation and testing
validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["stratify_label"]
)


# Remove temporary stratification column
train_df = train_df.drop(columns=["stratify_label"])
validation_df = validation_df.drop(columns=["stratify_label"])
test_df = test_df.drop(columns=["stratify_label"])


# Save datasets
train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)

validation_df.to_csv(
    PROCESSED_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False
)


# Display split information
print("\n" + "=" * 55)
print("DATASET SPLIT SUMMARY")
print("=" * 55)

print(f"\nTraining records: {len(train_df)}")
print(f"Validation records: {len(validation_df)}")
print(f"Testing records: {len(test_df)}")

for name, split_df in [
    ("TRAINING", train_df),
    ("VALIDATION", validation_df),
    ("TESTING", test_df)
]:
    print(f"\n{name} category counts:")
    print(split_df["category"].value_counts().sort_index())

    print(f"\n{name} priority counts:")
    print(split_df["priority"].value_counts().sort_index())


# Generate dataset summary report
summary = [
    "SUPPORT TICKET DATASET SUMMARY",
    "=" * 45,
    f"\nTotal cleaned records: {len(df)}",
    f"Duplicates removed: {duplicates_removed}",
    "\nCategory distribution:",
    category_counts.to_string(),
    "\nPriority distribution:",
    priority_counts.to_string(),
    "\nDataset splits:",
    f"Training: {len(train_df)}",
    f"Validation: {len(validation_df)}",
    f"Testing: {len(test_df)}"
]

report_file = REPORT_DIR / "dataset_summary.txt"

report_file.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print("\nData preparation completed successfully!")
print("Summary saved to:", report_file)
