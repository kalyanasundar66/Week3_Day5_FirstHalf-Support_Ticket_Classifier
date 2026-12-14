
import random
from pathlib import Path

import pandas as pd


# Set random seed for reproducible results
random.seed(42)

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


# Support ticket categories
ticket_issues = {
    "billing": [
        "incorrect amount charged on my invoice",
        "refund not received after payment",
        "duplicate payment deducted from my account",
        "unexpected charges on monthly bill",
        "invoice contains incorrect tax details",
        "payment transaction failed",
        "subscription payment charged twice",
        "request to update billing information"
    ],

    "technical support": [
        "application crashes when opening dashboard",
        "website is not loading properly",
        "unable to upload documents",
        "software displays an unexpected error",
        "system becomes very slow during usage",
        "mobile application keeps freezing",
        "email notifications are not working",
        "unable to download generated reports"
    ],

    "account access": [
        "unable to log in to my account",
        "password reset link is not working",
        "account has been locked unexpectedly",
        "two factor authentication is failing",
        "not receiving account verification email",
        "request to change registered email address",
        "account login details are not accepted",
        "unable to access my user profile"
    ],

    "shipping": [
        "order has not arrived at the expected address",
        "package tracking information is not updating",
        "received a damaged delivery package",
        "wrong item delivered to my address",
        "delivery date keeps getting postponed",
        "package marked delivered but not received",
        "request to change delivery address",
        "shipment is still showing as pending"
    ],

    "product": [
        "product is not working as expected",
        "received a defective product",
        "product features are different from description",
        "request for product replacement",
        "missing accessories in product package",
        "product quality is not satisfactory",
        "unable to configure purchased product",
        "product stopped working after installation"
    ]
}


customer_context = [
    "i have already contacted customer support",
    "this issue started after my recent purchase",
    "i have tried the suggested troubleshooting steps",
    "please check the issue and provide an update",
    "i need assistance from your support team"
]


priority_details = {
    "low": [
        "there is no immediate impact on my work",
        "this can be addressed during normal support hours",
        "i would appreciate a response when convenient",
        "the issue is manageable at the moment",
        "please resolve this at your convenience"
    ],

    "medium": [
        "this is affecting my regular activities",
        "i need this resolved as soon as possible",
        "the issue is causing some inconvenience",
        "please provide an update at the earliest",
        "this is delaying my usual work"
    ],

    "high": [
        "this is completely blocking my business operations",
        "i cannot continue my work until this is fixed",
        "this requires immediate attention",
        "the issue is causing a major service disruption",
        "please escalate this issue urgently"
    ]
}


# Generate customer support tickets
tickets = []
ticket_id = 1

for category, issues in ticket_issues.items():

    for priority, urgency_messages in priority_details.items():

        for issue in issues:

            for index, context in enumerate(customer_context):

                ticket_text = (
                    f"customer reports {issue}. "
                    f"{context}. "
                    f"{urgency_messages[index]}."
                )

                tickets.append({
                    "ticket_id": ticket_id,
                    "text": ticket_text,
                    "category": category,
                    "priority": priority
                })

                ticket_id += 1


# Convert records into a DataFrame
df = pd.DataFrame(tickets)

# Shuffle the records
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save dataset
output_file = RAW_DIR / "support_tickets.csv"

df.to_csv(output_file, index=False)


# Display dataset information
print("=" * 60)
print("SUPPORT TICKET DATASET GENERATION")
print("=" * 60)

print("\nDataset shape:", df.shape)
print("Total tickets:", len(df))

print("\nCategory distribution:")
print(df["category"].value_counts().sort_index())

print("\nPriority distribution:")
print(df["priority"].value_counts().sort_index())

print("\nSample tickets:")
print(df.head(5).to_string(index=False))

print("\nDataset saved successfully!")
print(output_file)
