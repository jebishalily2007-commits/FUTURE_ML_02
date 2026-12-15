
import pandas as pd
import re

print("=" * 60)
print("SMARTSUPPORT AI - TEXT PREPROCESSING")
print("=" * 60)

# Load original dataset
df = pd.read_csv("data/support_tickets.csv")

# Select required columns only
df = df[[
    "Ticket Subject",
    "Ticket Description",
    "Ticket Type",
    "Ticket Priority"
]].copy()

# Combine subject and description
df["Ticket Text"] = (
    df["Ticket Subject"].fillna("") + " " +
    df["Ticket Description"].fillna("")
)

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Clean ticket text
df["Cleaned Text"] = df["Ticket Text"].apply(clean_text)

# Remove empty text and missing labels
df = df.dropna(
    subset=["Ticket Type", "Ticket Priority"]
)
df = df[df["Cleaned Text"].str.len() > 0]

# Save processed dataset
df.to_csv(
    "data/cleaned_support_tickets.csv",
    index=False
)

print("\nPREPROCESSING RESULTS")
print("-" * 40)
print("Original records:", 8469)
print("Processed records:", len(df))
print("Categories:", df["Ticket Type"].nunique())
print("Priority levels:", df["Ticket Priority"].nunique())

print("\nProcessed dataset saved successfully!")
print("File: data/cleaned_support_tickets.csv")

print("\nSAMPLE CLEANED TEXT")
print(df["Cleaned Text"].head(3).to_string(index=False))
