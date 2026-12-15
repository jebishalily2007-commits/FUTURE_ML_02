
import pandas as pd

print("=" * 60)
print("SMARTSUPPORT AI - DATASET INSPECTION")
print("=" * 60)

# Load dataset
df = pd.read_csv("data/support_tickets.csv")

# Dataset overview
print("\n1. DATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. FIRST 5 RECORDS")
print(df.head().to_string())

print("\n4. MISSING VALUES")
print(df.isnull().sum())

print("\n5. DATA TYPES")
print(df.dtypes)

print("\n6. DUPLICATE RECORDS")
print(df.duplicated().sum())

print("\n7. DATASET INSPECTION COMPLETED")


print("\n8. TICKET CATEGORY DISTRIBUTION")
print(df["Ticket Type"].value_counts())

print("\n9. TICKET PRIORITY DISTRIBUTION")
print(df["Ticket Priority"].value_counts())

print("\n10. UNIQUE TICKET CATEGORIES")
print(df["Ticket Type"].unique())

print("\n11. UNIQUE PRIORITY LEVELS")
print(df["Ticket Priority"].unique())
