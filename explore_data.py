import pandas as pd

# Load the dataset
df = pd.read_csv("data/WELFake_Dataset.csv")

# Basic info
print("Shape (rows, columns):", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nFirst 3 rows:")
print(df.head(3))
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nLabel distribution:")
print(df["label"].value_counts())
