import pandas as pd
import re
from nltk.corpus import stopwords

# Load dataset
df = pd.read_csv("data/WELFake_Dataset.csv")

# Drop the unnamed index column
df = df.drop(columns=["Unnamed: 0"])

# Drop rows with missing title or text
df = df.dropna(subset=["title", "text"])

# Combine title + text into one field for richer signal
df["content"] = df["title"] + " " + df["text"]

# Load English stopwords
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)  # remove punctuation/numbers
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

print("Cleaning text... this may take a minute or two for 72k rows.")
df["clean_content"] = df["content"].apply(clean_text)

print("\nDone. Shape after cleaning:", df.shape)
print("\nSample cleaned row:")
print(df[["title", "clean_content", "label"]].iloc[0])

# Save the cleaned dataset for the next step (model training)
df[["clean_content", "label"]].to_csv("data/cleaned_data.csv", index=False)
print("\nSaved cleaned data to data/cleaned_data.csv")
