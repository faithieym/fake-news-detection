# Fake News Detection System

A machine learning system that classifies news articles as REAL or FAKE, built using the WELFake dataset.

## Project Overview

This project was built as part of a university AI/data course team project under Professor Farhan Khan. My role on the team was **Data Collection and Preprocessing**.

## Dataset

- **Source:** WELFake Dataset (Kaggle)
- **Size:** 72,134 news articles (title + text + label)
- **After cleaning:** 71,537 rows (dropped rows with missing title/text)
- **Label distribution:** ~51% fake (1), ~49% real (0) — fairly balanced

## Pipeline

1. **Preprocessing** (`preprocess.py`): lowercasing, punctuation/number removal, stopword removal, combining title + text
2. **Feature extraction**: TF-IDF vectorization (top 5,000 features)
3. **Model training** (`train_models.py`): trained and compared three classifiers
4. **Web app** (`app.py`): Flask interface for live predictions using the best model

## Model Results

| Model | Accuracy |
|---|---|
| Logistic Regression | 95.40% |
| Decision Tree | 93.96% |
| Naive Bayes | 84.98% |

The Flask app uses **Logistic Regression**, the best-performing model.

## Known Limitation

The model performs best on full-length article text. Short, single-sentence inputs (especially without typical news-article structure, like wire-service datelines) can reduce prediction confidence/accuracy, since some learned signal comes from stylistic patterns common in the training data's real articles.

## How to Run

```bash
# Set up environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Download NLTK data (one-time)
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# Place WELFake_Dataset.csv inside the data/ folder

# Run preprocessing and training (one-time)
python3 preprocess.py
python3 train_models.py

# Start the web app
python3 app.py
```

Then open `http://localhost:5000` in your browser.

## Project Structure
