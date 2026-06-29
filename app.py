from flask import Flask, render_template, request
import joblib
import re
from nltk.corpus import stopwords

app = Flask(__name__)

# Load the trained model and vectorizer
model = joblib.load("logistic_regression_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    user_text = ""
    if request.method == "POST":
        user_text = request.form["news_text"]
        cleaned = clean_text(user_text)
        vec = vectorizer.transform([cleaned])
        result = model.predict(vec)[0]
        prediction = "FAKE" if result == 1 else "REAL"
    return render_template("index.html", prediction=prediction, user_text=user_text)

if __name__ == "__main__":
    app.run(debug=True)
