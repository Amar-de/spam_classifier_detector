from flask import Flask, render_template, request, jsonify
import joblib
import os
import re
import string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "spam_classifier_model.pkl")
model = None

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    app.logger.error("Failed to load model from %s: %s", MODEL_PATH, exc)
    model = None


# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    return text


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": "Model is not available on the server."
        }), 500

    data = request.get_json(silent=True)
    if not data or "email" not in data:
        return jsonify({
            "error": "Invalid request payload."
        }), 400

    email = data["email"]
    cleaned = clean_text(email)

    try:
        prediction = model.predict([cleaned])[0]
    except Exception as exc:
        return jsonify({
            "error": "Prediction failed.",
            "details": str(exc)
        }), 500

    if prediction == 1:
        result = "SPAM 🚨"
        message = "Warning! This email looks suspicious."
    else:
        result = "NOT SPAM ✅"
        message = "This email appears to be safe."

    return jsonify({
        "prediction": result,
        "message": message
    })


if __name__ == "__main__":
    app.run(debug=True)