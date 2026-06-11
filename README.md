# 📧 AI Spam Email Detector

A Flask-based web application that uses machine learning to classify emails as spam or legitimate.

## Features

- **Real-time Classification**: Analyze emails instantly using a trained ML model
- **Text Preprocessing**: Automatic cleaning and normalization of email text
- **User-Friendly UI**: Simple, intuitive interface for email classification
- **Error Handling**: Graceful error messages and fallback support
- **Responsive Design**: Works on desktop and mobile devices

## Tech Stack

- **Backend**: Flask (Python)
- **ML**: scikit-learn (TfidfVectorizer, MultinomialNB)
- **Frontend**: HTML, CSS, JavaScript
- **Model Persistence**: joblib

## Project Structure

```
Spam_email_detector/
├── app.py                      # Flask application
├── train_model.py             # Model training script
├── spam_classifier_model.pkl  # Trained pipeline model
├── templates/
│   └── index.html             # Main UI
├── static/
│   ├── style.css              # Styling
│   └── script.js              # Frontend logic
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd Spam_email_detector
```

2. Install dependencies:
```bash
pip install flask scikit-learn joblib
```

3. (Optional) Retrain the model:
```bash
python train_model.py
```

## Usage

1. Start the Flask server:
```bash
python app.py
```

2. Open your browser to:
```
http://127.0.0.1:5000
```

3. Paste an email and click "Analyze Email"

## API Endpoints

### GET `/`
Returns the main HTML page.

### POST `/predict`
Classifies an email as spam or legitimate.

**Request**:
```json
{
  "email": "Your email text here"
}
```

**Response**:
```json
{
  "prediction": "SPAM 🚨 or NOT SPAM ✅",
  "message": "Explanation message"
}
```

## Model Details

The classifier uses:
- **Vectorizer**: TfidfVectorizer with English stop words
- **Classifier**: MultinomialNB (Naive Bayes)

Trained on a sample dataset of spam and legitimate emails.

## Limitations

- Sample dataset (10 emails) - for production, use a larger labeled dataset
- English-only support
- Simple text preprocessing

## Future Improvements

- Support for multiple languages
- Advanced preprocessing (lemmatization, stemming)
- Larger training dataset
- User feedback for model improvement
- Email attachment analysis
- Real-time model updates

## License

MIT License

## Author

Created with ❤️ for email spam detection
