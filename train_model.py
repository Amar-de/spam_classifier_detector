import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def build_sample_spam_dataset():
    texts = [
        "Congratulations! You've won a free vacation. Click here to claim.",
        "You have been selected for a prize. Reply with your bank details.",
        "Urgent: Your account has been compromised. Verify immediately.",
        "Free bitcoin giveaway today, limited time offer.",
        "Get your loan approved instantly with no credit check.",
        "Hi John, can we meet tomorrow to discuss the report?",
        "Please review the attached invoice and confirm payment.",
        "Let's schedule a call for the engineering update.",
        "Your Amazon order has shipped. Track your package here.",
        "Reminder: your dentist appointment is scheduled for next week."
    ]
    labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]  # 1 = spam, 0 = not spam
    return texts, labels


def train_and_save_pipeline(model_path="spam_classifier_model.pkl"):
    texts, labels = build_sample_spam_dataset()

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", MultinomialNB())
    ])

    pipeline.fit(texts, labels)
    joblib.dump(pipeline, model_path)
    print(f"Saved pipeline to {model_path}")


if __name__ == "__main__":
    train_and_save_pipeline()
