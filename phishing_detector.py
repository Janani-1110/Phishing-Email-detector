import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Load dataset
data = pd.read_csv("emails.csv")

# Feature Engineering
def preprocess(text):
    text = text.lower()

    text = re.sub(r"http\S+", " URL ", text)

    text = re.sub(r"[^a-zA-Z ]", "", text)

    return text

data["text"] = data["text"].apply(preprocess)

# Features and Labels
X = data["text"]
y = data["label"]

# Convert text to numerical vectors
vectorizer = TfidfVectorizer(stop_words="english")

X_vectorized = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.3,
    random_state=42
)

# Train Model
model = MultinomialNB()

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:")
print(round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# User Input Testing
print("\n------ Email Scanner ------")

email = input("Enter email text:\n")

email = preprocess(email)

email_vector = vectorizer.transform([email])

prediction = model.predict(email_vector)

print("\nResult:")

if prediction[0] == "phishing":
    print("⚠️ PHISHING EMAIL DETECTED")
else:
    print("✅ SAFE EMAIL")