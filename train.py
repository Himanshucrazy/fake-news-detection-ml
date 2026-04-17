import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load data
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

# Labels
fake["label"] = 0
true["label"] = 1

# Balance data (IMPORTANT FIX 🔥)
min_len = min(len(fake), len(true))
fake = fake.sample(min_len, random_state=42)
true = true.sample(min_len, random_state=42)

# Combine
data = pd.concat([fake, true])

# Shuffle
data = data.sample(frac=1, random_state=42)

# Features
X = data["text"]
y = data["label"]

# Vectorization (improved)
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7, min_df=5)
X = vectorizer.fit_transform(X)

# Split (stratified 🔥)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

print("🔥 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Report:\n", classification_report(y_test, y_pred))

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model trained properly")