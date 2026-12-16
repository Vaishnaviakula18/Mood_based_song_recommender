import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "mood_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "mood_model.pkl")

# Load mood dataset
data = pd.read_csv(DATA_PATH)

if "text" not in data.columns or "mood" not in data.columns:
    raise KeyError("❌ The CSV must contain 'text' and 'mood' columns")

data["text"] = data["text"].fillna("").str.lower().str.strip()
data["mood"] = data["mood"].fillna("").str.lower().str.strip()
data = data[(data["text"] != "") & (data["mood"] != "")]

X, y = data["text"], data["mood"]

# NOTE: no stop_words='english' on purpose. That list deletes mood words
# such as "alone", "nobody", "nothing", "not", "never", "empty", "cry", "down".
def build_model():
    return make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(max_iter=3000, C=10),
    )


# 1) Evaluate on a held-out test set (vectorizer is fit only on training data)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
eval_model = build_model().fit(X_train, y_train)
accuracy = accuracy_score(y_test, eval_model.predict(X_test))
print(f"📊 Held-out accuracy: {accuracy * 100:.1f}% ({len(y_test)} test rows, {y.nunique()} moods)")

# 2) Train the final model on ALL data and save it (one file: vectorizer + classifier)
final_model = build_model().fit(X, y)
joblib.dump(final_model, MODEL_PATH)

print(f"🎯 Model saved to {MODEL_PATH}")
print(f"   Moods: {', '.join(sorted(final_model.classes_))}")
