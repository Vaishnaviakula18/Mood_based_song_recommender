import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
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
data = data.drop_duplicates(subset="text")

X, y = data["text"], data["mood"]
print(f"📚 {len(data)} training sentences, {y.nunique()} moods")


# NOTE: no stop_words='english' on purpose. That list deletes mood words
# such as "alone", "nobody", "nothing", "not", "never", "empty", "cry", "down".
def build_model():
    return make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(max_iter=3000, C=30),
    )


# 1) Cross-validation: most reliable accuracy estimate (vectorizer fit inside each fold)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(build_model(), X, y, cv=cv)
print(f"📊 5-fold cross-validation accuracy: {cv_scores.mean() * 100:.1f}%")

# 2) Simple hold-out test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
holdout = accuracy_score(y_test, build_model().fit(X_train, y_train).predict(X_test))
print(f"📊 Hold-out accuracy: {holdout * 100:.1f}% ({len(y_test)} test rows)")

# 3) Train the final model on ALL data and save it (vectorizer + classifier in one file)
final_model = build_model().fit(X, y)
joblib.dump(final_model, MODEL_PATH)

print(f"🎯 Model saved to {MODEL_PATH}")
print(f"   Moods: {', '.join(sorted(final_model.classes_))}")
