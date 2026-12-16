import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mood_model.pkl")
SONGS_PATH = os.path.join(BASE_DIR, "songs.csv")

# macOS uses port 5000 for AirPlay Receiver, so we default to 5001.
PORT = int(os.environ.get("PORT", 5001))
DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"

MAX_CHARS = 500          # longest input accepted
NUM_SONGS = 5            # songs returned per request
LOW_CONFIDENCE = 0.5     # below this the model is often wrong (~45% accurate),
                         # so we blend songs from the top-2 moods instead

# Moods in songs.csv that the model can't predict -> mapped to the moods it can.
# Edit freely. Moods not listed here and not predictable are never recommended.
MOOD_ALIASES = {
    "melancholic": "sad", "heartbroken": "sad", "bittersweet": "sad",
    "regretful": "sad", "longing": "sad",
    "motivational": "motivated", "inspirational": "motivated", "empowering": "motivated",
    "encouraging": "motivated", "resilient": "motivated", "proud": "motivated",
    "patriotic": "motivated", "liberating": "motivated",
    "peaceful": "relaxed", "comforting": "relaxed", "dreamy": "relaxed",
    "carefree": "relaxed", "supportive": "relaxed",
    "reflective": "calm", "introspective": "calm",
    "hopeful": "happy",
    "uplifting": "excited", "urgent": "excited", "dramatic": "excited", "rebellious": "excited",
    "raw": "angry", "tense": "angry",
    "devoted": "romantic", "devotional": "romantic", "seductive": "romantic",
    "passionate": "romantic",
    "quirky": "playful",
    "wry": "cool",
}

# ---------------------------------------------------------------
# Load everything ONCE at startup (keeps requests fast)
# ---------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise SystemExit("❌ mood_model.pkl not found. Run `python train_model.py` first.")
model = joblib.load(MODEL_PATH)
CLASSES = [str(c) for c in model.classes_]
print("✅ Model loaded.")

songs = pd.read_csv(SONGS_PATH).drop_duplicates().reset_index(drop=True)
songs["lyrics"] = songs["lyrics"].fillna("")
songs["group"] = (
    songs["mood"].str.lower().str.strip().map(lambda m: MOOD_ALIASES.get(m, m))
)
print(f"✅ Loaded {len(songs)} songs.")

rng = np.random.default_rng()

# Lyric vectors (computed once) -> songs whose lyrics overlap the user's words get picked more often
lyric_vectorizer = TfidfVectorizer(stop_words="english")
lyric_matrix = lyric_vectorizer.fit_transform(songs["lyrics"])


def pick_songs(mood, user_vec, count):
    """Pick `count` songs of a mood. Lyric similarity to the user's text raises a
    song's chance of being chosen, but there is still randomness (so results vary)."""
    idx = songs.index[songs["group"] == mood]
    if len(idx) == 0 or count <= 0:
        return []
    similarity = linear_kernel(user_vec, lyric_matrix[idx]).ravel()
    weights = 1.0 + 10.0 * similarity
    picked = rng.choice(
        len(idx), size=min(count, len(idx)), replace=False, p=weights / weights.sum()
    )
    return [
        {
            "song_name": songs.at[idx[i], "song_name"],
            "artist": songs.at[idx[i], "artist"],
            "mood": mood,
        }
        for i in picked
    ]


@app.route("/")
def home():
    return "Mood-Based Song Recommender Backend Running!"


@app.route("/predict", methods=["POST"])
def recommend_songs():
    data = request.get_json(silent=True) or {}
    user_text = str(data.get("text", "")).strip()
    if not user_text:
        return jsonify({"error": "No text provided"}), 400
    if len(user_text) > MAX_CHARS:
        return jsonify({"error": f"Text too long (max {MAX_CHARS} characters)"}), 400

    # Predict mood with probabilities
    probs = model.predict_proba([user_text.lower()])[0]
    ranked = sorted(zip(CLASSES, probs), key=lambda p: p[1], reverse=True)
    top_mood, top_conf = ranked[0]
    second_mood, second_conf = ranked[1]
    uncertain = bool(top_conf < LOW_CONFIDENCE)

    user_vec = lyric_vectorizer.transform([user_text.lower()])

    if uncertain:
        # Not sure: blend 3 songs from the best guess + 2 from the runner-up
        recommendations = pick_songs(top_mood, user_vec, 3) + pick_songs(
            second_mood, user_vec, NUM_SONGS - 3
        )
        if not recommendations:
            recommendations = pick_songs(top_mood, user_vec, NUM_SONGS)
    else:
        recommendations = pick_songs(top_mood, user_vec, NUM_SONGS)

    return jsonify(
        {
            "mood": top_mood,
            "confidence": round(float(top_conf), 2),
            "uncertain": uncertain,
            "alternatives": [
                {"mood": m, "confidence": round(float(c), 2)} for m, c in ranked[1:3]
            ],
            "recommendations": recommendations,
        }
    )


if __name__ == "__main__":
    app.run(debug=DEBUG, port=PORT)
