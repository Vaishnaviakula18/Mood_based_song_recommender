import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mood_model.pkl")
SONGS_PATH = os.path.join(BASE_DIR, "songs.csv")

# macOS uses port 5000 for AirPlay Receiver, so we default to 5001.
PORT = int(os.environ.get("PORT", 5001))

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

# Load model (vectorizer + classifier in one file)
if not os.path.exists(MODEL_PATH):
    raise SystemExit("❌ mood_model.pkl not found. Run `python train_model.py` first.")
model = joblib.load(MODEL_PATH)
print("✅ Model loaded.")

# Load songs, remove duplicates, group moods
songs = pd.read_csv(SONGS_PATH).drop_duplicates()
songs["group"] = (
    songs["mood"].str.lower().str.strip().map(lambda m: MOOD_ALIASES.get(m, m))
)
print(f"✅ Loaded {len(songs)} songs.")


@app.route("/")
def home():
    return "Mood-Based Song Recommender Backend Running!"


@app.route("/predict", methods=["POST"])
def recommend_songs():
    data = request.get_json(silent=True) or {}
    user_text = str(data.get("text", "")).strip()
    if not user_text:
        return jsonify({"error": "No text provided"}), 400

    # Predict mood
    predicted_mood = model.predict([user_text.lower()])[0]

    # Pick up to 5 random songs of that mood
    mood_songs = songs[songs["group"] == predicted_mood]
    count = min(5, len(mood_songs))
    recommendations = (
        mood_songs.sample(n=count)[["song_name", "artist"]].to_dict(orient="records")
        if count
        else []
    )

    return jsonify({"mood": predicted_mood, "recommendations": recommendations})


if __name__ == "__main__":
    app.run(debug=True, port=PORT)
