# 🎵 Mood-Based Song Recommender

A full-stack web app that reads how you feel from a sentence and recommends songs that match your mood. A machine-learning model (TF-IDF + Logistic Regression) detects the mood, a Flask API picks matching songs, and a React app shows the results.

## ✨ Features

- 📝 Type how you feel in plain English, e.g. *"I feel so alone tonight"*
- 🤖 NLP model detects one of 15 moods: happy, sad, lonely, angry, calm, relaxed, energetic, excited, motivated, nostalgic, romantic, playful, party, cool, flirty
- 🎶 Returns 5 songs from a 228-song database that match the detected mood. Songs whose lyrics overlap your words are picked more often.
- 📊 Shows a **confidence score**. When the model is unsure (below 50%), it blends songs from the top two moods and tells you
- 🔀 **Shuffle** button for a fresh set of songs without retyping
- ▶ YouTube and Spotify search links on every song card
- ⚡ Fast Flask REST API with input validation (about 2 ms per request)
- 🎨 Clean React interface with mood colours, a character counter, Enter-to-submit, and loading and error states

## 🛠️ Tech Stack

- **Backend:** Python, Flask, Flask-CORS, scikit-learn, pandas, joblib
- **Frontend:** React 18, Axios
- **ML:** TF-IDF vectoriser + Logistic Regression

## 📁 Project Structure

```
mood_song_recommender/
├── backend/
│   ├── app_backend.py      # Flask API (POST /predict)
│   ├── train_model.py      # Trains and saves the mood model
│   ├── mood_data.csv       # Training data (text -> mood)
│   └── songs.csv           # Song database (song_name, artist, lyrics, mood)
├── frontend/
│   └── react-frontend/     # React app
├── requirements.txt
└── README.md
```

## ✅ Requirements

- Python 3.9 or newer
- Node.js 18 or newer (includes npm). Check with `node -v`

## 🚀 How to Run

You need **two terminal windows**: one for the backend and one for the frontend.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/mood-song-recommender.git
cd mood-song-recommender
```

### 2. Backend setup (Terminal 1)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd backend
python train_model.py
python app_backend.py
```

`train_model.py` creates `mood_model.pkl`, so run it once. You should see `Running on http://127.0.0.1:5001`. Leave this terminal open.

> On Windows, activate the environment with `venv\Scripts\activate` instead.

### 3. Frontend setup (Terminal 2)

```bash
cd frontend/react-frontend
npm install
npm start
```

The app opens at **http://localhost:3000**.

### 4. Use it

Type how you feel and click **Get Recommendations**.

## 🔌 API

**POST** `http://127.0.0.1:5001/predict`

Request:
```json
{ "text": "I feel so alone tonight" }
```

Response:
```json
{
  "mood": "lonely",
  "confidence": 0.96,
  "uncertain": false,
  "alternatives": [
    { "mood": "sad", "confidence": 0.02 },
    { "mood": "happy", "confidence": 0.01 }
  ],
  "recommendations": [
    { "song_name": "Stay With Me", "artist": "Sam Smith", "mood": "lonely" }
  ]
}
```

An empty or missing `text` returns `400` with `{ "error": "No text provided" }`. Text longer than 500 characters also returns `400`.

## 🧩 Troubleshooting

**"Backend not reachable"**: make sure the backend terminal is running and shows port 5001.

**`mood_model.pkl not found`**: run `python train_model.py` inside the `backend` folder first.

**Port already in use**: macOS uses port 5000 for AirPlay, which is why this project uses 5001. To change it, run `PORT=5002 python app_backend.py` and set `REACT_APP_API_URL=http://127.0.0.1:5002` in `frontend/react-frontend/.env`.

**Model warnings after updating scikit-learn**: re-run `python train_model.py`.

**Auto-reload while developing the backend**: run `FLASK_DEBUG=1 python app_backend.py`. Debug mode is off by default.

## 📈 Model Notes

The model is trained on 446 example sentences across 15 moods. Its 5-fold cross-validated accuracy is about **66%**, which is lower than it sounds because many moods overlap (calm vs relaxed, happy vs excited). Predictions with a confidence of 50% or more are right about 87% of the time, and the correct mood is in the model's top two guesses about 78% of the time. That's why the app blends two moods when it isn't sure.

The best way to improve it is to add more example sentences to `backend/mood_data.csv`, then run `python train_model.py` again.

Song moods in `songs.csv` that the model can't predict (for example *melancholic*) are mapped to the closest predictable mood in `MOOD_ALIASES` inside `app_backend.py`. You can edit that mapping. Some moods have only a few songs (for example *flirty* has 1 and *cool* has 2), so adding songs to those moods in `songs.csv` will make results more varied.

## 🔮 Future Improvements

- Sentence embeddings or a transformer-based model for better understanding
- More songs for the thin moods (flirty, cool, lonely)
- Mood history and favourites
- Deployment (Render or Vercel)
