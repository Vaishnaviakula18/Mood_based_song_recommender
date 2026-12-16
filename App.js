import React, { useState } from "react";
import axios from "axios";
import "./App.css";

// Backend address. Override with REACT_APP_API_URL in frontend/react-frontend/.env
const API_URL = process.env.REACT_APP_API_URL || "http://127.0.0.1:5001";

function App() {
  const [text, setText] = useState("");
  const [mood, setMood] = useState("");
  const [songs, setSongs] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text.trim()) {
      setError("Please enter your mood description.");
      return;
    }
    setError("");
    setLoading(true);

    try {
      const response = await axios.post(`${API_URL}/predict`, { text });
      setMood(response.data.mood);
      setSongs(response.data.recommendations);
    } catch (err) {
      console.error(err);
      setMood("");
      setSongs([]);
      setError(
        err.response?.data?.error || "Backend not reachable. Check backend server."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <div className="container">
        <h1>Mood-Based Song Recommender 🎵</h1>
        <form onSubmit={handleSubmit}>
          <textarea
            rows="4"
            placeholder="How are you feeling today?"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
          <button type="submit" disabled={loading}>
            {loading ? "Finding songs..." : "Get Recommendations"}
          </button>
        </form>

        {error && <p className="error">{error}</p>}

        {mood && !loading && (
          <div className="results">
            <h2>
              Detected Mood: <span className="mood">{mood}</span>
            </h2>
            {songs.length > 0 ? (
              <div className="songs-grid">
                {songs.map((song, index) => (
                  <div className="song-card" key={index}>
                    <h3>{song.song_name}</h3>
                    <p>{song.artist}</p>
                  </div>
                ))}
              </div>
            ) : (
              <p>No songs found for this mood.</p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
