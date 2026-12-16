import React, { useState } from "react";
import axios from "axios";
import "./App.css";

// Backend address. Override with REACT_APP_API_URL in frontend/react-frontend/.env
const API_URL = process.env.REACT_APP_API_URL || "http://127.0.0.1:5001";
const MAX_CHARS = 500;

const MOOD_COLORS = {
  happy: "#FFD700",
  sad: "#1E3A8A",
  calm: "#34D399",
  energetic: "#F87171",
  romantic: "#EC4899",
  relaxed: "#60A5FA",
  motivated: "#FBBF24",
  excited: "#F59E0B",
  nostalgic: "#A78BFA",
  lonely: "#64748B",
  angry: "#DC2626",
  playful: "#FB923C",
  party: "#D946EF",
  cool: "#06B6D4",
  flirty: "#F472B6",
};

const colorOf = (mood) => MOOD_COLORS[mood] || "#66a6ff";

function App() {
  const [text, setText] = useState("");
  const [lastText, setLastText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const fetchSongs = async (query) => {
    setError("");
    setLoading(true);
    try {
      const response = await axios.post(`${API_URL}/predict`, { text: query });
      setResult(response.data);
      setLastText(query);
    } catch (err) {
      console.error(err);
      setResult(null);
      setError(
        err.response?.data?.error || "Backend not reachable. Check backend server."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (loading) return;
    if (!text.trim()) {
      setError("Please enter your mood description.");
      return;
    }
    fetchSongs(text.trim());
  };

  // Enter = submit, Shift+Enter = new line
  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      handleSubmit(e);
    }
  };

  const searchQuery = (song) =>
    encodeURIComponent(`${song.song_name} ${song.artist}`);

  const confidencePct = result ? Math.round(result.confidence * 100) : 0;

  return (
    <div className="App">
      <div className="container">
        <h1>Mood-Based Song Recommender 🎵</h1>

        <form onSubmit={handleSubmit}>
          <textarea
            rows="4"
            maxLength={MAX_CHARS}
            placeholder="How are you feeling today?"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <div className="counter">
            {text.length}/{MAX_CHARS}
          </div>
          <button type="submit" disabled={loading}>
            {loading ? "Finding songs..." : "Get Recommendations"}
          </button>
        </form>

        {error && <p className="error">{error}</p>}

        {result && (
          <div className="results">
            <h2>
              Detected Mood:{" "}
              <span
                className="mood"
                style={{
                  backgroundColor: colorOf(result.mood) + "33",
                  borderColor: colorOf(result.mood),
                }}
              >
                {result.mood}
              </span>
            </h2>

            <div className="confidence">
              <span>Confidence: {confidencePct}%</span>
              <div className="bar">
                <div
                  className="bar-fill"
                  style={{
                    width: `${confidencePct}%`,
                    backgroundColor: colorOf(result.mood),
                  }}
                />
              </div>
            </div>

            {result.uncertain && (
              <p className="hint">
                Not totally sure. It could also be{" "}
                <strong>{result.alternatives[0]?.mood}</strong>, so the songs
                below mix both. Add more detail for a better match.
              </p>
            )}

            {result.recommendations.length > 0 ? (
              <>
                <div className="songs-grid">
                  {result.recommendations.map((song, index) => (
                    <div className="song-card" key={`${song.song_name}-${index}`}>
                      <h3>{song.song_name}</h3>
                      <p>{song.artist}</p>
                      <span
                        className="chip"
                        style={{
                          backgroundColor: colorOf(song.mood) + "33",
                          borderColor: colorOf(song.mood),
                        }}
                      >
                        {song.mood}
                      </span>
                      <div className="links">
                        <a
                          href={`https://www.youtube.com/results?search_query=${searchQuery(song)}`}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          ▶ YouTube
                        </a>
                        <a
                          href={`https://open.spotify.com/search/${searchQuery(song)}`}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          ♫ Spotify
                        </a>
                      </div>
                    </div>
                  ))}
                </div>
                <button
                  className="secondary"
                  onClick={() => fetchSongs(lastText)}
                  disabled={loading}
                >
                  🔀 Shuffle songs
                </button>
              </>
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
