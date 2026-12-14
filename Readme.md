<<<<<<< HEAD
# MoodTune AI — Mood-Based Music Recommendation System
=======
Mood-Based Music System

An AI-powered music recommendation system that enhances the driving experience by detecting user mood and automatically selecting suitable music from a saved library.

Features
>>>>>>> 81457c1624cf77d5976c050ac04a51ad5803d219

Real-time facial emotion detection and adaptive music recommendation studio built with **Python**, **OpenCV**, **DeepFace**, **Pygame**, and **FastAPI**.

## Features

- **Real-Time Facial Emotion Detection**: Captures live webcam frames using OpenCV (`cv2`), tracks faces with fast bounding-box overlays, and classifies 7 facial expressions (`happy`, `sad`, `angry`, `neutral`, `surprise`, `fear`, `disgust`) using DeepFace.
- **Temporal Mood Smoothing & Auto-DJ**: Uses Exponential Moving Average (EMA) smoothing, configurable multi-frame stability locking, and switch cooldowns so music transitions feel natural rather than flickering.
- **Personalized Music Recommender**:
  - Dynamically discovers mood playlists under `music/<mood>/`.
  - Ranks tracks using mood match confidence, user **Like / Dislike** feedback, anti-repeat recency penalties, and exploration weighting with transparent match explanations.
- **Integrated Python Audio Player**: Full playback controls (Play/Pause, Next, Previous, Seek, Volume, Mute, Shuffle, Repeat `off/all/one`) powered by `pygame.mixer` with automatic track progression.
- **Modern Mood-Reactive Web UI**:
  - Ambient dark glassmorphic studio that adapts its accent palette to the detected mood.
  - Live MJPEG vision feed + 7-emotion probability spectrum + stability meter.
  - Interactive **Upload Photo** mood scan, **Demo Emotion** testing buttons (works even without a webcam), **Music Library** search/upload, **Custom Emotion-to-Mood Mapping**, and **Mood Insights** timeline analytics.

## Project Structure

```text
mood_based_music_changer/
├── main.py                  # Main entrypoint (Web UI & --cli mode)
├── requirements.txt         # Python dependencies
├── music/                   # Mood playlists (happy/, energetic/, sad/, ...)
├── src/
│   ├── config.py            # Paths, emotion labels, mood themes, defaults
│   ├── emotion_engine.py    # OpenCV capture, DeepFace analyzer, EMA smoother, Auto-DJ
│   ├── recommender.py       # Library scanner, user preferences, personalized ranker
│   ├── audio_player.py      # Thread-safe Pygame audio playback engine
│   ├── analytics.py         # Session mood timeline and event tracking
│   └── server.py            # FastAPI REST API, MJPEG stream, and WebSocket hub
├── static/
│   ├── index.html           # Studio dashboard UI
│   ├── styles.css           # Mood-reactive glassmorphic theme
│   └── app.js               # Live WebSocket client, player controls, timeline chart
└── tests/                   # Automated unit and API integration tests
```

## Quick Start

1. **Install dependencies** (Python 3.8–3.11 recommended for TensorFlow + DeepFace):
   ```bash
   pip install -r requirements.txt
   ```

2. **Add music tracks** (optional — sample mood folders already exist under `music/`):
   Place `.mp3`, `.wav`, `.ogg`, or `.flac` files in `music/happy/`, `music/energetic/`, `music/sad/`, or upload them directly from the **Music Library** tab in the UI.

3. **Launch the application**:
   ```bash
   python main.py
   ```
   This starts the local server at `http://127.0.0.1:8000` and automatically opens the MoodTune AI web studio in your browser.

<<<<<<< HEAD
   Optional flags:
   - `python main.py --camera` — start webcam capture immediately on launch
   - `python main.py --port 8080 --no-browser` — run on a custom port without opening a browser
   - `python main.py --cli` — run in lightweight OpenCV window + terminal mode

## Running Tests

```bash
python -m unittest discover -s tests -v
```
=======
NumPy (array & data handling)
>>>>>>> 81457c1624cf77d5976c050ac04a51ad5803d219
