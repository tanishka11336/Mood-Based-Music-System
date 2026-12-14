"""Configuration constants and defaults for MoodTune AI."""

from pathlib import Path
from typing import Dict, Tuple

BASE_DIR: Path = Path(__file__).resolve().parent.parent
MUSIC_DIR: Path = BASE_DIR / "music"
DATA_DIR: Path = BASE_DIR / "data"
STATIC_DIR: Path = BASE_DIR / "static"

PREFS_FILE: Path = DATA_DIR / "user_prefs.json"
HISTORY_FILE: Path = DATA_DIR / "session_history.json"

SUPPORTED_AUDIO_EXTENSIONS: Tuple[str, ...] = (".mp3", ".wav", ".ogg", ".flac")
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

EMOTION_LABELS: Tuple[str, ...] = (
    "happy",
    "sad",
    "angry",
    "neutral",
    "surprise",
    "fear",
    "disgust",
)

DEFAULT_EMOTION_TO_MOOD: Dict[str, str] = {
    "happy": "happy",
    "surprise": "happy",
    "sad": "sad",
    "fear": "sad",
    "disgust": "sad",
    "angry": "energetic",
    "neutral": "energetic",
}

MOOD_THEMES: Dict[str, Dict[str, str]] = {
    "happy": {
        "label": "Happy & Uplifting",
        "accent": "#f59e0b",
        "glow": "#fbbf24",
        "description": "Bright, feel-good melodies to amplify positive energy",
    },
    "sad": {
        "label": "Melancholic & Soothing",
        "accent": "#38bdf8",
        "glow": "#6366f1",
        "description": "Gentle, empathetic acoustic & soulful tracks",
    },
    "energetic": {
        "label": "Energetic & Focused",
        "accent": "#f43f5e",
        "glow": "#ec4899",
        "description": "High-drive rhythms to keep momentum and focus high",
    },
    "calm": {
        "label": "Calm & Chill",
        "accent": "#10b981",
        "glow": "#14b8a6",
        "description": "Relaxed ambient and mellow grooves",
    },
}

DEFAULT_SETTINGS: Dict[str, object] = {
    "auto_dj": True,
    "music_source": "hybrid",  # hybrid | youtube | local
    "analysis_interval_sec": 0.8,
    "stability_window": 2,
    "auto_switch_cooldown_sec": 12.0,
    "min_confidence": 0.30,
    "detector_backend": "auto",  # auto | ssd | mtcnn | opencv
    "emotion_calibration": True,
    "emotion_to_mood": dict(DEFAULT_EMOTION_TO_MOOD),
    "volume": 0.75,
    "repeat_mode": "all",  # off | one | all
    "shuffle": False,
}
