"""Session analytics and mood timeline tracking."""

import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List

from src.config import EMOTION_LABELS, HISTORY_FILE


class MoodAnalytics:
    """Tracks emotion detections, mood transitions, and song playback events."""

    def __init__(self, history_path: Path = HISTORY_FILE, max_points: int = 120) -> None:
        self.history_path = Path(history_path)
        self.max_points = max_points
        self._lock = threading.RLock()
        self.session_started_at: float = time.time()
        self.timeline: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.mood_counts: Dict[str, int] = {}
        self.emotion_counts: Dict[str, int] = {label: 0 for label in EMOTION_LABELS}
        self.tracks_played: int = 0
        self.mood_switches: int = 0

    def record_detection(
        self,
        dominant_emotion: str,
        mapped_mood: str,
        confidence: float,
        scores: Dict[str, float],
        source: str = "webcam",
    ) -> None:
        with self._lock:
            now = time.time()
            point = {
                "ts": round(now, 2),
                "emotion": dominant_emotion,
                "mood": mapped_mood,
                "confidence": round(confidence, 3),
                "source": source,
                "scores": {k: round(float(v), 2) for k, v in scores.items()},
            }
            self.timeline.append(point)
            if len(self.timeline) > self.max_points:
                self.timeline = self.timeline[-self.max_points :]

            self.mood_counts[mapped_mood] = self.mood_counts.get(mapped_mood, 0) + 1
            if dominant_emotion in self.emotion_counts:
                self.emotion_counts[dominant_emotion] += 1

    def record_event(self, kind: str, title: str, detail: str = "", mood: str = "") -> None:
        with self._lock:
            if kind == "track_play":
                self.tracks_played += 1
            elif kind == "mood_switch":
                self.mood_switches += 1

            self.events.insert(
                0,
                {
                    "ts": round(time.time(), 2),
                    "kind": kind,
                    "title": title,
                    "detail": detail,
                    "mood": mood,
                },
            )
            if len(self.events) > 40:
                self.events = self.events[:40]

    def save_snapshot(self) -> None:
        with self._lock:
            try:
                self.history_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "session_started_at": self.session_started_at,
                    "mood_counts": self.mood_counts,
                    "emotion_counts": self.emotion_counts,
                    "tracks_played": self.tracks_played,
                    "mood_switches": self.mood_switches,
                    "timeline": self.timeline[-60:],
                    "events": self.events[:25],
                }
                self.history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except OSError:
                pass

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            total_detections = sum(self.mood_counts.values())
            dominant_session_mood = (
                max(self.mood_counts.items(), key=lambda kv: kv[1])[0]
                if self.mood_counts
                else "energetic"
            )
            return {
                "session_duration_sec": round(time.time() - self.session_started_at, 1),
                "total_detections": total_detections,
                "tracks_played": self.tracks_played,
                "mood_switches": self.mood_switches,
                "dominant_session_mood": dominant_session_mood,
                "mood_counts": dict(self.mood_counts),
                "emotion_counts": dict(self.emotion_counts),
                "timeline": list(self.timeline[-40:]),
                "events": list(self.events[:20]),
            }
