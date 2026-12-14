"""Music library scanner, preference store, and mood-aware recommendation engine."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import (
    DATA_DIR,
    DEFAULT_EMOTION_TO_MOOD,
    DEFAULT_SETTINGS,
    MOOD_THEMES,
    MUSIC_DIR,
    PREFS_FILE,
    SUPPORTED_AUDIO_EXTENSIONS,
)

_CLEAN_SUFFIX_RE = re.compile(
    r"\s*(?:\((?:Official\s*(?:Visualizer|Video|Audio|Lyric\s*Video)?|Lyrics?|Lyric\s*Video)\)|"
    r"\[(?:Official[^\]]*)\]|\bOfficial\s+(?:Visualizer|Video|Audio)\b|\bLyric(?:al)?\s+Video\b|\bFull\s+Video_?\b)",
    re.IGNORECASE,
)


def parse_track_metadata(filename: str) -> Tuple[str, str]:
    """Extract a clean (title, artist) pair from an audio filename."""
    stem = Path(filename).stem
    cleaned = _CLEAN_SUFFIX_RE.sub("", stem)
    cleaned = re.sub(r"^(?:Full\s+Video_?\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", "  ", cleaned).strip(" -_")

    if " - " in cleaned:
        left, right = cleaned.split(" - ", 1)
        left, right = left.strip(), right.strip()
        # Heuristic: single-word song title followed by multi-artist/album string with double spacing
        if len(left.split()) == 1 and ("  " in right or len(right.split()) >= 5):
            return left, right
        return right, left

    if "  " in cleaned:
        parts = [p.strip() for p in cleaned.split("  ") if p.strip()]
        if len(parts) >= 2:
            return parts[0], " • ".join(parts[1:3])

    return cleaned or stem, "Local Library"


@dataclass
class Track:
    """Represents a single audio track in the mood library or streaming catalog."""

    id: str
    title: str
    artist: str
    mood: str
    filename: str
    path: str
    duration_sec: float = 0.0
    size_bytes: int = 0
    source: str = "local"  # local | youtube
    video_id: str = ""
    thumbnail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class UserPreferencesStore:
    """Thread-safe JSON store for user likes, dislikes, play counts, and settings."""

    def __init__(self, prefs_path: Path = PREFS_FILE) -> None:
        self.prefs_path = Path(prefs_path)
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = {
            "likes": [],
            "dislikes": [],
            "play_counts": {},
            "settings": json.loads(json.dumps(DEFAULT_SETTINGS)),
        }
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.prefs_path.exists():
                return
            try:
                raw = json.loads(self.prefs_path.read_text(encoding="utf-8"))
                self.data["likes"] = list(raw.get("likes", []))
                self.data["dislikes"] = list(raw.get("dislikes", []))
                self.data["play_counts"] = dict(raw.get("play_counts", {}))
                merged_settings = json.loads(json.dumps(DEFAULT_SETTINGS))
                if isinstance(raw.get("settings"), dict):
                    for k, v in raw["settings"].items():
                        if k == "emotion_to_mood" and isinstance(v, dict):
                            merged_settings["emotion_to_mood"].update(v)
                        else:
                            merged_settings[k] = v
                self.data["settings"] = merged_settings
            except (OSError, json.JSONDecodeError):
                pass

    def save(self) -> None:
        with self._lock:
            self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.prefs_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            tmp_path.replace(self.prefs_path)

    def get_settings(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.data["settings"]))

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            settings = self.data["settings"]
            for key, value in updates.items():
                if key == "emotion_to_mood" and isinstance(value, dict):
                    settings["emotion_to_mood"].update(
                        {str(k).lower(): str(v).lower() for k, v in value.items()}
                    )
                elif key in DEFAULT_SETTINGS:
                    settings[key] = value
            self.save()
            return self.get_settings()

    def set_reaction(self, track_id: str, reaction: Optional[str]) -> Dict[str, str]:
        """Set reaction to 'like', 'dislike', or None (clear)."""
        with self._lock:
            likes = [t for t in self.data["likes"] if t != track_id]
            dislikes = [t for t in self.data["dislikes"] if t != track_id]
            if reaction == "like":
                likes.append(track_id)
            elif reaction == "dislike":
                dislikes.append(track_id)
            self.data["likes"] = likes
            self.data["dislikes"] = dislikes
            self.save()
            return {"track_id": track_id, "reaction": reaction or "none"}

    def get_reaction(self, track_id: str) -> str:
        with self._lock:
            if track_id in self.data["likes"]:
                return "like"
            if track_id in self.data["dislikes"]:
                return "dislike"
            return "none"

    def increment_play(self, track_id: str) -> int:
        with self._lock:
            counts = self.data["play_counts"]
            counts[track_id] = int(counts.get(track_id, 0)) + 1
            self.save()
            return counts[track_id]

    def get_play_count(self, track_id: str) -> int:
        with self._lock:
            return int(self.data["play_counts"].get(track_id, 0))


class MusicRecommender:
    """Scans the mood library and produces personalized, mood-aware track rankings."""

    def __init__(
        self,
        music_dir: Path = MUSIC_DIR,
        prefs: Optional[UserPreferencesStore] = None,
        duration_probe: Optional[Callable[[Path], float]] = None,
        yt_client: Optional[Any] = None,
    ) -> None:
        self.music_dir = Path(music_dir)
        self.prefs = prefs or UserPreferencesStore(DATA_DIR / "user_prefs.json")
        self.duration_probe = duration_probe
        self.yt_client = yt_client
        self._lock = threading.RLock()
        self._tracks: Dict[str, Track] = {}
        self._yt_tracks: Dict[str, Track] = {}
        self._duration_cache: Dict[str, float] = {}
        self._recent_ids: List[str] = []
        self.scan_library()

    def scan_library(self) -> List[Track]:
        """Scan music/<mood>/ directories for supported audio files."""
        with self._lock:
            self.music_dir.mkdir(parents=True, exist_ok=True)
            discovered: Dict[str, Track] = {}

            for mood_dir in sorted(self.music_dir.iterdir()):
                if not mood_dir.is_dir():
                    continue
                mood = mood_dir.name.lower()
                for audio_file in sorted(mood_dir.iterdir()):
                    if not audio_file.is_file():
                        continue
                    if audio_file.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                        continue

                    track_id = f"{mood}/{audio_file.name}"
                    title, artist = parse_track_metadata(audio_file.name)
                    size_bytes = audio_file.stat().st_size
                    duration = self._duration_cache.get(track_id, 0.0)
                    if duration <= 0.0 and self.duration_probe is not None:
                        try:
                            duration = float(self.duration_probe(audio_file) or 0.0)
                            if duration > 0.0:
                                self._duration_cache[track_id] = duration
                        except Exception:
                            duration = 0.0

                    discovered[track_id] = Track(
                        id=track_id,
                        title=title,
                        artist=artist,
                        mood=mood,
                        filename=audio_file.name,
                        path=str(audio_file.resolve()),
                        duration_sec=round(duration, 2),
                        size_bytes=size_bytes,
                    )

            self._tracks = discovered
            return list(self._tracks.values())

    def set_track_duration(self, track_id: str, duration_sec: float) -> None:
        with self._lock:
            if duration_sec > 0:
                self._duration_cache[track_id] = round(float(duration_sec), 2)
                if track_id in self._tracks:
                    self._tracks[track_id].duration_sec = self._duration_cache[track_id]
                if track_id in self._yt_tracks:
                    self._yt_tracks[track_id].duration_sec = self._duration_cache[track_id]

    def register_youtube_tracks(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Register YouTube Music search results so they can be played, liked, and queued."""
        enriched: List[Dict[str, Any]] = []
        with self._lock:
            for item in items:
                tid = str(item.get("id") or "")
                vid = str(item.get("video_id") or "")
                if not tid and vid:
                    tid = f"yt:{vid}"
                if not tid or not vid:
                    continue
                dur = float(item.get("duration_sec") or self._duration_cache.get(tid, 0.0) or 0.0)
                track = Track(
                    id=tid,
                    title=str(item.get("title") or "Untitled Track"),
                    artist=str(item.get("artist") or "YouTube Music"),
                    mood=str(item.get("mood") or "energetic").lower(),
                    filename=str(item.get("filename") or f"{vid}.yt"),
                    path=str(item.get("path") or f"https://www.youtube.com/watch?v={vid}"),
                    duration_sec=round(dur, 2),
                    size_bytes=0,
                    source="youtube",
                    video_id=vid,
                    thumbnail=str(item.get("thumbnail") or f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"),
                )
                self._yt_tracks[tid] = track
                enriched.append(self._enrich_track(track))
        return enriched

    def search_youtube(self, query: str, mood: str = "energetic", limit: int = 12) -> List[Dict[str, Any]]:
        """Search YouTube Music and return enriched playable track objects."""
        if self.yt_client is None:
            return []
        raw = self.yt_client.search(query=query, mood=mood, limit=limit)
        return self.register_youtube_tracks(raw)

    def fetch_youtube_mood(self, mood: str, limit: int = 12, refresh: bool = False) -> List[Dict[str, Any]]:
        """Fetch and register YouTube Music tracks for a given mood."""
        if self.yt_client is None:
            return []
        raw = self.yt_client.get_mood_tracks(mood=mood, limit=limit, refresh=refresh, blocking=True)
        return self.register_youtube_tracks(raw)

    def get_moods(self) -> List[Dict[str, Any]]:
        """Return available mood categories with track counts and theme metadata."""
        with self._lock:
            counts: Dict[str, int] = {}
            for track in self._tracks.values():
                counts[track.mood] = counts.get(track.mood, 0) + 1

            # Ensure folders that exist even if empty are listed
            if self.music_dir.exists():
                for item in sorted(self.music_dir.iterdir()):
                    if item.is_dir():
                        counts.setdefault(item.name.lower(), 0)

            # Include core moods when YouTube streaming is enabled
            music_source = str(self.prefs.get_settings().get("music_source", "hybrid")).lower()
            if self.yt_client is not None and music_source != "local":
                for core_mood in MOOD_THEMES:
                    counts.setdefault(core_mood, 0)
                for yt_track in self._yt_tracks.values():
                    counts[yt_track.mood] = counts.get(yt_track.mood, 0) + 1

            moods = []
            for mood_name in sorted(counts.keys()):
                theme = MOOD_THEMES.get(
                    mood_name,
                    {
                        "label": mood_name.title(),
                        "accent": "#8b5cf6",
                        "glow": "#a78bfa",
                        "description": f"Curated {mood_name} tracks",
                    },
                )
                moods.append(
                    {
                        "name": mood_name,
                        "count": counts[mood_name],
                        **theme,
                    }
                )
            return moods

    def list_tracks(
        self,
        mood: Optional[str] = None,
        favorites_only: bool = False,
        query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List tracks enriched with user reaction and play count."""
        with self._lock:
            results = []
            q = (query or "").strip().lower()
            target_mood = mood.lower() if mood and mood.lower() != "all" else None

            for track in self._tracks.values():
                if target_mood and track.mood != target_mood:
                    continue
                reaction = self.prefs.get_reaction(track.id)
                if favorites_only and reaction != "like":
                    continue
                if q and q not in track.title.lower() and q not in track.artist.lower() and q not in track.mood.lower():
                    continue
                results.append(self._enrich_track(track))

            results.sort(key=lambda t: (t["mood"], t["title"].lower()))
            return results

    def get_track(self, track_id: str) -> Optional[Track]:
        with self._lock:
            return self._tracks.get(track_id) or self._yt_tracks.get(track_id)

    def get_enriched_track(self, track_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            track = self._tracks.get(track_id) or self._yt_tracks.get(track_id)
            if not track:
                return None
            return self._enrich_track(track)

    def _enrich_track(self, track: Track) -> Dict[str, Any]:
        d = track.to_dict()
        d["reaction"] = self.prefs.get_reaction(track.id)
        d["play_count"] = self.prefs.get_play_count(track.id)
        return d

    def record_play(self, track_id: str) -> None:
        with self._lock:
            if track_id in self._recent_ids:
                self._recent_ids.remove(track_id)
            self._recent_ids.append(track_id)
            if len(self._recent_ids) > 12:
                self._recent_ids = self._recent_ids[-12:]
        self.prefs.increment_play(track_id)

    def map_emotion_to_mood(self, dominant_emotion: str) -> str:
        """Map a DeepFace emotion label to an available music mood folder or streaming mood."""
        settings = self.prefs.get_settings()
        mapping = settings.get("emotion_to_mood") or DEFAULT_EMOTION_TO_MOOD
        mapped = str(mapping.get(dominant_emotion.lower(), "energetic")).lower()

        music_source = str(settings.get("music_source", "hybrid")).lower()
        if self.yt_client is not None and music_source != "local":
            return mapped

        available = {t.mood for t in self._tracks.values()}
        if mapped in available or not available:
            return mapped
        # Fallback to an available mood folder
        for candidate in ("energetic", "happy", "sad"):
            if candidate in available:
                return candidate
        return sorted(available)[0]

    def recommend(
        self,
        mood: str,
        confidence: float = 0.8,
        current_track_id: Optional[str] = None,
        exclude_ids: Optional[List[str]] = None,
        limit: int = 8,
        shuffle: bool = False,
        fetch_remote: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return ranked track recommendations for the given mood with match explanations."""
        target_mood = mood.lower()
        settings = self.prefs.get_settings()
        music_source = str(settings.get("music_source", "hybrid")).lower()

        if self.yt_client is not None and music_source in ("hybrid", "youtube"):
            with self._lock:
                has_local = any(t.mood == target_mood for t in self._tracks.values())
            should_block_yt = bool(fetch_remote and (music_source == "youtube" or not has_local))
            yt_raw = self.yt_client.get_mood_tracks(
                mood=target_mood,
                limit=max(12, limit),
                blocking=should_block_yt,
            )
            if yt_raw:
                self.register_youtube_tracks(yt_raw)

        with self._lock:
            local_candidates = [t for t in self._tracks.values() if t.mood == target_mood]
            yt_candidates = [t for t in self._yt_tracks.values() if t.mood == target_mood]

            if music_source == "local":
                candidates = local_candidates
            elif music_source == "youtube":
                candidates = yt_candidates or local_candidates
            else:
                candidates = local_candidates + yt_candidates

            fallback_used = False
            if not candidates:
                if music_source == "youtube":
                    candidates = list(self._yt_tracks.values()) or list(self._tracks.values())
                elif music_source == "local":
                    candidates = list(self._tracks.values())
                else:
                    candidates = list(self._tracks.values()) + list(self._yt_tracks.values())
                fallback_used = True

            if not candidates:
                return []

            excluded = set(exclude_ids or [])
            scored: List[Tuple[float, Dict[str, Any]]] = []
            conf_pct = max(0, min(100, int(round(confidence * 100))))

            for track in candidates:
                if track.id in excluded and len(candidates) > len(excluded):
                    continue

                base_score = 0.55 if fallback_used else 0.72 + (0.18 * max(0.0, min(1.0, confidence)))
                reasons = [
                    f"{'Fallback' if fallback_used else 'Matched'} {target_mood.title()} ({conf_pct}%)"
                ]
                if track.source == "youtube":
                    reasons.append("YouTube Music")
                else:
                    base_score += 0.02

                reaction = self.prefs.get_reaction(track.id)
                if reaction == "like":
                    base_score += 0.18
                    reasons.append("Liked")
                elif reaction == "dislike":
                    base_score -= 0.45
                    reasons.append("Downweighted")

                if track.id == current_track_id:
                    base_score -= 0.35
                elif track.id in self._recent_ids:
                    # Stronger penalty for more recently played tracks
                    recency_idx = len(self._recent_ids) - self._recent_ids.index(track.id)
                    base_score -= max(0.06, 0.28 - (recency_idx * 0.04))
                    reasons.append("Recently played")
                else:
                    base_score += 0.04
                    reasons.append("Fresh pick")

                play_count = self.prefs.get_play_count(track.id)
                if play_count == 0:
                    base_score += 0.03

                if shuffle:
                    base_score += random.uniform(-0.15, 0.15)
                else:
                    # Tiny deterministic-per-minute tiebreaker so queue feels alive
                    base_score += random.uniform(0.0, 0.015)

                match_pct = max(5, min(99, int(round(base_score * 100))))
                item = self._enrich_track(track)
                item["match_score"] = match_pct
                item["reason"] = " • ".join(reasons)
                scored.append((base_score, item))

            scored.sort(key=lambda pair: pair[0], reverse=True)
            return [item for _, item in scored[:limit]]

    def pick_next_track(
        self,
        mood: str,
        confidence: float = 0.8,
        current_track_id: Optional[str] = None,
        shuffle: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Pick the single best next track for a mood, avoiding repeating the current track."""
        recs = self.recommend(
            mood=mood,
            confidence=confidence,
            current_track_id=current_track_id,
            exclude_ids=[current_track_id] if current_track_id else None,
            limit=1,
            shuffle=shuffle,
            fetch_remote=True,
        )
        if recs:
            return recs[0]
        # Allow repeating current track only if it's the sole track in the library
        recs = self.recommend(mood=mood, confidence=confidence, limit=1, fetch_remote=True)
        return recs[0] if recs else None

    def add_track_file(self, mood: str, filename: str, content: bytes) -> Dict[str, Any]:
        """Save an uploaded audio file into music/<mood>/ and refresh the library."""
        safe_mood = re.sub(r"[^a-zA-Z0-9_-]", "", mood.strip().lower()) or "energetic"
        safe_name = Path(filename).name
        if Path(safe_name).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio format. Supported: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}")

        target_dir = self.music_dir / safe_mood
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / safe_name
        if target_path.exists():
            stem = target_path.stem
            suffix = target_path.suffix
            target_path = target_dir / f"{stem}_{int(time.time())}{suffix}"

        target_path.write_bytes(content)
        self.scan_library()
        track_id = f"{safe_mood}/{target_path.name}"
        enriched = self.get_enriched_track(track_id)
        if not enriched:
            raise RuntimeError("Uploaded track could not be indexed.")
        return enriched
