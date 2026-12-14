"""Thread-safe Python audio playback controller powered by pygame.mixer."""

from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from src.recommender import MusicRecommender


class AudioPlayer:
    """Manages local audio playback, queue history, seek/volume, and auto-advance."""

    def __init__(
        self,
        recommender: MusicRecommender,
        enable_mixer: bool = True,
        on_track_started: Optional[Callable[[Dict[str, Any], str], None]] = None,
    ) -> None:
        self.recommender = recommender
        self.on_track_started = on_track_started
        self._lock = threading.RLock()

        self._pygame = None
        self.mixer_available = False
        if enable_mixer:
            self._init_mixer()

        settings = self.recommender.prefs.get_settings()
        self.volume: float = float(settings.get("volume", 0.75))
        self.muted: bool = False
        self.repeat_mode: str = str(settings.get("repeat_mode", "all"))
        self.shuffle: bool = bool(settings.get("shuffle", False))

        self.current_track: Optional[Dict[str, Any]] = None
        self.play_reason: str = ""
        self.is_playing: bool = False
        self.is_paused: bool = False

        self._track_start_monotonic: float = 0.0
        self._paused_elapsed: float = 0.0
        self._seek_base_sec: float = 0.0
        self._history: List[str] = []

        # Hook duration probe into recommender when mixer is ready
        if self.mixer_available:
            self.recommender.duration_probe = self.probe_duration
            self.recommender.scan_library()
            self._apply_volume()

    def _init_mixer(self) -> None:
        try:
            import pygame  # type: ignore

            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._pygame = pygame
            self.mixer_available = True
        except Exception:
            self._pygame = None
            self.mixer_available = False

    def probe_duration(self, path: Path) -> float:
        """Measure audio file duration in seconds using pygame.mixer.Sound."""
        if not self.mixer_available or self._pygame is None:
            return 0.0
        try:
            sound = self._pygame.mixer.Sound(str(path))
            return float(sound.get_length())
        except Exception:
            return 0.0

    def _apply_volume(self) -> None:
        if self.mixer_available and self._pygame is not None:
            effective = 0.0 if self.muted else max(0.0, min(1.0, self.volume))
            try:
                self._pygame.mixer.music.set_volume(effective)
            except Exception:
                pass

    def _compute_position_locked(self) -> float:
        if self.current_track is None:
            return 0.0
        if self.is_paused:
            elapsed = self._paused_elapsed
        elif self.is_playing:
            elapsed = self._seek_base_sec + max(0.0, time.monotonic() - self._track_start_monotonic)
        else:
            elapsed = 0.0
        duration = float(self.current_track.get("duration_sec") or 0.0)
        if duration > 0:
            return min(duration, max(0.0, elapsed))
        return max(0.0, elapsed)

    def _is_youtube_current(self) -> bool:
        return bool(self.current_track and self.current_track.get("source") == "youtube")

    def play_track(
        self,
        track_id: str,
        reason: str = "Selected track",
        record_history: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Load and start playing a local or YouTube Music track by its ID."""
        with self._lock:
            track = self.recommender.get_enriched_track(track_id)
            if track is None:
                return None

            is_youtube = track.get("source") == "youtube"

            if not is_youtube and (track.get("duration_sec") or 0.0) <= 0.0 and self.mixer_available:
                dur = self.probe_duration(Path(track["path"]))
                if dur > 0:
                    self.recommender.set_track_duration(track_id, dur)
                    track["duration_sec"] = round(dur, 2)

            if (
                record_history
                and self.current_track is not None
                and self.current_track["id"] != track_id
            ):
                self._history.append(self.current_track["id"])
                if len(self._history) > 30:
                    self._history = self._history[-30:]

            if self.mixer_available and self._pygame is not None:
                try:
                    if is_youtube:
                        self._pygame.mixer.music.stop()
                    else:
                        self._pygame.mixer.music.load(track["path"])
                        self._pygame.mixer.music.play()
                        self._apply_volume()
                except Exception:
                    if not is_youtube:
                        return None

            self.current_track = track
            self.play_reason = reason
            self.is_playing = True
            self.is_paused = False
            self._seek_base_sec = 0.0
            self._paused_elapsed = 0.0
            self._track_start_monotonic = time.monotonic()

            self.recommender.record_play(track_id)
            updated = self.recommender.get_enriched_track(track_id) or track
            self.current_track = updated

        if self.on_track_started is not None:
            try:
                self.on_track_started(updated, reason)
            except Exception:
                pass
        return updated

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self.is_playing and not self.is_paused:
                self._paused_elapsed = self._compute_position_locked()
                self.is_paused = True
                if self.mixer_available and self._pygame is not None and not self._is_youtube_current():
                    try:
                        self._pygame.mixer.music.pause()
                    except Exception:
                        pass
            return self.get_state()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self.is_playing and self.is_paused:
                self._seek_base_sec = self._paused_elapsed
                self._track_start_monotonic = time.monotonic()
                self.is_paused = False
                if self.mixer_available and self._pygame is not None and not self._is_youtube_current():
                    try:
                        self._pygame.mixer.music.unpause()
                    except Exception:
                        pass
            return self.get_state()

    def toggle_play_pause(
        self,
        fallback_mood: str = "energetic",
        confidence: float = 0.8,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.current_track is None:
                picked = self.recommender.pick_next_track(
                    mood=fallback_mood,
                    confidence=confidence,
                    shuffle=self.shuffle,
                )
                if picked:
                    self.play_track(
                        picked["id"],
                        reason=picked.get("reason", f"Matched {fallback_mood.title()}"),
                    )
                return self.get_state()
            if not self.is_playing:
                return self.play_track(self.current_track["id"], reason=self.play_reason or "Resumed") and self.get_state()
            if self.is_paused:
                return self.resume()
            return self.pause()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self.mixer_available and self._pygame is not None:
                try:
                    self._pygame.mixer.music.stop()
                except Exception:
                    pass
            self.is_playing = False
            self.is_paused = False
            self._seek_base_sec = 0.0
            self._paused_elapsed = 0.0
            return self.get_state()

    def seek(self, position_sec: float) -> Dict[str, Any]:
        with self._lock:
            if self.current_track is None:
                return self.get_state()
            duration = float(self.current_track.get("duration_sec") or 0.0)
            target = max(0.0, float(position_sec))
            if duration > 0:
                target = min(max(0.0, duration - 0.25), target)

            if self.mixer_available and self._pygame is not None and not self._is_youtube_current():
                try:
                    self._pygame.mixer.music.play(start=target)
                    if self.is_paused:
                        self._pygame.mixer.music.pause()
                    self._apply_volume()
                except Exception:
                    try:
                        self._pygame.mixer.music.set_pos(target)
                    except Exception:
                        pass

            self._seek_base_sec = target
            self._paused_elapsed = target
            self._track_start_monotonic = time.monotonic()
            return self.get_state()

    def set_volume(self, volume: float) -> Dict[str, Any]:
        with self._lock:
            self.volume = max(0.0, min(1.0, float(volume)))
            if self.volume > 0:
                self.muted = False
            self._apply_volume()
            self.recommender.prefs.update_settings({"volume": self.volume})
            return self.get_state()

    def toggle_mute(self) -> Dict[str, Any]:
        with self._lock:
            self.muted = not self.muted
            self._apply_volume()
            return self.get_state()

    def set_repeat_mode(self, mode: str) -> Dict[str, Any]:
        with self._lock:
            if mode in ("off", "one", "all"):
                self.repeat_mode = mode
                self.recommender.prefs.update_settings({"repeat_mode": mode})
            return self.get_state()

    def set_shuffle(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self.shuffle = bool(enabled)
            self.recommender.prefs.update_settings({"shuffle": self.shuffle})
            return self.get_state()

    def next_track(
        self,
        mood: str,
        confidence: float = 0.8,
        auto_advance: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if auto_advance and self.repeat_mode == "one" and self.current_track is not None:
                self.play_track(
                    self.current_track["id"],
                    reason="Repeat current track",
                    record_history=False,
                )
                return self.get_state()

            current_id = self.current_track["id"] if self.current_track else None
            picked = self.recommender.pick_next_track(
                mood=mood,
                confidence=confidence,
                current_track_id=current_id,
                shuffle=self.shuffle,
            )
            if picked is None:
                return self.stop()

            if (
                auto_advance
                and self.repeat_mode == "off"
                and current_id is not None
                and picked["id"] == current_id
            ):
                return self.stop()

            self.play_track(
                picked["id"],
                reason=picked.get("reason", f"Recommended for {mood.title()}"),
            )
            return self.get_state()

    def prev_track(self) -> Dict[str, Any]:
        with self._lock:
            if self.current_track is not None and self._compute_position_locked() > 3.0:
                return self.seek(0.0)
            if self._history:
                prev_id = self._history.pop()
                self.play_track(prev_id, reason="Previous track", record_history=False)
                return self.get_state()
            if self.current_track is not None:
                return self.seek(0.0)
            return self.get_state()

    def sync_external_progress(
        self,
        track_id: Optional[str] = None,
        position_sec: Optional[float] = None,
        duration_sec: Optional[float] = None,
    ) -> None:
        """Keep backend position/duration synced with frontend YouTube player."""
        with self._lock:
            if self.current_track is None:
                return
            if track_id and self.current_track.get("id") != track_id:
                return
            if duration_sec is not None and duration_sec > 0:
                self.recommender.set_track_duration(self.current_track["id"], float(duration_sec))
                self.current_track["duration_sec"] = round(float(duration_sec), 2)
            if position_sec is not None and position_sec >= 0:
                pos = float(position_sec)
                self._seek_base_sec = pos
                self._paused_elapsed = pos
                self._track_start_monotonic = time.monotonic()

    def check_track_finished(self, current_mood: str, confidence: float = 0.8) -> bool:
        """Check whether the active track has ended and auto-advance if so."""
        with self._lock:
            if not self.is_playing or self.is_paused or self.current_track is None:
                return False

            ended = False
            if self._is_youtube_current():
                # Browser YouTube IFrame Player drives track completion via /api/player/ended;
                # use generous duration+4s fallback only if UI isn't syncing.
                duration = float(self.current_track.get("duration_sec") or 0.0)
                if duration > 0 and self._compute_position_locked() >= duration + 4.0:
                    ended = True
            elif self.mixer_available and self._pygame is not None:
                try:
                    if not self._pygame.mixer.music.get_busy():
                        # Guard against immediate false positive within first 0.5s
                        if self._compute_position_locked() > 0.5 or (
                            time.monotonic() - self._track_start_monotonic > 0.8
                        ):
                            ended = True
                except Exception:
                    ended = False
            else:
                duration = float(self.current_track.get("duration_sec") or 0.0)
                if duration > 0 and self._compute_position_locked() >= duration:
                    ended = True

            if ended:
                self.next_track(mood=current_mood, confidence=confidence, auto_advance=True)
                return True
            return False

    def refresh_current_track_metadata(self) -> None:
        with self._lock:
            if self.current_track is not None:
                updated = self.recommender.get_enriched_track(self.current_track["id"])
                if updated is not None:
                    self.current_track = updated

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            pos = self._compute_position_locked()
            dur = float(self.current_track.get("duration_sec") or 0.0) if self.current_track else 0.0
            return {
                "current_track": self.current_track,
                "is_playing": self.is_playing,
                "is_paused": self.is_paused,
                "position_sec": round(pos, 2),
                "duration_sec": round(dur, 2),
                "volume": round(self.volume, 2),
                "muted": self.muted,
                "repeat_mode": self.repeat_mode,
                "shuffle": self.shuffle,
                "reason": self.play_reason,
                "mixer_available": self.mixer_available,
            }
