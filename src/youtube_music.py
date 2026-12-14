"""YouTube Music / YouTube search client for zero-key mood music streaming."""

import json
import random
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote_plus

import requests

MOOD_SEARCH_QUERIES: Dict[str, List[str]] = {
    "happy": [
        "happy feel good upbeat songs",
        "bollywood happy feel good hits",
        "upbeat pop feel good playlist songs",
    ],
    "sad": [
        "sad soulful acoustic songs",
        "bollywood sad soulful songs",
        "melancholic indie chill songs",
    ],
    "energetic": [
        "energetic upbeat workout dance hits",
        "bollywood party dance hits",
        "high energy pop rock songs",
    ],
    "calm": [
        "calm lofi chill beats",
        "peaceful acoustic chill songs",
        "relaxing ambient instrumental music",
    ],
}

_YT_INITIAL_DATA_RE = re.compile(r"(?:var\s+ytInitialData|window\[\"ytInitialData\"\])\s*=\s*(\{.*?\});\s*(?:</script>|var\s|window\[)", re.DOTALL)


def _parse_duration_text(text: str) -> float:
    """Convert '3:45' or '1:02:10' into seconds."""
    if not text:
        return 0.0
    parts = [p.strip() for p in text.strip().split(":")]
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return 0.0
    if len(nums) == 2:
        return float(nums[0] * 60 + nums[1])
    if len(nums) == 3:
        return float(nums[0] * 3600 + nums[1] * 60 + nums[2])
    return 0.0


def _iter_video_renderers(node: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(node, dict):
        if "videoRenderer" in node and isinstance(node["videoRenderer"], dict):
            yield node["videoRenderer"]
        else:
            for val in node.values():
                yield from _iter_video_renderers(val)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_video_renderers(item)


def _extract_runs_text(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    if "simpleText" in obj:
        return str(obj["simpleText"])
    runs = obj.get("runs")
    if isinstance(runs, list):
        return "".join(str(r.get("text", "")) for r in runs if isinstance(r, dict))
    return ""


class YouTubeMusicClient:
    """Searches YouTube Music (via ytmusicapi or YouTube search fallback) with caching."""

    def __init__(
        self,
        cache_ttl_sec: float = 600.0,
        timeout_sec: float = 7.0,
        on_tracks_loaded: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.cache_ttl_sec = cache_ttl_sec
        self.timeout_sec = timeout_sec
        self.on_tracks_loaded = on_tracks_loaded
        self._lock = threading.RLock()
        self._mood_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._search_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._inflight_moods: set = set()
        self._failed_until: Dict[str, float] = {}
        self._ytm = None
        self._ytm_checked = False
        self.last_error: str = ""

    def _get_ytm(self) -> Any:
        with self._lock:
            if not self._ytm_checked:
                self._ytm_checked = True
                try:
                    from ytmusicapi import YTMusic  # type: ignore

                    self._ytm = YTMusic()
                except Exception:
                    self._ytm = None
            return self._ytm

    @staticmethod
    def _normalize_track(
        video_id: str,
        title: str,
        artist: str,
        mood: str,
        duration_sec: float,
        thumbnail: str = "",
    ) -> Dict[str, Any]:
        clean_id = video_id.strip()
        return {
            "id": f"yt:{clean_id}",
            "video_id": clean_id,
            "title": (title or "Untitled Track").strip(),
            "artist": (artist or "YouTube Music").strip(),
            "mood": mood.strip().lower() or "energetic",
            "filename": f"{clean_id}.yt",
            "path": f"https://www.youtube.com/watch?v={clean_id}",
            "thumbnail": thumbnail or f"https://i.ytimg.com/vi/{clean_id}/hqdefault.jpg",
            "duration_sec": round(float(duration_sec or 0.0), 2),
            "size_bytes": 0,
            "source": "youtube",
        }

    def _search_via_ytmusicapi(self, query: str, mood: str, limit: int) -> List[Dict[str, Any]]:
        ytm = self._get_ytm()
        if ytm is None:
            return []
        items = ytm.search(query, filter="songs", limit=max(limit, 10))
        results: List[Dict[str, Any]] = []
        seen = set()
        for item in items or []:
            vid = item.get("videoId")
            if not vid or vid in seen:
                continue
            seen.add(vid)
            artists = [a.get("name", "") for a in (item.get("artists") or []) if isinstance(a, dict)]
            artist = ", ".join(a for a in artists if a) or "YouTube Music"
            dur = float(item.get("duration_seconds") or _parse_duration_text(str(item.get("duration") or "")))
            if dur and (dur < 30 or dur > 900):
                continue
            thumbs = item.get("thumbnails") or []
            thumb_url = str(thumbs[-1].get("url", "")) if thumbs and isinstance(thumbs[-1], dict) else ""
            results.append(
                self._normalize_track(
                    video_id=vid,
                    title=str(item.get("title") or "Untitled"),
                    artist=artist,
                    mood=mood,
                    duration_sec=dur,
                    thumbnail=thumb_url,
                )
            )
            if len(results) >= limit:
                break
        return results

    def _search_via_youtube_web(self, query: str, mood: str, limit: int) -> List[Dict[str, Any]]:
        url = f"https://www.youtube.com/results?search_query={quote_plus(query)}&sp=EgIQAQ%3D%3D"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
        resp = requests.get(url, headers=headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        match = _YT_INITIAL_DATA_RE.search(resp.text)
        if not match:
            return []
        data = json.loads(match.group(1))

        results: List[Dict[str, Any]] = []
        seen = set()
        for vr in _iter_video_renderers(data):
            vid = vr.get("videoId")
            if not vid or vid in seen:
                continue
            dur = _parse_duration_text(_extract_runs_text(vr.get("lengthText")))
            # Skip livestreams (0s) and long DJ mixes (>15 min) or tiny shorts (<30s)
            if dur < 30 or dur > 900:
                continue
            title = _extract_runs_text(vr.get("title"))
            if not title:
                continue
            artist = (
                _extract_runs_text(vr.get("ownerText"))
                or _extract_runs_text(vr.get("shortBylineText"))
                or "YouTube"
            )
            thumbs = ((vr.get("thumbnail") or {}).get("thumbnails")) or []
            thumb_url = str(thumbs[-1].get("url", "")) if thumbs and isinstance(thumbs[-1], dict) else ""
            seen.add(vid)
            results.append(
                self._normalize_track(
                    video_id=vid,
                    title=title,
                    artist=artist,
                    mood=mood,
                    duration_sec=dur,
                    thumbnail=thumb_url,
                )
            )
            if len(results) >= limit:
                break
        return results

    def search(self, query: str, mood: str = "energetic", limit: int = 12) -> List[Dict[str, Any]]:
        """Search YouTube Music / YouTube for playable songs matching a query."""
        q = query.strip()
        if not q:
            return []
        cache_key = f"{mood.lower()}::{q.lower()}::{limit}"
        now = time.monotonic()
        with self._lock:
            cached = self._search_cache.get(cache_key)
            if cached and (now - cached[0]) < min(self.cache_ttl_sec, 300.0):
                return [dict(t) for t in cached[1]]

        self.last_error = ""
        results: List[Dict[str, Any]] = []
        try:
            results = self._search_via_ytmusicapi(q, mood=mood, limit=limit)
        except Exception as exc:
            self.last_error = str(exc)

        if not results:
            try:
                results = self._search_via_youtube_web(q, mood=mood, limit=limit)
                self.last_error = ""
            except Exception as exc:
                self.last_error = str(exc)
                results = []

        if results:
            with self._lock:
                self._search_cache[cache_key] = (time.monotonic(), [dict(t) for t in results])
        return results

    def get_mood_tracks(
        self,
        mood: str,
        limit: int = 12,
        refresh: bool = False,
        blocking: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return mood-matched YouTube Music tracks (cached, with optional async warmup)."""
        m = (mood or "energetic").strip().lower()
        now = time.monotonic()

        with self._lock:
            if not refresh:
                cached = self._mood_cache.get(m)
                if cached and (now - cached[0]) < self.cache_ttl_sec:
                    return [dict(t) for t in cached[1][:limit]]
                if m in self._failed_until and now < self._failed_until[m]:
                    return []

            if not blocking:
                if m not in self._inflight_moods:
                    self._inflight_moods.add(m)
                    threading.Thread(
                        target=self._background_fetch_mood,
                        args=(m, limit, refresh),
                        daemon=True,
                        name=f"ytm-fetch-{m}",
                    ).start()
                return []

        return self._fetch_mood_sync(m, limit=limit)

    def _background_fetch_mood(self, mood: str, limit: int, refresh: bool) -> None:
        try:
            tracks = self._fetch_mood_sync(mood, limit=limit, pick_random_query=refresh)
            if tracks and self.on_tracks_loaded is not None:
                self.on_tracks_loaded(mood)
        finally:
            with self._lock:
                self._inflight_moods.discard(mood)

    def _fetch_mood_sync(self, mood: str, limit: int = 12, pick_random_query: bool = False) -> List[Dict[str, Any]]:
        queries = MOOD_SEARCH_QUERIES.get(mood, [f"{mood} mood songs music"])
        query = random.choice(queries) if pick_random_query and len(queries) > 1 else queries[0]
        tracks = self.search(query, mood=mood, limit=limit)
        with self._lock:
            if tracks:
                self._mood_cache[mood] = (time.monotonic(), [dict(t) for t in tracks])
                self._failed_until.pop(mood, None)
            else:
                self._failed_until[mood] = time.monotonic() + 45.0
        return [dict(t) for t in tracks[:limit]]
