"""FastAPI backend, REST API, MJPEG video stream, and WebSocket telemetry."""

import asyncio
from contextlib import asynccontextmanager
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.analytics import MoodAnalytics
from src.audio_player import AudioPlayer
from src.config import DATA_DIR, MUSIC_DIR, STATIC_DIR
from src.emotion_engine import VisionController
from src.recommender import MusicRecommender, UserPreferencesStore
from src.youtube_music import YouTubeMusicClient


class PlayRequest(BaseModel):
    track_id: str
    reason: Optional[str] = None


class SeekRequest(BaseModel):
    position_sec: float


class VolumeRequest(BaseModel):
    volume: float


class ModeRequest(BaseModel):
    repeat_mode: Optional[str] = None
    shuffle: Optional[bool] = None


class ReactionRequest(BaseModel):
    track_id: str
    reaction: str  # like | dislike | none


class DemoMoodRequest(BaseModel):
    emotion: str
    play: bool = True


class CameraStartRequest(BaseModel):
    camera_index: int = 0


class SettingsUpdateRequest(BaseModel):
    auto_dj: Optional[bool] = None
    music_source: Optional[str] = None
    analysis_interval_sec: Optional[float] = None
    stability_window: Optional[int] = None
    auto_switch_cooldown_sec: Optional[float] = None
    min_confidence: Optional[float] = None
    detector_backend: Optional[str] = None
    emotion_calibration: Optional[bool] = None
    emotion_to_mood: Optional[Dict[str, str]] = None


class YouTubeMoodRequest(BaseModel):
    mood: str = "energetic"
    refresh: bool = False
    limit: int = 12


class YouTubeSyncRequest(BaseModel):
    track_id: Optional[str] = None
    position_sec: Optional[float] = None
    duration_sec: Optional[float] = None


def _parse_multipart_form(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """Parse multipart/form-data using Python's standard library (no python-multipart needed)."""
    if "multipart/form-data" not in content_type.lower():
        raise ValueError("Expected multipart/form-data request.")

    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + body
    )
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}

    if not msg.is_multipart():
        raise ValueError("Malformed multipart payload.")

    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[name] = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")

    return fields, files


class AppContext:
    """Holds application services and manages WebSocket state broadcasting."""

    def __init__(
        self,
        music_dir: Path = MUSIC_DIR,
        data_dir: Path = DATA_DIR,
        enable_mixer: bool = True,
        warmup_model: bool = True,
        analyzer_fn: Optional[Any] = None,
        yt_client: Optional[Any] = None,
        enable_youtube: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.prefs = UserPreferencesStore(self.data_dir / "user_prefs.json")
        if yt_client is not None:
            self.yt_client = yt_client
        elif enable_youtube:
            self.yt_client = YouTubeMusicClient(on_tracks_loaded=lambda _m: self._trigger_broadcast())
        else:
            self.yt_client = None
        self.recommender = MusicRecommender(
            music_dir=music_dir,
            prefs=self.prefs,
            yt_client=self.yt_client,
        )
        self.analytics = MoodAnalytics(history_path=self.data_dir / "session_history.json")
        self.audio_player = AudioPlayer(
            recommender=self.recommender,
            enable_mixer=enable_mixer,
            on_track_started=self._on_track_started,
        )
        self.vision = VisionController(
            recommender=self.recommender,
            audio_player=self.audio_player,
            analytics=self.analytics,
            analyzer_fn=analyzer_fn,
            on_state_change=self._trigger_broadcast,
        )
        self.clients: Set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._broadcast_event: Optional[asyncio.Event] = None
        self._warmup_model = warmup_model

    def _on_track_started(self, track: Dict[str, Any], reason: str) -> None:
        self.analytics.record_event(
            kind="track_play",
            title=track.get("title", "Unknown Track"),
            detail=f"{track.get('artist', '')} • {reason}",
            mood=track.get("mood", ""),
        )
        self._trigger_broadcast()

    def _trigger_broadcast(self) -> None:
        if self._loop is not None and self._broadcast_event is not None:
            try:
                self._loop.call_soon_threadsafe(self._broadcast_event.set)
            except RuntimeError:
                pass

    def build_full_state(self) -> Dict[str, Any]:
        vision_state = self.vision.get_state()
        player_state = self.audio_player.get_state()
        current_track = player_state.get("current_track")
        recs = self.recommender.recommend(
            mood=vision_state["confirmed_mood"],
            confidence=vision_state["confidence"] or 0.8,
            current_track_id=current_track["id"] if current_track else None,
            limit=8,
            shuffle=player_state.get("shuffle", False),
        )
        return {
            "vision": vision_state,
            "player": player_state,
            "recommendations": recs,
            "moods": self.recommender.get_moods(),
            "settings": self.prefs.get_settings(),
            "analytics": self.analytics.get_summary(),
        }


def create_app(
    music_dir: Path = MUSIC_DIR,
    data_dir: Path = DATA_DIR,
    enable_mixer: bool = True,
    warmup_model: bool = True,
    analyzer_fn: Optional[Any] = None,
    start_services: bool = True,
    yt_client: Optional[Any] = None,
    enable_youtube: Optional[bool] = None,
) -> FastAPI:
    """Create and configure the MoodTune AI FastAPI application."""
    yt_enabled = start_services if enable_youtube is None else enable_youtube
    ctx = AppContext(
        music_dir=music_dir,
        data_dir=data_dir,
        enable_mixer=enable_mixer,
        warmup_model=warmup_model,
        analyzer_fn=analyzer_fn,
        yt_client=yt_client,
        enable_youtube=yt_enabled,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ctx._loop = asyncio.get_running_loop()
        ctx._broadcast_event = asyncio.Event()
        broadcaster_task = None
        if start_services:
            ctx.vision.start_background_services(warmup_model=warmup_model)
            broadcaster_task = asyncio.create_task(_ws_broadcaster(ctx))
        try:
            yield
        finally:
            if broadcaster_task is not None:
                broadcaster_task.cancel()
            ctx.vision.shutdown()
            ctx.audio_player.stop()

    app = FastAPI(title="MoodTune AI", version="2.0.0", lifespan=lifespan)
    app.state.ctx = ctx

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> Response:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>MoodTune AI</h1><p>UI assets missing in static/</p>", status_code=404)
        return FileResponse(str(index_path))

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_status": ctx.vision.get_state()["model_status"],
            "mixer_available": ctx.audio_player.mixer_available,
            "tracks_count": len(ctx.recommender.list_tracks()),
        }

    @app.get("/api/state")
    async def get_state() -> Dict[str, Any]:
        return ctx.build_full_state()

    @app.get("/api/video_frame")
    async def video_frame() -> Response:
        return Response(content=ctx.vision.get_latest_jpeg(), media_type="image/jpeg")

    @app.get("/api/video_feed")
    async def video_feed() -> StreamingResponse:
        async def frame_generator():
            while True:
                jpeg = ctx.vision.get_latest_jpeg()
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(0.05)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.post("/api/camera/start")
    async def camera_start(req: Optional[CameraStartRequest] = None) -> Dict[str, Any]:
        idx = req.camera_index if req else 0
        ctx.vision.start_camera(idx)
        return ctx.build_full_state()

    @app.post("/api/camera/stop")
    async def camera_stop() -> Dict[str, Any]:
        ctx.vision.stop_camera()
        return ctx.build_full_state()

    @app.post("/api/camera/scan")
    async def camera_scan() -> Dict[str, Any]:
        try:
            ctx.vision.scan_now(play_immediately=True)
            return ctx.build_full_state()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/analyze-image")
    async def analyze_image(request: Request) -> Dict[str, Any]:
        content_type = request.headers.get("content-type", "")
        body = await request.body()
        try:
            fields, files = _parse_multipart_form(content_type, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        file_entry = files.get("file") or (next(iter(files.values())) if files else None)
        if not file_entry or not file_entry[1]:
            raise HTTPException(status_code=400, detail="Empty image upload.")

        play_immediately = fields.get("play", "true").lower() != "false"
        try:
            ctx.vision.analyze_image_bytes(file_entry[1], play_immediately=play_immediately)
            return ctx.build_full_state()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/demo-mood")
    async def demo_mood(req: DemoMoodRequest) -> Dict[str, Any]:
        try:
            ctx.vision.simulate_emotion(req.emotion, play_immediately=req.play)
            return ctx.build_full_state()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/player/play")
    async def player_play(req: PlayRequest) -> Dict[str, Any]:
        track = ctx.audio_player.play_track(
            req.track_id,
            reason=req.reason or "Selected by user",
        )
        if track is None:
            raise HTTPException(status_code=404, detail="Track not found or failed to load.")
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/toggle")
    async def player_toggle() -> Dict[str, Any]:
        vs = ctx.vision.get_state()
        ctx.audio_player.toggle_play_pause(
            fallback_mood=vs["confirmed_mood"],
            confidence=vs["confidence"] or 0.8,
        )
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/pause")
    async def player_pause() -> Dict[str, Any]:
        ctx.audio_player.pause()
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/resume")
    async def player_resume() -> Dict[str, Any]:
        ctx.audio_player.resume()
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/stop")
    async def player_stop() -> Dict[str, Any]:
        ctx.audio_player.stop()
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/next")
    async def player_next() -> Dict[str, Any]:
        vs = ctx.vision.get_state()
        ctx.audio_player.next_track(
            mood=vs["confirmed_mood"],
            confidence=vs["confidence"] or 0.8,
        )
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/prev")
    async def player_prev() -> Dict[str, Any]:
        ctx.audio_player.prev_track()
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/ended")
    async def player_ended() -> Dict[str, Any]:
        vs = ctx.vision.get_state()
        ctx.audio_player.next_track(
            mood=vs["confirmed_mood"],
            confidence=vs["confidence"] or 0.8,
            auto_advance=True,
        )
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/yt-sync")
    async def player_yt_sync(req: YouTubeSyncRequest) -> Dict[str, Any]:
        ctx.audio_player.sync_external_progress(
            track_id=req.track_id,
            position_sec=req.position_sec,
            duration_sec=req.duration_sec,
        )
        return {"ok": True}

    @app.post("/api/player/seek")
    async def player_seek(req: SeekRequest) -> Dict[str, Any]:
        ctx.audio_player.seek(req.position_sec)
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/volume")
    async def player_volume(req: VolumeRequest) -> Dict[str, Any]:
        ctx.audio_player.set_volume(req.volume)
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/mute")
    async def player_mute() -> Dict[str, Any]:
        ctx.audio_player.toggle_mute()
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/player/mode")
    async def player_mode(req: ModeRequest) -> Dict[str, Any]:
        if req.repeat_mode is not None:
            ctx.audio_player.set_repeat_mode(req.repeat_mode)
        if req.shuffle is not None:
            ctx.audio_player.set_shuffle(req.shuffle)
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.get("/api/tracks")
    async def list_tracks(
        mood: Optional[str] = None,
        favorites: bool = False,
        q: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "tracks": ctx.recommender.list_tracks(mood=mood, favorites_only=favorites, query=q),
            "moods": ctx.recommender.get_moods(),
        }

    @app.get("/api/tracks/audio/{mood}/{filename}")
    async def stream_audio(mood: str, filename: str) -> FileResponse:
        track = ctx.recommender.get_track(f"{mood.lower()}/{filename}")
        if track is None:
            raise HTTPException(status_code=404, detail="Track not found.")
        return FileResponse(track.path, filename=track.filename)

    @app.post("/api/tracks/reaction")
    async def track_reaction(req: ReactionRequest) -> Dict[str, Any]:
        reaction = None if req.reaction == "none" else req.reaction
        if reaction not in (None, "like", "dislike"):
            raise HTTPException(status_code=400, detail="Reaction must be like, dislike, or none.")
        if ctx.recommender.get_track(req.track_id) is None:
            raise HTTPException(status_code=404, detail="Track not found.")
        ctx.prefs.set_reaction(req.track_id, reaction)
        ctx.audio_player.refresh_current_track_metadata()
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.post("/api/tracks/upload")
    async def upload_track(request: Request) -> Dict[str, Any]:
        content_type = request.headers.get("content-type", "")
        body = await request.body()
        try:
            fields, files = _parse_multipart_form(content_type, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        file_entry = files.get("file") or (next(iter(files.values())) if files else None)
        if not file_entry or not file_entry[1]:
            raise HTTPException(status_code=400, detail="Empty audio upload.")

        filename, content = file_entry
        mood = fields.get("mood", "energetic")
        try:
            track = ctx.recommender.add_track_file(mood, filename or "upload.mp3", content)
            ctx._trigger_broadcast()
            return {"track": track, "state": ctx.build_full_state()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/library/rescan")
    async def rescan_library() -> Dict[str, Any]:
        ctx.recommender.scan_library()
        ctx._trigger_broadcast()
        return ctx.build_full_state()

    @app.get("/api/youtube/search")
    async def youtube_search(
        q: str,
        mood: str = "energetic",
        limit: int = 12,
    ) -> Dict[str, Any]:
        if ctx.yt_client is None:
            raise HTTPException(status_code=503, detail="YouTube Music integration is disabled.")
        safe_limit = max(1, min(25, int(limit)))
        tracks = ctx.recommender.search_youtube(query=q, mood=mood, limit=safe_limit)
        return {
            "tracks": tracks,
            "error": getattr(ctx.yt_client, "last_error", ""),
        }

    @app.post("/api/youtube/mood")
    async def youtube_mood(req: YouTubeMoodRequest) -> Dict[str, Any]:
        if ctx.yt_client is None:
            raise HTTPException(status_code=503, detail="YouTube Music integration is disabled.")
        safe_limit = max(1, min(25, int(req.limit)))
        tracks = ctx.recommender.fetch_youtube_mood(
            mood=req.mood,
            limit=safe_limit,
            refresh=req.refresh,
        )
        ctx._trigger_broadcast()
        return {
            "tracks": tracks,
            "state": ctx.build_full_state(),
            "error": getattr(ctx.yt_client, "last_error", ""),
        }

    @app.get("/api/settings")
    async def get_settings() -> Dict[str, Any]:
        return ctx.prefs.get_settings()

    @app.post("/api/settings")
    async def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
        updates = {k: v for k, v in req.dict().items() if v is not None}
        ctx.vision.update_settings(updates)
        return ctx.build_full_state()

    @app.get("/api/analytics")
    async def get_analytics() -> Dict[str, Any]:
        return ctx.analytics.get_summary()

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        ctx.clients.add(websocket)
        try:
            await websocket.send_json(ctx.build_full_state())
            while True:
                await websocket.receive_text()
                await websocket.send_json(ctx.build_full_state())
        except WebSocketDisconnect:
            ctx.clients.discard(websocket)
        except Exception:
            ctx.clients.discard(websocket)

    return app


async def _ws_broadcaster(ctx: AppContext) -> None:
    while True:
        if ctx._broadcast_event is not None:
            try:
                await asyncio.wait_for(ctx._broadcast_event.wait(), timeout=0.6)
                ctx._broadcast_event.clear()
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(0.6)

        if not ctx.clients:
            continue

        payload = ctx.build_full_state()
        stale: List[WebSocket] = []
        for ws in list(ctx.clients):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            ctx.clients.discard(ws)
