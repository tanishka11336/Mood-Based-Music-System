"""Real-time OpenCV face tracking, DeepFace emotion classification, smoothing, and Auto-DJ."""

from collections import deque
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.analytics import MoodAnalytics
from src.audio_player import AudioPlayer
from src.config import EMOTION_LABELS, MOOD_THEMES
from src.recommender import MusicRecommender


class DeepFaceAnalyzer:
    """Lazy-loading wrapper around DeepFace emotion classification + multi-stage face detection."""

    def __init__(self, detector_backend: str = "auto", calibrate: bool = True) -> None:
        self._lock = threading.Lock()
        self._deepface = None
        self._face_detector_mod = None
        self._built_detectors: Dict[str, Any] = {}
        self._failed_detectors: set = set()
        self.detector_backend: str = detector_backend
        self.calibrate: bool = calibrate
        self.active_detector: str = "opencv"
        self.status: str = "idle"  # idle | loading | ready | error
        self.error_message: str = ""

        self._cascades: List[cv2.CascadeClassifier] = []
        for fname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            cpath = cv2.data.haarcascades + fname
            clf = cv2.CascadeClassifier(cpath)
            if not clf.empty():
                self._cascades.append(clf)
        self._face_cascade = self._cascades[0] if self._cascades else cv2.CascadeClassifier()

    def configure(self, detector_backend: Optional[str] = None, calibrate: Optional[bool] = None) -> None:
        with self._lock:
            if detector_backend is not None and detector_backend in ("auto", "ssd", "mtcnn", "opencv"):
                self.detector_backend = detector_backend
            if calibrate is not None:
                self.calibrate = bool(calibrate)

    def warmup_async(self) -> None:
        if self.status in ("loading", "ready"):
            return
        thread = threading.Thread(target=self._ensure_loaded, daemon=True, name="deepface-warmup")
        thread.start()

    def _ensure_loaded(self) -> bool:
        with self._lock:
            if self._deepface is not None and self.status == "ready":
                return True
            self.status = "loading"
            self.error_message = ""
            try:
                # On TensorFlow 2.10-2.15 without tf-keras, pre-initialize tf.keras before
                # DeepFace sets TF_USE_LEGACY_KERAS=1, which otherwise breaks tensorflow.keras.
                try:
                    import importlib.util

                    if importlib.util.find_spec("tf_keras") is None:
                        import tensorflow as tf  # type: ignore

                        _ = tf.keras
                except Exception:
                    pass

                from deepface import DeepFace  # type: ignore

                try:
                    DeepFace.build_model("Emotion", task="facial_attribute")
                except TypeError:
                    DeepFace.build_model("Emotion")

                # Support DeepFace >=0.0.8x (deepface.modules.modeling) and legacy FaceDetector
                try:
                    from deepface.modules import modeling as df_modeling  # type: ignore

                    self._face_detector_mod = ("modeling", df_modeling)
                    if self.detector_backend in ("auto", "ssd") and "ssd" not in self._built_detectors:
                        try:
                            self._built_detectors["ssd"] = df_modeling.build_model(
                                task="face_detector", model_name="ssd"
                            )
                            self.active_detector = "ssd"
                        except Exception:
                            self._failed_detectors.add("ssd")
                except Exception:
                    try:
                        from deepface.detectors import FaceDetector  # type: ignore

                        self._face_detector_mod = ("legacy", FaceDetector)
                        if self.detector_backend in ("auto", "ssd") and "ssd" not in self._built_detectors:
                            try:
                                self._built_detectors["ssd"] = FaceDetector.build_model("ssd")
                                self.active_detector = "ssd"
                            except Exception:
                                self._failed_detectors.add("ssd")
                    except Exception:
                        self._face_detector_mod = None

                self._deepface = DeepFace
                self.status = "ready"
                return True
            except Exception as exc:
                self.status = "error"
                self.error_message = str(exc)
                return False

    def detect_faces_fast(self, frame_bgr: np.ndarray) -> List[Dict[str, int]]:
        """Fast multi-cascade Haar face bounding box detection for smooth live overlay."""
        if not self._cascades:
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        regions: List[Dict[str, int]] = []
        for clf in self._cascades:
            faces = clf.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=4,
                minSize=(50, 50),
            )
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    regions.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})
                break
        regions.sort(key=lambda r: r["w"] * r["h"], reverse=True)
        return regions

    def _detect_best_face(self, frame_bgr: np.ndarray) -> Tuple[Optional[Dict[str, int]], str]:
        """Detect the primary face region using configured backend with automatic fallbacks."""
        h_img, w_img = frame_bgr.shape[:2]

        order: List[str]
        if self.detector_backend == "auto":
            order = ["ssd", "opencv", "mtcnn"]
        else:
            order = [self.detector_backend, "opencv"]

        for backend in order:
            if backend == "opencv":
                fast = self.detect_faces_fast(frame_bgr)
                if fast:
                    return fast[0], "opencv"
                continue

            if self._face_detector_mod is None or backend in self._failed_detectors:
                continue

            try:
                mode, mod = self._face_detector_mod
                if mode == "modeling":
                    if backend not in self._built_detectors:
                        self._built_detectors[backend] = mod.build_model(
                            task="face_detector", model_name=backend
                        )
                    detector = self._built_detectors[backend]
                    objs = detector.detect_faces(frame_bgr)
                else:
                    if backend not in self._built_detectors:
                        self._built_detectors[backend] = mod.build_model(backend)
                    detector = self._built_detectors[backend]
                    objs = mod.detect_faces(detector, backend, frame_bgr, align=False)

                best_region: Optional[Dict[str, int]] = None
                best_area = 0
                for item in objs:
                    if hasattr(item, "x") and hasattr(item, "w"):
                        rx, ry, rw, rh = int(item.x), int(item.y), int(item.w), int(item.h)
                        conf = getattr(item, "confidence", None)
                    else:
                        _, region, conf = item
                        rx, ry, rw, rh = [int(v) for v in region[:4]]
                    if rw <= 20 or rh <= 20:
                        continue
                    # Ignore full-frame fallback boxes
                    if rw >= w_img * 0.95 and rh >= h_img * 0.95:
                        continue
                    if conf is not None and float(conf) < 0.55:
                        continue
                    area = rw * rh
                    if area > best_area:
                        best_area = area
                        best_region = {
                            "x": max(0, rx),
                            "y": max(0, ry),
                            "w": min(w_img - max(0, rx), rw),
                            "h": min(h_img - max(0, ry), rh),
                        }
                if best_region is not None:
                    return best_region, backend
            except Exception:
                self._failed_detectors.add(backend)
                continue

        return None, "none"

    @staticmethod
    def _preprocess_face_crop(frame_bgr: np.ndarray, region: Dict[str, int]) -> np.ndarray:
        """Crop the face with 12% margin and apply gentle CLAHE lighting normalization."""
        h_img, w_img = frame_bgr.shape[:2]
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        pad_x = int(w * 0.12)
        pad_y = int(h * 0.12)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return frame_bgr

        # Normalize luminance contrast without distorting facial features
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_norm = clahe.apply(l_chan)
        enhanced = cv2.cvtColor(cv2.merge((l_norm, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        return enhanced

    def analyze(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Detect face, normalize lighting, and run DeepFace emotion analysis."""
        if not self._ensure_loaded() or self._deepface is None:
            raise RuntimeError(self.error_message or "DeepFace model is unavailable")

        region, used_backend = self._detect_best_face(frame_bgr)
        if region is None:
            return {
                "dominant_emotion": "neutral",
                "scores": {},
                "confidence": 0.0,
                "region": None,
                "face_detected": False,
                "detector": "none",
            }

        self.active_detector = used_backend
        face_crop = self._preprocess_face_crop(frame_bgr, region)

        result = self._deepface.analyze(
            img_path=face_crop,
            actions=["emotion"],
            detector_backend="skip",
            enforce_detection=False,
            silent=True,
        )

        entry = result[0] if isinstance(result, list) else result
        raw_emotions = entry.get("emotion", {})
        scores: Dict[str, float] = {}
        for label in EMOTION_LABELS:
            val = max(0.0, float(raw_emotions.get(label, 0.0)))
            scores[label] = val

        # Mild calibration: reduce FER-2013 neutral over-dominance & shadow fear spikes
        if self.calibrate:
            scores["neutral"] *= 0.68
            scores["fear"] *= 0.85

        total = sum(scores.values())
        if total > 0:
            scores = {k: round((v / total) * 100.0, 2) for k, v in scores.items()}
        else:
            scores = {k: (100.0 if k == "neutral" else 0.0) for k in EMOTION_LABELS}

        dominant = max(scores, key=scores.get)
        confidence = round(scores.get(dominant, 0.0) / 100.0, 3)
        return {
            "dominant_emotion": dominant,
            "scores": scores,
            "confidence": confidence,
            "region": region,
            "face_detected": True,
            "detector": used_backend,
        }


class EmotionSmoother:
    """Applies EMA smoothing and consecutive-window stability before confirming mood shifts."""

    def __init__(self, alpha: float = 0.45, stability_window: int = 3, min_confidence: float = 0.35) -> None:
        self.alpha = max(0.1, min(1.0, alpha))
        self.stability_window = max(1, int(stability_window))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self.ema_scores: Dict[str, float] = {
            k: (100.0 if k == "neutral" else 0.0) for k in EMOTION_LABELS
        }
        self._initialized = False
        self._recent_moods: Deque[str] = deque(maxlen=self.stability_window)
        self.confirmed_mood: str = "energetic"
        self.candidate_mood: str = "energetic"

    def reset(self) -> None:
        self.ema_scores = {
            k: (100.0 if k == "neutral" else 0.0) for k in EMOTION_LABELS
        }
        self._initialized = False
        self._recent_moods.clear()
        self.confirmed_mood = "energetic"
        self.candidate_mood = "energetic"

    def configure(self, stability_window: Optional[int] = None, min_confidence: Optional[float] = None) -> None:
        if stability_window is not None:
            new_win = max(1, min(10, int(stability_window)))
            if new_win != self.stability_window:
                self.stability_window = new_win
                self._recent_moods = deque(list(self._recent_moods)[-new_win:], maxlen=new_win)
        if min_confidence is not None:
            self.min_confidence = max(0.0, min(1.0, float(min_confidence)))

    def update(self, raw_scores: Dict[str, float], mapped_mood: str) -> Dict[str, Any]:
        if not self._initialized:
            for k in EMOTION_LABELS:
                self.ema_scores[k] = float(raw_scores.get(k, 0.0))
            self._initialized = True
        else:
            for k in EMOTION_LABELS:
                val = float(raw_scores.get(k, 0.0))
                self.ema_scores[k] = self.alpha * val + (1.0 - self.alpha) * self.ema_scores[k]

        total = sum(self.ema_scores.values())
        if total > 0:
            normalized = {k: round((v / total) * 100.0, 2) for k, v in self.ema_scores.items()}
        else:
            normalized = dict(self.ema_scores)

        dominant = max(normalized, key=normalized.get)
        confidence = round(normalized[dominant] / 100.0, 3)

        self.candidate_mood = mapped_mood
        self._recent_moods.append(mapped_mood)
        matching_streak = 0
        for m in reversed(self._recent_moods):
            if m == mapped_mood:
                matching_streak += 1
            else:
                break

        stability_progress = round(min(1.0, matching_streak / float(self.stability_window)), 2)
        if matching_streak >= self.stability_window and confidence >= self.min_confidence:
            self.confirmed_mood = mapped_mood

        return {
            "dominant_emotion": dominant,
            "mapped_mood": mapped_mood,
            "confirmed_mood": self.confirmed_mood,
            "confidence": confidence,
            "scores": normalized,
            "stability_progress": stability_progress,
            "matching_streak": matching_streak,
            "stability_window": self.stability_window,
        }


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        return (245, 158, 11)
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)


class VisionController:
    """Orchestrates webcam capture, frame annotation, DeepFace inference, and Auto-DJ."""

    def __init__(
        self,
        recommender: MusicRecommender,
        audio_player: AudioPlayer,
        analytics: MoodAnalytics,
        analyzer: Optional[DeepFaceAnalyzer] = None,
        analyzer_fn: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
        on_state_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self.recommender = recommender
        self.audio_player = audio_player
        self.analytics = analytics
        settings = self.recommender.prefs.get_settings()
        self.analyzer = analyzer or DeepFaceAnalyzer(
            detector_backend=str(settings.get("detector_backend", "auto")),
            calibrate=bool(settings.get("emotion_calibration", True)),
        )
        self._custom_analyzer_fn = analyzer_fn
        self.on_state_change = on_state_change

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._camera_thread: Optional[threading.Thread] = None
        self._monitor_thread: Optional[threading.Thread] = None

        self.auto_dj: bool = bool(settings.get("auto_dj", True))
        self.analysis_interval_sec: float = float(settings.get("analysis_interval_sec", 0.8))
        self.auto_switch_cooldown_sec: float = float(settings.get("auto_switch_cooldown_sec", 12.0))

        self.smoother = EmotionSmoother(
            alpha=0.55,
            stability_window=int(settings.get("stability_window", 2)),
            min_confidence=float(settings.get("min_confidence", 0.30)),
        )

        self.camera_active: bool = False
        self.camera_index: int = 0
        self.camera_error: str = ""
        self.fps: float = 0.0
        self.face_detected: bool = False
        self.face_region: Optional[Dict[str, int]] = None
        self.last_analysis_ts: float = 0.0
        self.last_source: str = "idle"
        self.last_auto_switch_ts: float = 0.0
        self.last_auto_mood: Optional[str] = None
        self._pending_initial_lock: bool = False

        self.current_emotion: str = "neutral"
        self.current_mood: str = "energetic"
        self.confirmed_mood: str = "energetic"
        self.confidence: float = 0.0
        self.stability_progress: float = 0.0
        self.scores: Dict[str, float] = {
            k: (100.0 if k == "neutral" else 0.0) for k in EMOTION_LABELS
        }

        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: bytes = self._render_placeholder_jpeg(
            "Camera Paused",
            "Click Open Camera for live detection or Upload a Photo",
        )

    def start_background_services(self, warmup_model: bool = True) -> None:
        if warmup_model and self._custom_analyzer_fn is None:
            self.analyzer.warmup_async()
        if self._monitor_thread is None or not self._monitor_thread.is_alive():
            self._stop_event.clear()
            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                daemon=True,
                name="moodtune-monitor",
            )
            self._monitor_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.stop_camera()
        self.analytics.save_snapshot()

    def _notify(self) -> None:
        if self.on_state_change is not None:
            try:
                self.on_state_change()
            except Exception:
                pass

    def _run_analysis(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        if self._custom_analyzer_fn is not None:
            return self._custom_analyzer_fn(frame_bgr)
        return self.analyzer.analyze(frame_bgr)

    def start_camera(self, camera_index: int = 0) -> Dict[str, Any]:
        with self._lock:
            self.camera_index = int(camera_index)
            if self.camera_active and self._camera_thread and self._camera_thread.is_alive():
                return self.get_state()

            self.camera_error = ""
            self.camera_active = True
            self._pending_initial_lock = True
            self.last_auto_mood = None
            self.last_auto_switch_ts = 0.0
            self.stability_progress = 0.0
            self.smoother.reset()
            self.last_source = "webcam"
            self._latest_jpeg = self._render_placeholder_jpeg(
                "Opening Camera...",
                "Initializing OpenCV webcam & DeepFace emotion classifier",
            )
            if self._custom_analyzer_fn is None and self.analyzer.status in ("idle", "error"):
                self.analyzer.warmup_async()
            self._camera_thread = threading.Thread(
                target=self._camera_loop,
                daemon=True,
                name="moodtune-camera",
            )
            self._camera_thread.start()
        self._notify()
        return self.get_state()

    def stop_camera(self) -> Dict[str, Any]:
        with self._lock:
            self.camera_active = False
            self._pending_initial_lock = False
            self.fps = 0.0
            self.face_detected = False
            self.face_region = None
            self._latest_jpeg = self._render_placeholder_jpeg(
                "Camera Paused",
                "Click Open Camera for live detection or Upload a Photo",
            )
        self._notify()
        return self.get_state()

    def _open_capture(self, index: int) -> cv2.VideoCapture:
        # CAP_DSHOW is typically faster and more reliable on Windows, with fallbacks
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(cv2.CAP_MSMF)
        cap = cv2.VideoCapture()
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap
            cap.release()
        return cap

    def _camera_loop(self) -> None:
        cap = self._open_capture(self.camera_index)
        if not cap.isOpened():
            with self._lock:
                self.camera_active = False
                self.camera_error = (
                    "Webcam could not be opened. Check permissions or use Photo Upload / Demo Mood."
                )
                self._latest_jpeg = self._render_placeholder_jpeg(
                    "No Webcam Detected",
                    "Use Upload Photo or Demo Mood buttons to test recommendations",
                )
            self._notify()
            return

        last_frame_time = time.monotonic()
        last_analyze_time = -self.analysis_interval_sec
        analyzing_lock = threading.Lock()
        empty_reads = 0

        try:
            while self.camera_active and not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    empty_reads += 1
                    if empty_reads >= 60:
                        with self._lock:
                            self.camera_active = False
                            self._pending_initial_lock = False
                            self.camera_error = (
                                "Webcam opened but produced no frames. Check if another app is using the camera."
                            )
                            self._latest_jpeg = self._render_placeholder_jpeg(
                                "Webcam Busy or Unavailable",
                                "Close other camera apps or upload a photo to detect mood",
                            )
                        self._notify()
                        break
                    time.sleep(0.05)
                    continue
                empty_reads = 0

                frame = cv2.flip(frame, 1)
                now = time.monotonic()
                dt = max(0.001, now - last_frame_time)
                last_frame_time = now
                instant_fps = 1.0 / dt

                fast_faces = (
                    self.analyzer.detect_faces_fast(frame)
                    if self._custom_analyzer_fn is None
                    else []
                )

                with self._lock:
                    self._latest_frame_bgr = frame
                    self.fps = round(0.8 * self.fps + 0.2 * instant_fps, 1) if self.fps else round(instant_fps, 1)
                    if fast_faces:
                        self.face_region = fast_faces[0]
                        self.face_detected = True
                    elif (time.time() - self.last_analysis_ts) > max(1.5, self.analysis_interval_sec * 1.5):
                        self.face_region = None
                        self.face_detected = False

                # Trigger emotion inference immediately on first frame and then on configured cadence
                effective_interval = (
                    min(self.analysis_interval_sec, 0.25)
                    if self._pending_initial_lock
                    else self.analysis_interval_sec
                )
                if (now - last_analyze_time) >= effective_interval and analyzing_lock.acquire(blocking=False):
                    last_analyze_time = now
                    frame_copy = frame.copy()

                    def _infer() -> None:
                        try:
                            res = self._run_analysis(frame_copy)
                            self._ingest_analysis(res, source="webcam")
                        except Exception as exc:
                            with self._lock:
                                self.analyzer.error_message = str(exc)
                            self._notify()
                        finally:
                            analyzing_lock.release()

                    threading.Thread(target=_infer, daemon=True, name="deepface-infer").start()

                annotated = self._annotate_frame(frame)
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()

                time.sleep(0.025)
        finally:
            cap.release()

    def _ingest_analysis(
        self,
        res: Dict[str, Any],
        source: str = "webcam",
        force_confirm: bool = False,
    ) -> Dict[str, Any]:
        face_found = bool(res.get("face_detected", True))
        if not face_found:
            with self._lock:
                self.face_detected = False
                self.face_region = None
                self.last_source = source
            self._notify()
            if source in ("upload", "snapshot"):
                raise ValueError("No face detected. Try better lighting or a clearer front-facing frame.")
            return self.get_state()

        with self._lock:
            raw_scores = res.get("scores", {})
            raw_dominant = str(res.get("dominant_emotion", "neutral")).lower()
            mapped_mood = self.recommender.map_emotion_to_mood(raw_dominant)
            if self._custom_analyzer_fn is None:
                self.analyzer.error_message = ""

            if source == "webcam" and self._pending_initial_lock:
                force_confirm = True
                self._pending_initial_lock = False

            if force_confirm:
                # Confirm immediately on first camera lock, one-shot snapshots, or photo uploads
                for _ in range(self.smoother.stability_window):
                    smoothed = self.smoother.update(raw_scores, mapped_mood)
                self.smoother.confirmed_mood = mapped_mood
                smoothed["confirmed_mood"] = mapped_mood
                smoothed["stability_progress"] = 1.0
            else:
                smoothed = self.smoother.update(raw_scores, mapped_mood)

            self.current_emotion = smoothed["dominant_emotion"]
            self.current_mood = smoothed["mapped_mood"]
            self.confirmed_mood = smoothed["confirmed_mood"]
            self.confidence = smoothed["confidence"]
            self.scores = smoothed["scores"]
            self.stability_progress = smoothed["stability_progress"]
            self.face_detected = True
            self.face_region = res.get("region") or self.face_region
            self.last_analysis_ts = time.time()
            self.last_source = source

        self.analytics.record_detection(
            dominant_emotion=self.current_emotion,
            mapped_mood=self.current_mood,
            confidence=self.confidence,
            scores=self.scores,
            source=source,
        )

        self._maybe_auto_switch_music(force=force_confirm)
        self._notify()
        return self.get_state()

    def _maybe_auto_switch_music(self, force: bool = False) -> None:
        with self._lock:
            if not self.auto_dj and not force:
                return
            if self._pending_initial_lock and not force:
                return
            target_mood = self.confirmed_mood
            now = time.monotonic()
            player_state = self.audio_player.get_state()
            current_track = player_state.get("current_track")

            should_switch = False
            if current_track is None and (self.auto_dj or force):
                should_switch = True
            elif force and (current_track is None or current_track.get("mood") != target_mood):
                should_switch = True
            elif (
                self.auto_dj
                and target_mood != self.last_auto_mood
                and (now - self.last_auto_switch_ts) >= self.auto_switch_cooldown_sec
            ):
                if current_track is None or current_track.get("mood") != target_mood:
                    should_switch = True

            if not should_switch:
                return

            picked = self.recommender.pick_next_track(
                mood=target_mood,
                confidence=self.confidence,
                current_track_id=current_track["id"] if current_track else None,
                shuffle=self.audio_player.shuffle,
            )
            if picked is not None:
                self.last_auto_mood = target_mood
                self.last_auto_switch_ts = now
                reason = f"Auto-DJ ({self.current_emotion.title()} → {target_mood.title()})"
                self.analytics.record_event(
                    kind="mood_switch",
                    title=f"Mood shifted to {target_mood.title()}",
                    detail=f"Detected {self.current_emotion} ({int(self.confidence * 100)}%)",
                    mood=target_mood,
                )
                self.audio_player.play_track(picked["id"], reason=reason)

    def scan_now(self, play_immediately: bool = True) -> Dict[str, Any]:
        """Run immediate emotion analysis on the current webcam frame (or open camera briefly)."""
        frame = None
        with self._lock:
            if self._latest_frame_bgr is not None:
                frame = self._latest_frame_bgr.copy()

        if frame is None:
            cap = self._open_capture(self.camera_index)
            if not cap.isOpened():
                raise RuntimeError("No webcam available to scan. Upload a photo or use Demo Mood.")
            try:
                for _ in range(4):
                    ret, tmp = cap.read()
                    if ret and tmp is not None:
                        frame = cv2.flip(tmp, 1)
            finally:
                cap.release()

        if frame is None:
            raise RuntimeError("Failed to capture a frame from the webcam.")

        res = self._run_analysis(frame)
        self._ingest_analysis(res, source="snapshot", force_confirm=play_immediately)
        annotated = self._annotate_frame(frame)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()
        return self.get_state()

    def analyze_image_bytes(self, image_bytes: bytes, play_immediately: bool = True) -> Dict[str, Any]:
        """Analyze an uploaded image file via DeepFace and recommend/play matching music."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode uploaded image.")

        res = self._run_analysis(frame)
        self._ingest_analysis(res, source="upload", force_confirm=play_immediately)
        annotated = self._annotate_frame(frame)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()
        return self.get_state()

    def simulate_emotion(self, emotion: str, play_immediately: bool = True) -> Dict[str, Any]:
        """Inject a simulated emotion reading for camera-free testing or demos."""
        target = emotion.strip().lower()
        if target not in EMOTION_LABELS:
            raise ValueError(f"Unknown emotion '{emotion}'. Must be one of {EMOTION_LABELS}")

        scores = {k: (82.0 if k == target else 3.0) for k in EMOTION_LABELS}
        res = {
            "dominant_emotion": target,
            "scores": scores,
            "confidence": 0.82,
            "region": None,
            "face_detected": True,
        }
        state = self._ingest_analysis(res, source="demo", force_confirm=play_immediately)
        if not self.camera_active:
            with self._lock:
                self._latest_jpeg = self._render_placeholder_jpeg(
                    f"Demo Mood: {target.title()}",
                    f"Mapped to {self.confirmed_mood.title()} playlist (82% confidence)",
                    accent_hex=MOOD_THEMES.get(self.confirmed_mood, {}).get("accent", "#f59e0b"),
                )
        return state

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        saved = self.recommender.prefs.update_settings(updates)
        with self._lock:
            self.auto_dj = bool(saved.get("auto_dj", True))
            self.analysis_interval_sec = max(0.3, float(saved.get("analysis_interval_sec", 0.8)))
            self.auto_switch_cooldown_sec = max(2.0, float(saved.get("auto_switch_cooldown_sec", 12.0)))
            self.smoother.configure(
                stability_window=int(saved.get("stability_window", 2)),
                min_confidence=float(saved.get("min_confidence", 0.30)),
            )
            self.analyzer.configure(
                detector_backend=str(saved.get("detector_backend", "auto")),
                calibrate=bool(saved.get("emotion_calibration", True)),
            )
            # Re-evaluate mapped mood under updated emotion_to_mood mapping
            self.current_mood = self.recommender.map_emotion_to_mood(self.current_emotion)
        self._notify()
        return saved

    def _annotate_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        with self._lock:
            region = dict(self.face_region) if self.face_region else None
            emotion = self.current_emotion
            mood = self.confirmed_mood
            conf_pct = int(round(self.confidence * 100))
            fps = self.fps

        accent_hex = MOOD_THEMES.get(mood, {}).get("accent", "#f59e0b")
        color = _hex_to_bgr(accent_hex)

        if region and region.get("w", 0) > 0 and region.get("h", 0) > 0:
            x, y, rw, rh = region["x"], region["y"], region["w"], region["h"]
            # Subtle translucent highlight + sharp corner brackets
            corner = max(14, min(rw, rh) // 5)
            thickness = 3
            # Top-left
            cv2.line(canvas, (x, y), (x + corner, y), color, thickness)
            cv2.line(canvas, (x, y), (x, y + corner), color, thickness)
            # Top-right
            cv2.line(canvas, (x + rw, y), (x + rw - corner, y), color, thickness)
            cv2.line(canvas, (x + rw, y), (x + rw, y + corner), color, thickness)
            # Bottom-left
            cv2.line(canvas, (x, y + rh), (x + corner, y + rh), color, thickness)
            cv2.line(canvas, (x, y + rh), (x, y + rh - corner), color, thickness)
            # Bottom-right
            cv2.line(canvas, (x + rw, y + rh), (x + rw - corner, y + rh), color, thickness)
            cv2.line(canvas, (x + rw, y + rh), (x + rw, y + rh - corner), color, thickness)

            label = f"{emotion.upper()} {conf_pct}%"
            label_y = max(28, y - 10)
            cv2.rectangle(canvas, (x, label_y - 22), (x + 175, label_y + 4), color, -1)
            cv2.putText(
                canvas,
                label,
                (x + 8, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )

        # Compact HUD pill bottom-left
        hud = f"MOOD: {mood.upper()}  |  {fps:.0f} FPS" if fps > 0 else f"MOOD: {mood.upper()}"
        cv2.rectangle(canvas, (12, h - 38), (245, h - 10), (15, 23, 42), -1)
        cv2.rectangle(canvas, (12, h - 38), (245, h - 10), color, 1)
        cv2.putText(
            canvas,
            hud,
            (22, h - 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _render_placeholder_jpeg(
        self,
        title: str,
        subtitle: str,
        accent_hex: str = "#38bdf8",
    ) -> bytes:
        w, h = 640, 360
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (22, 17, 15)  # Deep slate BGR
        color = _hex_to_bgr(accent_hex)

        # Subtle grid lines
        for gx in range(0, w, 40):
            cv2.line(img, (gx, 0), (gx, h), (32, 26, 22), 1)
        for gy in range(0, h, 40):
            cv2.line(img, (0, gy), (w, gy), (32, 26, 22), 1)

        cv2.circle(img, (w // 2, h // 2 - 42), 36, color, 2)
        cv2.circle(img, (w // 2, h // 2 - 42), 10, color, -1)

        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        cv2.putText(
            img,
            title,
            ((w - tw) // 2, h // 2 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (248, 250, 252),
            2,
            cv2.LINE_AA,
        )

        (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            img,
            subtitle,
            (max(16, (w - sw) // 2), h // 2 + 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 190, 205),
            1,
            cv2.LINE_AA,
        )

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok else b""

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    mood = self.confirmed_mood
                    conf = self.confidence
                advanced = self.audio_player.check_track_finished(mood, conf)
                if advanced:
                    self._notify()
            except Exception:
                pass
            time.sleep(0.5)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            cooldown_remaining = max(
                0.0,
                self.auto_switch_cooldown_sec - (time.monotonic() - self.last_auto_switch_ts),
            ) if self.last_auto_switch_ts > 0 else 0.0

            return {
                "camera_active": self.camera_active,
                "camera_index": self.camera_index,
                "camera_error": self.camera_error,
                "fps": self.fps,
                "face_detected": self.face_detected,
                "face_region": self.face_region,
                "model_status": "ready" if self._custom_analyzer_fn is not None else self.analyzer.status,
                "model_error": self.analyzer.error_message,
                "detector": "custom" if self._custom_analyzer_fn is not None else self.analyzer.active_detector,
                "current_emotion": self.current_emotion,
                "current_mood": self.current_mood,
                "confirmed_mood": self.confirmed_mood,
                "confidence": self.confidence,
                "stability_progress": self.stability_progress,
                "scores": dict(self.scores),
                "auto_dj": self.auto_dj,
                "cooldown_remaining_sec": round(cooldown_remaining, 1),
                "last_source": self.last_source,
                "last_analysis_ts": self.last_analysis_ts,
                "theme": MOOD_THEMES.get(self.confirmed_mood, MOOD_THEMES["energetic"]),
            }
