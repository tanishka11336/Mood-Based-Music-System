"""MoodTune AI — Main application entrypoint (Web UI & optional CLI mode)."""

import argparse
import threading
import time
import webbrowser

# Ensure src/__init__.py sets protobuf/tensorflow/deepface environment flags first
import src  # noqa: F401
from src.config import DATA_DIR, MUSIC_DIR


def run_web_ui(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True, auto_camera: bool = False) -> None:
    """Start the FastAPI web dashboard and optional auto-browser launch."""
    import uvicorn

    from src.server import create_app

    app = create_app(music_dir=MUSIC_DIR, data_dir=DATA_DIR)
    if auto_camera:
        app.state.ctx.vision.start_camera(0)

    url = f"http://{host}:{port}"
    print(f"MoodTune AI starting at {url}")

    if open_browser:
        def _open_when_ready() -> None:
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="info")


def run_cli_mode(camera_index: int = 0) -> None:
    """Real-time terminal + OpenCV window fallback mode."""
    import cv2

    from src.audio_player import AudioPlayer
    from src.emotion_engine import DeepFaceAnalyzer, EmotionSmoother
    from src.recommender import MusicRecommender, UserPreferencesStore

    prefs = UserPreferencesStore(DATA_DIR / "user_prefs.json")
    recommender = MusicRecommender(music_dir=MUSIC_DIR, prefs=prefs)
    player = AudioPlayer(recommender=recommender, enable_mixer=True)
    analyzer = DeepFaceAnalyzer()
    smoother = EmotionSmoother(stability_window=3, min_confidence=0.35)

    print("Loading DeepFace emotion model...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    last_analysis = 0.0
    last_mood = None
    last_switch = 0.0
    print("Running real-time CLI mode. Press 'q' in the video window to quit, 'n' for next track.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            now = time.monotonic()

            if now - last_analysis >= 1.0:
                last_analysis = now
                try:
                    res = analyzer.analyze(frame)
                    mapped = recommender.map_emotion_to_mood(res["dominant_emotion"])
                    state = smoother.update(res["scores"], mapped)
                    confirmed = state["confirmed_mood"]
                    conf = state["confidence"]
                    print(
                        f"Emotion: {state['dominant_emotion']} ({conf*100:.0f}%) "
                        f"-> Mood: {confirmed} [stability {state['stability_progress']*100:.0f}%]"
                    )
                    if confirmed != last_mood and (now - last_switch >= 15.0 or last_mood is None):
                        picked = recommender.pick_next_track(confirmed, confidence=conf)
                        if picked:
                            last_mood = confirmed
                            last_switch = now
                            player.play_track(picked["id"], reason=picked["reason"])
                            print(f"Playing: {picked['title']} ({picked['mood']})")
                except Exception as exc:
                    print(f"Analysis warning: {exc}")

            player.check_track_finished(smoother.confirmed_mood, 0.8)
            cv2.imshow("MoodTune AI (Press Q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                player.next_track(smoother.confirmed_mood, 0.8)
    finally:
        player.stop()
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="MoodTune AI — Mood-Based Music Recommendation System")
    parser.add_argument("--host", default="127.0.0.1", help="Host address for web UI (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port for web UI (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    parser.add_argument("--camera", action="store_true", help="Automatically start webcam capture on launch")
    parser.add_argument("--cli", action="store_true", help="Run in terminal + OpenCV window mode instead of Web UI")
    args = parser.parse_args()

    if args.cli:
        run_cli_mode()
    else:
        run_web_ui(
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            auto_camera=args.camera,
        )


if __name__ == "__main__":
    main()
