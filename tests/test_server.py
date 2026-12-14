"""Integration tests for FastAPI endpoints and WebSocket state updates."""

from pathlib import Path
import tempfile
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from src.server import create_app


class _FakeYT:
    last_error = ""

    def search(self, query: str, mood: str = "energetic", limit: int = 12):
        return [
            {
                "id": "yt:demo123",
                "video_id": "demo123",
                "title": f"YT {query}",
                "artist": "Demo Artist",
                "mood": mood,
                "duration_sec": 180.0,
                "thumbnail": "https://i.ytimg.com/vi/demo123/hqdefault.jpg",
                "source": "youtube",
            }
        ]

    def get_mood_tracks(self, mood: str, limit: int = 12, refresh: bool = False, blocking: bool = True):
        return self.search(f"{mood} mix", mood=mood, limit=limit)


class TestServerAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.music_dir = self.root / "music"
        for mood in ("happy", "sad", "energetic"):
            (self.music_dir / mood).mkdir(parents=True, exist_ok=True)
        (self.music_dir / "happy" / "Artist - Sunny Day.mp3").write_bytes(b"h1")
        (self.music_dir / "sad" / "Artist - Rainy Night.mp3").write_bytes(b"s1")
        (self.music_dir / "energetic" / "Artist - Power Run.mp3").write_bytes(b"e1")

        self.app = create_app(
            music_dir=self.music_dir,
            data_dir=self.root / "data",
            enable_mixer=False,
            warmup_model=False,
            start_services=False,
            yt_client=_FakeYT(),
            analyzer_fn=lambda img: {
                "dominant_emotion": "happy",
                "scores": {"happy": 88.0, "neutral": 12.0},
                "confidence": 0.88,
                "face_detected": True,
            },
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_health_and_state_and_ui(self) -> None:
        r_ui = self.client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("MoodTune", r_ui.text)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["tracks_count"], 3)

        r_state = self.client.get("/api/state")
        self.assertEqual(r_state.status_code, 200)
        body = r_state.json()
        self.assertIn("vision", body)
        self.assertIn("player", body)
        self.assertIn("recommendations", body)

    def test_demo_mood_player_reactions_and_settings(self) -> None:
        res = self.client.post("/api/demo-mood", json={"emotion": "happy", "play": True})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["vision"]["confirmed_mood"], "happy")
        self.assertEqual(data["player"]["current_track"]["id"], "happy/Artist - Sunny Day.mp3")

        # Like current track
        react = self.client.post(
            "/api/tracks/reaction",
            json={"track_id": "happy/Artist - Sunny Day.mp3", "reaction": "like"},
        )
        self.assertEqual(react.status_code, 200)
        self.assertEqual(react.json()["player"]["current_track"]["reaction"], "like")

        # Update settings
        upd = self.client.post(
            "/api/settings",
            json={"auto_dj": False, "stability_window": 4},
        )
        self.assertEqual(upd.status_code, 200)
        self.assertFalse(upd.json()["vision"]["auto_dj"])
        self.assertEqual(upd.json()["settings"]["stability_window"], 4)

    def test_analyze_image_and_upload_track(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)

        res = self.client.post(
            "/api/analyze-image",
            files={"file": ("face.jpg", buf.tobytes(), "image/jpeg")},
            data={"play": "true"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["vision"]["current_emotion"], "happy")

        up = self.client.post(
            "/api/tracks/upload",
            files={"file": ("New Artist - Calm Breeze.mp3", b"fake-mp3", "audio/mpeg")},
            data={"mood": "calm"},
        )
        self.assertEqual(up.status_code, 200)
        self.assertEqual(up.json()["track"]["mood"], "calm")

        frame = self.client.get("/api/video_frame")
        self.assertEqual(frame.status_code, 200)
        self.assertEqual(frame.headers["content-type"], "image/jpeg")

    def test_websocket_receives_initial_state(self) -> None:
        with self.client.websocket_connect("/ws") as ws:
            payload = ws.receive_json()
            self.assertIn("vision", payload)
            self.assertIn("player", payload)

    def test_youtube_search_play_and_ended(self) -> None:
        sr = self.client.get("/api/youtube/search", params={"q": "tum se hi", "mood": "happy"})
        self.assertEqual(sr.status_code, 200)
        tracks = sr.json()["tracks"]
        self.assertEqual(tracks[0]["id"], "yt:demo123")

        play = self.client.post("/api/player/play", json={"track_id": "yt:demo123"})
        self.assertEqual(play.status_code, 200)
        self.assertEqual(play.json()["player"]["current_track"]["source"], "youtube")

        sync = self.client.post(
            "/api/player/yt-sync",
            json={"track_id": "yt:demo123", "position_sec": 42.0, "duration_sec": 195.0},
        )
        self.assertEqual(sync.status_code, 200)

        ended = self.client.post("/api/player/ended")
        self.assertEqual(ended.status_code, 200)
        self.assertIsNotNone(ended.json()["player"]["current_track"])


if __name__ == "__main__":
    unittest.main()
