"""Unit tests for EmotionSmoother and VisionController Auto-DJ orchestration."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.analytics import MoodAnalytics
from src.audio_player import AudioPlayer
from src.emotion_engine import EmotionSmoother, VisionController
from src.recommender import MusicRecommender, UserPreferencesStore


class TestEmotionEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.music_dir = self.root / "music"
        for mood in ("happy", "sad", "energetic"):
            (self.music_dir / mood).mkdir(parents=True, exist_ok=True)
        (self.music_dir / "happy" / "Happy Song.mp3").write_bytes(b"h1")
        (self.music_dir / "sad" / "Sad Song.mp3").write_bytes(b"s1")
        (self.music_dir / "energetic" / "Energy Song.mp3").write_bytes(b"e1")

        self.prefs = UserPreferencesStore(self.root / "prefs.json")
        self.rec = MusicRecommender(music_dir=self.music_dir, prefs=self.prefs)
        self.player = AudioPlayer(recommender=self.rec, enable_mixer=False)
        self.analytics = MoodAnalytics(history_path=self.root / "history.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_smoother_requires_stability_window_before_confirming(self) -> None:
        smoother = EmotionSmoother(alpha=0.6, stability_window=3, min_confidence=0.35)
        happy_scores = {"happy": 88.0, "neutral": 12.0}
        sad_scores = {"sad": 85.0, "neutral": 15.0}

        r1 = smoother.update(happy_scores, "happy")
        self.assertEqual(r1["confirmed_mood"], "energetic")  # initial default until 3 consecutive
        self.assertAlmostEqual(r1["stability_progress"], 0.33, places=2)

        r2 = smoother.update(happy_scores, "happy")
        self.assertEqual(r2["confirmed_mood"], "energetic")
        self.assertAlmostEqual(r2["stability_progress"], 0.67, places=2)

        # Interrupted by sad resets streak
        r_interrupt = smoother.update(sad_scores, "sad")
        self.assertEqual(r_interrupt["confirmed_mood"], "energetic")
        self.assertEqual(r_interrupt["matching_streak"], 1)

        smoother.update(sad_scores, "sad")
        r_confirm = smoother.update(sad_scores, "sad")
        self.assertEqual(r_confirm["confirmed_mood"], "sad")
        self.assertEqual(r_confirm["stability_progress"], 1.0)

    def test_demo_mood_triggers_track_switch(self) -> None:
        vc = VisionController(
            recommender=self.rec,
            audio_player=self.player,
            analytics=self.analytics,
            analyzer_fn=lambda img: {
                "dominant_emotion": "happy",
                "scores": {"happy": 90.0, "neutral": 10.0},
                "confidence": 0.9,
                "face_detected": True,
            },
        )
        state = vc.simulate_emotion("happy", play_immediately=True)
        self.assertEqual(state["confirmed_mood"], "happy")
        self.assertEqual(self.player.get_state()["current_track"]["mood"], "happy")

        state2 = vc.simulate_emotion("sad", play_immediately=True)
        self.assertEqual(state2["confirmed_mood"], "sad")
        self.assertEqual(self.player.get_state()["current_track"]["mood"], "sad")

    def test_analyze_image_bytes_uses_cv_pipeline(self) -> None:
        vc = VisionController(
            recommender=self.rec,
            audio_player=self.player,
            analytics=self.analytics,
            analyzer_fn=lambda img: {
                "dominant_emotion": "surprise",
                "scores": {"surprise": 80.0, "happy": 15.0, "neutral": 5.0},
                "confidence": 0.8,
                "region": {"x": 10, "y": 10, "w": 50, "h": 50},
                "face_detected": True,
            },
        )
        img = np.zeros((120, 120, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)

        state = vc.analyze_image_bytes(buf.tobytes(), play_immediately=True)
        self.assertEqual(state["current_emotion"], "surprise")
        self.assertEqual(state["confirmed_mood"], "happy")
        self.assertEqual(self.player.get_state()["current_track"]["mood"], "happy")
        self.assertGreater(len(vc.get_latest_jpeg()), 0)

    def test_no_face_webcam_does_not_pollute_smoother(self) -> None:
        vc = VisionController(
            recommender=self.rec,
            audio_player=self.player,
            analytics=self.analytics,
            analyzer_fn=lambda img: {
                "dominant_emotion": "sad",
                "scores": {"sad": 95.0, "neutral": 5.0},
                "confidence": 0.95,
                "region": None,
                "face_detected": False,
            },
        )
        vc.simulate_emotion("happy", play_immediately=True)
        self.assertEqual(vc.get_state()["confirmed_mood"], "happy")

        st = vc._ingest_analysis(
            {
                "dominant_emotion": "sad",
                "scores": {"sad": 95.0, "neutral": 5.0},
                "confidence": 0.95,
                "region": None,
                "face_detected": False,
            },
            source="webcam",
        )
        self.assertFalse(st["face_detected"])
        self.assertIsNone(st["face_region"])
        self.assertEqual(st["confirmed_mood"], "happy")

        img = np.zeros((80, 80, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        with self.assertRaises(ValueError):
            vc.analyze_image_bytes(buf.tobytes(), play_immediately=True)

    def test_preprocess_face_crop_applies_padding(self) -> None:
        from src.emotion_engine import DeepFaceAnalyzer

        frame = np.full((200, 200, 3), 60, dtype=np.uint8)
        crop = DeepFaceAnalyzer._preprocess_face_crop(frame, {"x": 50, "y": 50, "w": 100, "h": 100})
        self.assertEqual(crop.shape, (124, 124, 3))

    def test_first_webcam_detection_locks_mood_and_plays_immediately(self) -> None:
        self.prefs.update_settings({"stability_window": 3, "auto_dj": True})
        vc = VisionController(
            recommender=self.rec,
            audio_player=self.player,
            analytics=self.analytics,
            analyzer_fn=lambda img: {
                "dominant_emotion": "happy",
                "scores": {"happy": 88.0, "neutral": 12.0},
                "confidence": 0.88,
                "region": {"x": 10, "y": 10, "w": 50, "h": 50},
                "face_detected": True,
            },
        )
        # Simulate opening camera state without spawning hardware webcam thread
        vc._pending_initial_lock = True
        vc.smoother.reset()

        # Frame with no face should not trigger default "energetic" playback
        st_no_face = vc._ingest_analysis(
            {
                "dominant_emotion": "neutral",
                "scores": {},
                "confidence": 0.0,
                "region": None,
                "face_detected": False,
            },
            source="webcam",
        )
        self.assertFalse(st_no_face["face_detected"])
        self.assertIsNone(self.player.get_state()["current_track"])
        self.assertTrue(vc._pending_initial_lock)

        # First real face frame immediately locks mood & starts matching track
        st_face = vc._ingest_analysis(
            {
                "dominant_emotion": "happy",
                "scores": {"happy": 88.0, "neutral": 12.0},
                "confidence": 0.88,
                "region": {"x": 10, "y": 10, "w": 50, "h": 50},
                "face_detected": True,
            },
            source="webcam",
        )
        self.assertFalse(vc._pending_initial_lock)
        self.assertEqual(st_face["current_emotion"], "happy")
        self.assertEqual(st_face["confirmed_mood"], "happy")
        self.assertEqual(st_face["stability_progress"], 1.0)
        self.assertAlmostEqual(st_face["scores"]["happy"], 88.0, places=1)
        self.assertEqual(self.player.get_state()["current_track"]["mood"], "happy")


if __name__ == "__main__":
    unittest.main()
