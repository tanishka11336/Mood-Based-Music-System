"""Unit tests for AudioPlayer playback state machine."""

from pathlib import Path
import tempfile
import unittest

from src.audio_player import AudioPlayer
from src.recommender import MusicRecommender, UserPreferencesStore


class TestAudioPlayer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.music_dir = self.root / "music"
        (self.music_dir / "happy").mkdir(parents=True, exist_ok=True)
        (self.music_dir / "happy" / "Track 1.mp3").write_bytes(b"111")
        (self.music_dir / "happy" / "Track 2.mp3").write_bytes(b"222")

        self.prefs = UserPreferencesStore(self.root / "prefs.json")
        self.rec = MusicRecommender(music_dir=self.music_dir, prefs=self.prefs)
        self.rec.set_track_duration("happy/Track 1.mp3", 120.0)
        self.rec.set_track_duration("happy/Track 2.mp3", 95.0)
        self.player = AudioPlayer(recommender=self.rec, enable_mixer=False)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_play_pause_resume_seek_and_history(self) -> None:
        self.player.play_track("happy/Track 1.mp3", reason="Test")
        st = self.player.get_state()
        self.assertTrue(st["is_playing"])
        self.assertFalse(st["is_paused"])
        self.assertEqual(st["current_track"]["id"], "happy/Track 1.mp3")

        st = self.player.pause()
        self.assertTrue(st["is_paused"])

        st = self.player.resume()
        self.assertFalse(st["is_paused"])

        st = self.player.seek(45.0)
        self.assertGreaterEqual(st["position_sec"], 45.0)

        self.player.next_track("happy", 0.9)
        self.assertEqual(self.player.get_state()["current_track"]["id"], "happy/Track 2.mp3")

        self.player.prev_track()
        self.assertEqual(self.player.get_state()["current_track"]["id"], "happy/Track 1.mp3")

    def test_volume_mute_and_modes(self) -> None:
        st = self.player.set_volume(0.4)
        self.assertEqual(st["volume"], 0.4)
        st = self.player.toggle_mute()
        self.assertTrue(st["muted"])
        st = self.player.set_repeat_mode("one")
        self.assertEqual(st["repeat_mode"], "one")
        st = self.player.set_shuffle(True)
        self.assertTrue(st["shuffle"])

    def test_youtube_track_playback_and_sync(self) -> None:
        self.rec.register_youtube_tracks(
            [
                {
                    "id": "yt:vid1",
                    "video_id": "vid1",
                    "title": "YT Song",
                    "artist": "YT Artist",
                    "mood": "happy",
                    "duration_sec": 200.0,
                }
            ]
        )
        played = self.player.play_track("yt:vid1", reason="YouTube test")
        self.assertIsNotNone(played)
        self.assertEqual(played["source"], "youtube")
        # Should not prematurely mark YouTube track finished
        self.assertFalse(self.player.check_track_finished("happy", 0.9))

        self.player.sync_external_progress(track_id="yt:vid1", position_sec=50.0, duration_sec=215.0)
        st = self.player.get_state()
        self.assertGreaterEqual(st["position_sec"], 50.0)
        self.assertEqual(st["duration_sec"], 215.0)


if __name__ == "__main__":
    unittest.main()
