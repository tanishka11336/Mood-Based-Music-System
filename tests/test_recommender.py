"""Unit tests for the music recommender and user preference store."""

from pathlib import Path
import tempfile
import unittest

from src.recommender import MusicRecommender, UserPreferencesStore, parse_track_metadata


class TestRecommender(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.music_dir = self.root / "music"
        for mood in ("happy", "sad", "energetic"):
            (self.music_dir / mood).mkdir(parents=True, exist_ok=True)

        (self.music_dir / "happy" / "Artist A - Sunshine Song (Official Video).mp3").write_bytes(b"mp3data1")
        (self.music_dir / "happy" / "Artist B - Joyful Beat.mp3").write_bytes(b"mp3data2")
        (self.music_dir / "happy" / "ignore_me.python").write_text("print('hi')", encoding="utf-8")
        (self.music_dir / "sad" / "Anuv Jain - AFSOS ft. AP Dhillon (Official Visualizer).mp3").write_bytes(b"mp3data3")
        (self.music_dir / "energetic" / "Pritam - Tumhi Ho Bandhu.mp3").write_bytes(b"mp3data4")

        self.prefs = UserPreferencesStore(self.root / "prefs.json")
        self.rec = MusicRecommender(music_dir=self.music_dir, prefs=self.prefs)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse_track_metadata(self) -> None:
        title, artist = parse_track_metadata("Anuv Jain - AFSOS ft. AP Dhillon (Official Visualizer).mp3")
        self.assertEqual(title, "AFSOS ft. AP Dhillon")
        self.assertEqual(artist, "Anuv Jain")

    def test_ignores_non_audio_files(self) -> None:
        tracks = self.rec.list_tracks()
        self.assertEqual(len(tracks), 4)
        self.assertFalse(any(t["filename"].endswith(".python") for t in tracks))

    def test_like_and_dislike_affect_ranking(self) -> None:
        t1 = "happy/Artist A - Sunshine Song (Official Video).mp3"
        t2 = "happy/Artist B - Joyful Beat.mp3"
        self.prefs.set_reaction(t2, "like")
        self.prefs.set_reaction(t1, "dislike")

        ranked = self.rec.recommend("happy", confidence=0.9, limit=5)
        self.assertEqual(ranked[0]["id"], t2)
        self.assertIn("Liked", ranked[0]["reason"])
        self.assertEqual(ranked[1]["id"], t1)

    def test_anti_repeat_recency_penalty(self) -> None:
        t1 = "happy/Artist A - Sunshine Song (Official Video).mp3"
        t2 = "happy/Artist B - Joyful Beat.mp3"
        self.rec.record_play(t1)

        picked = self.rec.pick_next_track("happy", confidence=0.85, current_track_id=t1)
        self.assertIsNotNone(picked)
        self.assertEqual(picked["id"], t2)

    def test_add_track_file_and_filter(self) -> None:
        added = self.rec.add_track_file("calm", "River Flows - Acoustic.mp3", b"audio-bytes")
        self.assertEqual(added["mood"], "calm")
        self.assertEqual(added["title"], "Acoustic")
        self.assertEqual(len(self.rec.list_tracks(mood="calm")), 1)

        with self.assertRaises(ValueError):
            self.rec.add_track_file("calm", "bad.txt", b"not-audio")

    def test_youtube_hybrid_recommendations_and_parsing(self) -> None:
        from src.youtube_music import YouTubeMusicClient, _parse_duration_text

        self.assertEqual(_parse_duration_text("3:45"), 225.0)
        self.assertEqual(_parse_duration_text("1:02:03"), 3723.0)

        class FakeYTClient:
            last_error = ""

            def get_mood_tracks(self, mood: str, limit: int = 12, refresh: bool = False, blocking: bool = True):
                return [
                    YouTubeMusicClient._normalize_track(
                        video_id="abc123",
                        title="Lo-Fi Rain",
                        artist="Chill Beats",
                        mood=mood,
                        duration_sec=190.0,
                    )
                ]

            def search(self, query: str, mood: str = "energetic", limit: int = 12):
                return [
                    YouTubeMusicClient._normalize_track(
                        video_id="xyz999",
                        title=f"Result for {query}",
                        artist="YT Artist",
                        mood=mood,
                        duration_sec=210.0,
                    )
                ]

        rec_yt = MusicRecommender(music_dir=self.music_dir, prefs=self.prefs, yt_client=FakeYTClient())
        # Calm folder is empty locally, yet maps cleanly to calm when YouTube is enabled
        self.prefs.update_settings({"emotion_to_mood": {"neutral": "calm"}})
        self.assertEqual(rec_yt.map_emotion_to_mood("neutral"), "calm")

        calm_recs = rec_yt.recommend("calm", confidence=0.85, fetch_remote=True)
        self.assertEqual(len(calm_recs), 1)
        self.assertEqual(calm_recs[0]["id"], "yt:abc123")
        self.assertEqual(calm_recs[0]["source"], "youtube")

        found = rec_yt.search_youtube("kesariya", mood="happy")
        self.assertEqual(found[0]["id"], "yt:xyz999")
        self.assertIsNotNone(rec_yt.get_track("yt:xyz999"))


if __name__ == "__main__":
    unittest.main()
