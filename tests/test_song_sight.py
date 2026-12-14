"""song-sight: finding timing places in a song from separated stems.

Synthetic only: generated stems (a tone with vibrato for the voice, clicks for the drums, a low tone for the
accompaniment). No real recordings, no Demucs, no Whisper model.

The scenario follows the acceptance test a listener who can hear audio set for the first real songs:
  - music stops, voice stays (a punchline standing alone): 5.0–6.5 s
  - inside it, a short dip of the voice (a hesitation before a word): 5.6–5.9 s
  - voice stops, accompaniment answers (must not count as silence): 10.0–11.0 s
  - everything silent: 13.0–13.6 s
  - an intro without voice (0–1 s) is not a place
  - a word inside a reported place stays visible

Run: python3 tests/test_song_sight.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import song_sight as ss  # noqa: E402

SR = ss.SR


def _tone(t, f):
    phase = 2 * np.pi * np.cumsum(f * (1 + 0.01 * np.sin(2 * np.pi * 5 * t))) / SR
    return sum(np.sin(k * phase) / k for k in range(1, 5))


def test_stems():
    t = np.arange(int(16 * SR)) / SR
    voice = 0.3 * _tone(t, 330)
    accomp = 0.3 * _tone(t, 110)
    drums = np.zeros_like(t)
    rng = np.random.RandomState(1)
    for s in np.arange(0, 16, 0.25):
        i = int(s * SR); n = min(400, len(t) - i)
        drums[i:i + n] += np.exp(-np.arange(n) / 60.0) * rng.randn(n)
    voice[t < 1.0] = 0
    for a, b in [(5.0, 6.5), (13.0, 13.6)]:
        sel = (t >= a) & (t < b); accomp[sel] = 0; drums[sel] = 0
    voice[(t >= 10.0) & (t < 11.0)] = 0
    voice[(t >= 13.0) & (t < 13.6)] = 0
    voice[(t >= 5.6) & (t < 5.9)] = 0
    return {"voice": voice.astype(np.float32), "drums": (0.8 * drums).astype(np.float32),
            "accompaniment": accomp.astype(np.float32), "voice_path": None}


class Places(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stems = test_stems()
        cls.places, cls.db = ss.find_places(cls.stems)

    def _at(self, start, kind):
        return [p for p in self.places if abs(p["from"] - start) < 0.3 and p["kind"] == kind]

    def test_music_stops_voice_stays(self):
        p = self._at(5.0, ss.STOP)
        self.assertEqual(len(p), 1, self.places)
        self.assertAlmostEqual(p[0]["to"], 6.5, delta=0.3)

    def test_short_dip_kept_inside_the_stop(self):
        stop = self._at(5.0, ss.STOP)[0]
        self.assertEqual(len(stop.get("dips", [])), 1, stop)
        self.assertAlmostEqual(stop["dips"][0][0], 5.6, delta=0.15)

    def test_answer_is_not_silence(self):
        self.assertEqual(len(self._at(10.0, ss.ANSWER)), 1, self.places)
        self.assertFalse(self._at(10.0, ss.SILENT))

    def test_everything_silent(self):
        self.assertEqual(len(self._at(13.0, ss.SILENT)), 1, self.places)

    def test_no_intro_and_no_false_alarms(self):
        self.assertFalse([p for p in self.places if p["from"] < 1.0], self.places)
        self.assertEqual(len(self.places), 3, self.places)

    def test_word_inside_a_place_stays_visible(self):
        sung = [{"text": "please", "words": [(9.2, 9.9, "lift"), (10.1, 10.6, "please?")]}]
        text = "\n".join(ss.describe(self._at(10.0, ss.ANSWER)[0], self.db, sung))
        self.assertIn("please?", text)
        self.assertIn("words lie inside this place", text)

    def test_punchline_standing_alone(self):
        sung = [{"text": "does not samba", "words": [(5.2, 5.5, "does"), (5.6, 5.9, "NOT"), (6.0, 6.4, "samba")]}]
        text = "\n".join(ss.describe(self._at(5.0, ss.STOP)[0], self.db, sung))
        self.assertIn("Standing alone: does NOT samba", text)

    def test_pulse(self):
        stop = ss.check_pulse(self.stems["drums"], self._at(5.0, ss.STOP)[0], 240.0)
        answer = ss.check_pulse(self.stems["drums"], self._at(10.0, ss.ANSWER)[0], 240.0)
        self.assertEqual(stop["audible"], 0, stop)
        self.assertEqual(answer["audible"], answer["expected"], answer)

    def test_held_tone_reads_as_sung(self):
        r = ss.voice_reading(self.stems["voice"], SR, 2.0, 4.0)
        self.assertEqual(r["reading"], "rather sung (held notes)", r)


class Edges(unittest.TestCase):
    def test_left_and_right_clips(self):
        import soundfile as sf
        y = np.arange(int(4 * SR), dtype=np.float32) / (4 * SR)
        with tempfile.TemporaryDirectory() as d:
            listed = ss.write_edges(y, [{"cut": (1.0, 3.0)}], d)
            self.assertEqual(len(listed), 2)
            left, _ = sf.read(f"{d}/P01_start_left.wav")
            right, _ = sf.read(f"{d}/P01_start_right.wav")
            self.assertAlmostEqual(len(left) / SR, 1.0, delta=0.01)
            self.assertAlmostEqual(len(right) / SR, 1.5, delta=0.01)
            self.assertLess(left[-1], right[0] + 1e-3)


class WholeRun(unittest.TestCase):
    """Runs the tool as from the command line (no Demucs, no Whisper)."""
    def test_command_line_end_to_end(self):
        import soundfile as sf
        s = test_stems()
        y = (s["voice"] + s["drums"] + s["accompaniment"]).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            sf.write(f"{d}/probe.wav", y, SR, subtype="PCM_16")
            ss.main([f"{d}/probe.wav", "--no-transcript", "--no-separation", "--zoom", "5",
                     "--edges", f"{d}/edges", "--out", f"{d}/report.md"])
            md = open(f"{d}/report.md", encoding="utf-8").read()
            self.assertIn("## Once through", md)
            self.assertIn("## Places that stand out (timing)", md)


class Lyrics(unittest.TestCase):
    def test_changes_and_repeats(self):
        text = "[Chorus]\nIt's the one who keeps the beat alive\n(whispered:) Hop on the one\nAlso: does not samba."
        sung = [{"text": "It's the one who keeps the beat alive"},
                {"text": "It's the one who keeps the beat alive"},
                {"text": "Also, there's not Samba."}]
        v = ss.lyrics_vs_sung(text, sung)
        self.assertIn(("does", "there's"), v["changed"])
        self.assertEqual(v["repeats"]["It's the one who keeps the beat alive"], (1, 2))
        self.assertFalse(ss.sounds_alike("does", "there's"))
        self.assertTrue(ss.sounds_alike("trip", "trick"))
        self.assertEqual(ss._norm("Galápagos"), ["galapagos"])


if __name__ == "__main__":
    unittest.main()
