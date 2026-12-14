#!/usr/bin/env python3
"""song-sight: a listening report for songs (made with Suno and the like).

Listen the way a musician does: once through (overview, structure), then zoom into the places that stand out.
The song is split into stems (voice, drums, accompaniment = bass + rest) with Demucs, or roughly via
harmonic/percussive separation when Demucs is not available. The report looks for timing, in five kinds:

  - "music stops, voice stays" and "music steps back, voice in front" (stop-time: the punchline stands alone),
  - "voice stops, accompaniment answers" (an instrumental reply between two lines),
  - "short dip of the voice, music silent" (a tiny hesitation before a word),
  - "everything silent".

For each place: three level strips (voice, drums, accompaniment) with 2 s before and 2.5 s after, every word that
touches the window (even inside a pause), a pulse check (how many of the expected beats are audible: reverb is
not pulse), a rough reading of the voice (sung or spoken) and a suggested cut that keeps whole sounds.

Developed with a listener who can hear audio and who supplied the acceptance test. The first version only looked
for pauses of the voice and called a stretch "silent" in which a word was still being sung. What the listener
heard instead: in these songs the joke is usually not a pause of the voice but a pause of the music.

A translator, not an ear. It measures; it does not interpret. Every place is a hint where listening is worthwhile.

Usage:
  python3 song_sight.py SONG.m4a [--lyrics LYRICS.txt] [--out report.md] [--zoom SECONDS ...]
                        [--stems-dir DIR] [--edges DIR] [--no-transcript] [--no-separation]

Needs librosa and soundfile; demucs for the stems; faster-whisper for the words.
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
VOICE_BAND = (300.0, 3500.0)
LEVEL_HOP = 256          # level grid ≈ 11.6 ms
ON_DB = -20.0            # a stem counts as sounding above -20 dB below its loud range (95th percentile)
VOICE_OFF_MIN = 0.6      # the voice must be silent at least this long
MUSIC_OFF_MIN = 0.5      # the music must be silent at least this long
SILENT_MIN = 0.4
DIP_MIN = 0.2            # short dip of the voice, only where the music is silent too
BEFORE = 2.0
AFTER = 2.5              # a little longer, so word endings and the re-entry of the music are included

STOP = "music stops, voice stays"
STEP_BACK = "music steps back, voice in front"
ANSWER = "voice stops, accompaniment answers"
DIP = "short dip of the voice, music silent"
SILENT = "everything silent"
PARTIAL = "music stops, voice only partly"


def _lr():
    import librosa
    return librosa


def load(path, sr=SR):
    return _lr().load(str(path), sr=sr, mono=True)[0]


def _runs(mask):
    """Contiguous True runs as (start, end_exclusive)."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i)); start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


# ---------------------------------------------------------------- once through

def harmonic_percussive(y, sr=SR):
    lr = _lr()
    S = lr.stft(y, n_fft=2048, hop_length=HOP)
    H, P = lr.decompose.hpss(S)
    return {"H": H, "total": np.abs(S).sum(0),
            "harmonic_to_percussive": float((np.abs(H) ** 2).sum() / max((np.abs(P) ** 2).sum(), 1e-12))}


def overview(y, sr, hp):
    lr = _lr()
    duration = len(y) / sr
    tempo, beats = lr.beat.beat_track(y=y, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    bt = lr.frames_to_time(beats, sr=sr, hop_length=HOP)
    steadiness = float(np.std(np.diff(bt)) * 1000) if len(bt) > 2 else float("nan")
    t = np.arange(len(hp["total"])) * HOP / sr
    blocks = [float(np.mean(hp["total"][(t >= a) & (t < a + 10)])) for a in range(0, int(duration), 10)]
    top = max(blocks) if blocks else 1
    curve = "".join(str(min(9, int(9 * b / top))) for b in blocks)
    chroma = lr.feature.chroma_cqt(y=lr.istft(hp["H"], hop_length=HOP), sr=sr, hop_length=HOP)
    dom = chroma.argmax(0)
    changes = float(np.sum(dom[1:] != dom[:-1]) / duration)
    return {"duration": round(duration), "tempo": round(tempo, 1), "steadiness_ms": round(steadiness),
            "harmonic_to_percussive": round(hp["harmonic_to_percussive"], 2),
            "pitch_changes_per_s": round(changes, 1), "energy_10s": curve}


def structure(y, sr, parts=None):
    """Rough sections with letters: equal letters sound alike (a chorus coming back)."""
    lr = _lr()
    mf = lr.feature.mfcc(y=y, sr=sr, hop_length=HOP, n_mfcc=13)
    ch = lr.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    feat = np.vstack([lr.util.normalize(mf, axis=1), ch])
    duration = len(y) / sr
    k = parts or max(4, min(16, int(duration / 15)))
    bounds = lr.segment.agglomerative(feat, k)
    times = list(lr.frames_to_time(bounds, sr=sr, hop_length=HOP)) + [duration]
    means = [feat[:, bounds[i]:(bounds[i + 1] if i + 1 < len(bounds) else feat.shape[1])].mean(1)
             for i in range(len(bounds))]
    names, protos = [], []
    for m in means:
        best, score = None, 0.0
        for j, v in enumerate(protos):
            c = float(np.dot(m, v) / (np.linalg.norm(m) * np.linalg.norm(v) + 1e-9))
            if c > score:
                best, score = j, c
        if best is not None and score > 0.97:
            names.append(chr(65 + best))
        else:
            protos.append(m); names.append(chr(65 + len(protos) - 1))
    return [{"from": round(float(times[i]), 1), "to": round(float(times[i + 1]), 1), "part": names[i]}
            for i in range(len(bounds))]


# ---------------------------------------------------------------- words

def transcribe(path, model="small", language="en"):
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, _ = m.transcribe(str(path), language=language, beam_size=5, word_timestamps=True)
    return [{"from": round(s.start, 1), "to": round(s.end, 1), "text": s.text.strip(),
             "words": [(round(w.start, 2), round(w.end, 2), w.word.strip()) for w in (s.words or [])]}
            for s in segs]


def _norm(text):
    text = unicodedata.normalize("NFKD", text.lower().replace("—", " ").replace("-", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9' ]", "", text).split()


def sounds_alike(a, b):
    """Rough: a similar letter sequence points to a recognition error rather than a real change."""
    return difflib.SequenceMatcher(a=a.replace(" ", ""), b=b.replace(" ", "")).ratio() >= 0.6


def lyrics_vs_sung(written, sung):
    """Compares the written lyrics with what was sung, word by word: changed, added, left out, repeated."""
    lines = [z.strip() for z in written.splitlines()
             if z.strip() and not z.strip().startswith("[") and not z.strip().startswith("(")]
    want = [w for z in lines for w in _norm(z)]
    got = [w for s in sung for w in _norm(s["text"] if isinstance(s, dict) else s)]
    sm = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    changed, added, left_out = [], [], []
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "replace":
            changed.append((" ".join(want[a1:a2]), " ".join(got[b1:b2])))
        elif op == "insert":
            added.append(" ".join(got[b1:b2]))
        elif op == "delete":
            left_out.append(" ".join(want[a1:a2]))

    def count(seq, n):
        return sum(1 for i in range(len(seq) - len(n) + 1) if seq[i:i + len(n)] == n)
    repeats = {}
    for z in dict.fromkeys(lines):
        n = _norm(z)
        if len(n) >= 3:
            repeats[z] = (count(want, n), count(got, n))
    return {"match": round(sm.ratio(), 2), "changed": changed, "added": added, "left_out": left_out,
            "repeats": repeats}


# ---------------------------------------------------------------- stems and places

def separate(path, out_dir):
    """Demucs into vocals/drums/bass/other. Reuses stems already in out_dir. Returns a dict or None."""
    import subprocess
    out = Path(out_dir)
    stem = out / "htdemucs" / Path(path).stem
    if not all((stem / f"{k}.wav").exists() for k in ("vocals", "drums", "bass", "other")):
        r = subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "-d", "cpu", "-o", str(out), str(path)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not (stem / "vocals.wav").exists():
            return None
    s = {k: load(stem / f"{k}.wav") for k in ("vocals", "drums", "bass", "other")}
    return {"voice": s["vocals"], "drums": s["drums"], "accompaniment": s["bass"] + s["other"],
            "voice_path": stem / "vocals.wav"}


def rough_separate(y, sr=SR):
    """Fallback without Demucs: harmonic/percussive, voice band as voice. Much less precise."""
    lr = _lr()
    S = lr.stft(y, n_fft=2048, hop_length=HOP)
    H, P = lr.decompose.hpss(S)
    fr = lr.fft_frequencies(sr=sr, n_fft=2048)
    band = ((fr >= VOICE_BAND[0]) & (fr <= VOICE_BAND[1]))[:, None]
    n = len(y)
    return {"voice": lr.istft(H * band, hop_length=HOP, length=n),
            "drums": lr.istft(P, hop_length=HOP, length=n),
            "accompaniment": lr.istft(H * ~band, hop_length=HOP, length=n), "voice_path": None}


def level(x, sr=SR):
    """Level in dB relative to the loud range of the stem (95th percentile), on the LEVEL_HOP grid."""
    r = _lr().feature.rms(y=x, frame_length=1024, hop_length=LEVEL_HOP)[0]
    return 20 * np.log10(r / (np.percentile(r, 95) + 1e-12) + 1e-6)


def _on(db, sr=SR, smooth_s=0.12):
    k = max(1, int(smooth_s * sr / LEVEL_HOP))
    return np.convolve(db, np.ones(k) / k, mode="same") > ON_DB


def find_places(stems, sr=SR):
    """Timing places from separated stems (dict with voice/drums/accompaniment as signals)."""
    db = {k: level(stems[k], sr) for k in ("voice", "drums", "accompaniment")}
    n = min(len(v) for v in db.values())
    db = {k: v[:n] for k, v in db.items()}
    t = np.arange(n) * LEVEL_HOP / sr
    voice = _on(db["voice"], sr)
    accomp = _on(db["accompaniment"], sr)
    music = _on(db["drums"], sr) | accomp
    dt = LEVEL_HOP / sr
    found = []

    def surrounded(mask, a, e, s=1.5):
        """The stem was there before and after (no intros, no outros)."""
        e = min(e, n - 1)
        before = (t >= t[a] - s) & (t < t[a])
        after = (t > t[e]) & (t <= t[e] + s)
        return before.any() and after.any() and mask[before].mean() > 0.5 and mask[after].mean() > 0.5

    for a, e in _runs(~music):
        if (e - a) * dt < MUSIC_OFF_MIN or not surrounded(music, a, e):
            continue
        share = voice[a:e].mean()
        kind = STOP if share > 0.5 else (SILENT if share < 0.2 and (e - a) * dt >= SILENT_MIN else PARTIAL)
        found.append({"from": round(float(t[a]), 2), "to": round(float(t[e - 1]), 2), "kind": kind})
    for a, e in _runs(~voice):
        if (e - a) * dt < VOICE_OFF_MIN or not surrounded(voice, a, e):
            continue
        if accomp[a:e].mean() > 0.5:
            found.append({"from": round(float(t[a]), 2), "to": round(float(t[e - 1]), 2), "kind": ANSWER})

    # Music steps back: clearly quieter than just before (≥ 12 dB below the median of the previous 4 s) while
    # the voice stays. Catches stop-times in which reverb or a remnant of accompaniment crosses the hard threshold.
    music_db = np.maximum(db["drums"], db["accompaniment"])
    k = max(1, int(0.5 / dt))
    music_smooth = np.convolve(music_db, np.ones(k) / k, mode="same")
    earlier = np.array([np.median(music_smooth[max(0, i - int(4 / dt)):max(1, i - int(0.5 / dt))]) for i in range(n)])
    back = (music_smooth < earlier - 12) & voice
    taken = [(g["from"], g["to"]) for g in found]
    for a, e in _runs(back):
        if (e - a) * dt < 0.75:
            continue
        fa, fe = float(t[a]), float(t[e - 1])
        if any(x <= fe and fa <= y for x, y in taken):
            continue
        found.append({"from": round(fa, 2), "to": round(fe, 2), "kind": STEP_BACK})

    # Short dips: the voice hesitates briefly while the music is silent too. Shorter than a voice pause,
    # so a kind of its own. Inside a stop-time it is kept there as a sub-finding, not reported twice.
    for a, e in _runs(~voice):
        dur = (e - a) * dt
        if not (DIP_MIN <= dur < VOICE_OFF_MIN) or not surrounded(voice, a, e, s=0.5):
            continue
        around = slice(max(0, a - int(0.3 / dt)), min(n, e + int(0.3 / dt)))
        parents = [g for g in found if g["kind"] in (STOP, STEP_BACK, PARTIAL)
                   and g["from"] <= t[a] and t[e - 1] <= g["to"]]
        if parents:
            parents[0].setdefault("dips", []).append((round(float(t[a]), 2), round(float(t[e - 1]), 2)))
        elif music[around].mean() < 0.5:
            found.append({"from": round(float(t[a]), 2), "to": round(float(t[e - 1]), 2), "kind": DIP})

    # Suggested cuts that keep whole sounds. Places stay as found; in addition:
    #  - music places end only when the voice has really faded (below -35 dB, at most +1.5 s),
    #  - voice pauses begin only when the voice's tail has fallen below -35 dB.
    quiet = np.convolve(db["voice"], np.ones(3) / 3, mode="same") < -35
    for g in found:
        a = int(g["from"] / dt); e = min(n - 1, int(g["to"] / dt))
        cs, ce = g["from"], g["to"]
        if g["kind"] in (STOP, STEP_BACK, PARTIAL):
            j = e
            while j < min(n - 1, e + int(1.5 / dt)) and not quiet[j]:
                j += 1
            ce = float(t[j])
        else:
            i = a
            while i < e and not quiet[i]:
                i += 1
            cs = float(t[i]) if i < e else g["from"]
        g["cut"] = (round(cs, 2), round(ce, 2))
        g["duration"] = round(g["to"] - g["from"], 2)
    found.sort(key=lambda g: g["from"])
    return found, db


def check_pulse(drums, place, tempo, sr=SR):
    """Are the expected beats missing? Drum energy (reverb) is not the same as pulse.

    Lays a beat grid from the tempo through the place (anchored at the last strong onset before it) and checks
    for each expected beat whether the drums have an onset there."""
    if not tempo:
        return None
    lr = _lr()
    env = lr.onset.onset_strength(y=drums, sr=sr, hop_length=LEVEL_HOP)
    t = np.arange(len(env)) * LEVEL_HOP / sr
    beat = 60.0 / tempo
    before = (t >= place["from"] - 4) & (t < place["from"])
    if not before.any():
        return None
    phase = float(np.max(t[before][np.argsort(env[before])[-4:]]))
    expected = [x for x in np.arange(phase, place["to"] + 1e-6, beat) if x >= place["from"]]
    if not expected:
        return None
    typical = float(np.median(np.sort(env[before])[-4:]))
    audible = sum(1 for x in expected if env[(t >= x - 0.06) & (t <= x + 0.06)].max(initial=0) > 0.3 * typical)
    return {"expected": len(expected), "audible": audible}


def voice_reading(y, sr, start, end):
    """Rough reading of the voice in a window: held notes (sung) or gliding pitch (spoken)."""
    lr = _lr()
    a, e = int(max(0, start) * sr), int(min(len(y) / sr, end) * sr)
    if e - a < sr // 2:
        return None
    part = lr.effects.harmonic(y[a:e])
    f0, voiced, _ = lr.pyin(part, fmin=70, fmax=800, sr=sr, frame_length=2048, hop_length=HOP)
    f0 = f0[voiced & ~np.isnan(f0)]
    if len(f0) < 10:
        return {"voiced": round(float(np.mean(voiced)), 2), "reading": "hardly any pitch"}
    held = float(np.mean(np.abs(np.diff(12 * np.log2(f0 / 440.0))) < 0.15))
    reading = ("rather sung (held notes)" if held > 0.6 else
               "rather spoken (gliding pitch)" if held < 0.4 else "in between")
    return {"voiced": round(float(np.mean(voiced)), 2), "held": round(held, 2),
            "median_hz": round(float(np.median(f0))), "reading": reading}


# ---------------------------------------------------------------- report

def strip(db, start, end, sr=SR, step=0.25):
    t = np.arange(len(db)) * LEVEL_HOP / sr
    out = []
    for x in np.arange(max(0.0, start), end, step):
        sel = (t >= x) & (t < x + step)
        if not sel.any():
            break
        v = db[sel].mean()
        out.append("█" if v > -6 else "▆" if v > -12 else "▃" if v > -20 else "▁" if v > -30 else "·")
    return "".join(out)


def words_in_window(sung, start, end):
    """Every word touching the window, including those inside a pause."""
    return [w for s in sung for w in s.get("words", []) if w[1] > start and w[0] < end]


def describe(p, db, sung, sr=SR):
    a, e = p["from"] - BEFORE, p["to"] + AFTER
    lines = [f"- **{p['from']:.2f}–{p['to']:.2f} s** ({p['duration']} s): {p['kind']}",
             (f"  - Suggested cut (whole sounds, unchecked, listen first): {p['cut'][0]:.2f}–{p['cut'][1]:.2f} s"
              if p.get("cut") else "  - Suggested cut: –"),
             f"  - Window {max(0.0, a):.2f}–{e:.2f} s, per 0.25 s (█ loud … · silent):",
             f"    - Voice         `{strip(db['voice'], a, e, sr)}`",
             f"    - Drums         `{strip(db['drums'], a, e, sr)}`",
             f"    - Accompaniment `{strip(db['accompaniment'], a, e, sr)}`"]
    for da, de in p.get("dips", []):
        lines.append(f"  - inside: short dip of the voice {da:.2f}–{de:.2f} s")
    pu = p.get("pulse")
    if pu:
        lines.append(f"  - Pulse: {pu['audible']} of {pu['expected']} expected beats audible "
                     "(grid from the tempo; can be off at half or double time)")
    r = p.get("voice_reading")
    if r:
        lines.append(f"  - Voice in this place: {r['reading']}")
    ws = words_in_window(sung, a, e)
    if ws:
        lines.append("  - Words (word times are search hints, not onsets): " + " · ".join(f"{w[0]:.2f} {w[2]}" for w in ws))
        inside = [w[2] for w in ws if w[1] > p["from"] and w[0] < p["to"]]
        if inside and p["kind"] in (STOP, STEP_BACK, PARTIAL):
            lines.append("  - Standing alone: " + " ".join(inside))
        elif inside and p["kind"] != "zoom":
            lines.append("  - Note: words lie inside this place (" + ", ".join(inside)
                         + "). Word times and levels disagree; listen to the window.")
    return lines


def write_edges(y, places, out_dir, sr=SR, side=1.5):
    """Two-sided listening test of every cut edge: one clip left and one right of it.

    Names: P01_start_left.wav, P01_start_right.wav, P01_end_left.wav, P01_end_right.wav.
    Returns a list of (number, edge, time)."""
    import soundfile as sf
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    listed = []
    for nr, p in enumerate(places, 1):
        if not p.get("cut"):
            continue
        for edge, when in (("start", p["cut"][0]), ("end", p["cut"][1])):
            i = int(when * sr)
            sf.write(out / f"P{nr:02d}_{edge}_left.wav", y[max(0, i - int(side * sr)):i], sr, subtype="PCM_16")
            sf.write(out / f"P{nr:02d}_{edge}_right.wav", y[i:min(len(y), i + int(side * sr))], sr, subtype="PCM_16")
            listed.append((nr, edge, when))
    return listed


def report(path, lyrics=None, zooms=(), transcript=True, model="small", separation=True, stems_dir=None,
           edges_dir=None, language="en"):
    import tempfile
    y = load(path)
    hp = harmonic_percussive(y)
    ov = overview(y, SR, hp)
    parts = structure(y, SR)
    stems, how = None, "rough (harmonic/percussive, no Demucs; imprecise)"
    if separation:
        stems = separate(path, stems_dir or tempfile.mkdtemp(prefix="song_sight_"))
        if stems:
            how = "Demucs (voice, drums, accompaniment = bass + rest)"
    if stems is None:
        stems = rough_separate(y)
    sung = transcribe(stems.get("voice_path") or path, model, language) if transcript else []
    places, db = find_places(stems)
    all_words = [w for s in sung for w in s.get("words", [])]
    for p in places:
        # Align the end of a music place with word boundaries: the last word inside, whole, plus 0.25 s of tail,
        # but not into the next word (otherwise the cut runs into the next line).
        if p["kind"] in (STOP, STEP_BACK, PARTIAL) and all_words and p.get("cut"):
            inside = [w for w in all_words if w[1] > p["from"] and w[0] < p["to"]]
            if inside:
                end = inside[-1][1] + 0.25
                nxt = [w[0] for w in all_words if w[0] > inside[-1][1]]
                if nxt:
                    end = min(end, nxt[0] - 0.05)
                p["cut"] = (p["cut"][0], round(max(p["to"], min(p["cut"][1], end)), 2))
        if p["kind"] in (STOP, STEP_BACK, PARTIAL):
            p["voice_reading"] = voice_reading(stems["voice"], SR, p["from"], p["to"] + 0.5)
        if p["kind"] != DIP:
            p["pulse"] = check_pulse(stems["drums"], p, ov["tempo"])

    z = [f"# Song listening report: {Path(path).name}", "",
         "A translator, not an ear. Measured, not interpreted. Every place is a hint where listening is worthwhile.",
         f"Stems: {how}." + (" Words recognised on the voice stem." if stems.get("voice_path") else ""),
         "", "## Once through", "",
         f"- Duration {ov['duration']} s, tempo ≈ {ov['tempo']} bpm (may be counted at half or double time), "
         f"beat varies by {ov['steadiness_ms']} ms",
         f"- Harmonic to percussive: {ov['harmonic_to_percussive']}; pitch changes per second: "
         f"{ov['pitch_changes_per_s']} (fewer = longer, held lines)",
         f"- Energy per 10 s (0–9): `{ov['energy_10s']}`", "",
         "## Structure (equal letters sound alike)", "",
         " · ".join(f"{s['part']} {s['from']:.0f}–{s['to']:.0f}" for s in parts), ""]
    if sung:
        z += ["## Sung (speech recognition, unreliable over music)", ""]
        z += [f"- {s['from']:.0f} s: {s['text']}" for s in sung]
        z.append("")
    if lyrics is not None and sung:
        v = lyrics_vs_sung(lyrics, sung)
        z += ["## Lyrics against what was sung", "", f"- Word order match: {v['match']}",
              "- Recognition often mishears over music. \"sounds alike\" is more likely a recognition error, "
              "\"different word\" more likely a real change. Listening decides."]
        z += [f"- changed ({'sounds alike' if sounds_alike(a, b) else 'different word'}): \"{a}\" → \"{b}\""
              for a, b in v["changed"][:30]]
        z += [f"- added: \"{d}\"" for d in v["added"][:30]]
        z += [f"- left out: \"{w}\"" for w in v["left_out"][:30]]
        z += [f"- sung more often than written: \"{k}\" ({got}× instead of {want}×)"
              for k, (want, got) in v["repeats"].items() if got > want]
        z.append("")
    groove = [p for p in places if p["kind"] == ANSWER and p.get("pulse")
              and p["pulse"]["expected"] >= 2 and p["pulse"]["audible"] >= 0.75 * p["pulse"]["expected"]]
    places = [p for p in places if p not in groove]
    z += ["## Places that stand out (timing)", ""]
    if groove:
        z.append(f"- {len(groove)} ordinary breaths of the voice over a running groove, not listed one by one: "
                 + ", ".join(f"{g['from']:.0f}" for g in groove) + " s")
    kinds = {}
    for p in places:
        kinds.setdefault(p["kind"], []).append(p)
    if kinds:
        z.append("By kind:")
        z += [f"- {k}: {len(v)}× (" + ", ".join(f"{x['from']:.0f}" for x in v) + " s)" for k, v in kinds.items()]
        z.append("")
    if not places:
        z.append("- none found (that does not mean everything runs through; listen)")
    for k, v in kinds.items():
        z += ["", f"### {k}", ""]
        for p in v:
            z += describe(p, db, sung)
    if edges_dir and places:
        listed = write_edges(y, places, edges_dir)
        z += ["", "## Edge clips (two-sided listening test)", "",
              f"In {edges_dir}: 1.5 s left and right of each edge. Numbers follow the places in time order (P01 = earliest)."]
        z += [f"- P{nr:02d} {edge} at {when:.2f} s" for nr, edge, when in listed]
    for mid in zooms:
        z += [""] + describe({"from": mid, "to": mid, "duration": 0.0, "kind": "zoom"}, db, sung)
    return "\n".join(z) + "\n", {"overview": ov, "structure": parts, "places": places}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--lyrics", help="lyrics as a text file (section marks in [brackets] are skipped)")
    ap.add_argument("--out", help="write the report here (otherwise to stdout)")
    ap.add_argument("--zoom", type=float, nargs="*", default=[], help="seconds to zoom into")
    ap.add_argument("--no-transcript", action="store_true", help="skip speech recognition (faster)")
    ap.add_argument("--no-separation", action="store_true", help="skip Demucs (rough, faster)")
    ap.add_argument("--stems-dir", help="keep the separated stems here (reused on the next run)")
    ap.add_argument("--edges", help="folder for edge clips (two-sided listening test of every cut edge)")
    ap.add_argument("--language", default="en")
    ap.add_argument("--model", default="small")
    a = ap.parse_args(argv)
    lyrics = Path(a.lyrics).read_text(encoding="utf-8") if a.lyrics else None
    md, _ = report(a.song, lyrics, a.zoom, not a.no_transcript, a.model, not a.no_separation, a.stems_dir,
                   a.edges, a.language)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
        print(f"Report: {a.out}")
    else:
        sys.stdout.write(md)


if __name__ == "__main__":
    main()
