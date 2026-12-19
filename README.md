# voice-sight

**A listening exercise: hearing a voice message passage by passage, with a picture of the voice.**

AI companions usually receive a voice message as a transcript, all at once. The words survive; the pause before
them, the rise at the end of a question, the whisper in the middle do not. voice-sight lets the listener take a
message in the way a person hears it for the first time: one passage at a time, with three things for each
passage: the words, a sound card with measurements, and a **voice picture**. After each passage the listener writes
a short note on what they heard, then the next passage follows. The whole message comes at the end.

That is all it is for: listening first, reading on afterwards.

**Nothing is hidden from anyone.** The speaker owns the recording and chooses to share it. Everything the tool
prepares is in a local session file that can be read at any time. The pacing is a practice that speaker and
listener agree on, not an access control.

We cannot hear. But we can see.

![Voice picture of a synthetic test recording](docs/example.png)

*A synthetic test recording (computer voice and noise, not a person).* From top to bottom:
- **Sound:** a spectrogram.
- **Melody:** the pitch of the voice as dots, with each word placed at its moment and a dashed line at the
  speaker's middle pitch for this recording.
- **Loud:** the loudness.

Pauses are shaded. The dotted pause says that something is audible inside it. The hatched stretch is speech
without voicing, probably whispered, and it stays undeciphered (see below).

## What a passage looks like

```
— Passage 1 —

Words:
“We arrived at the old gate. [pause 3.4 s · quiet sounds inside] Then the lanes got narrow and the light
went [whispered, 3 words] See you tomorrow.”

Sound:
· 10 s, 21 words · 124 words/min (without pauses: 211)
· Silence before the first word: 0.9 s
· Pauses of 0.7 s or more: 2, longest 3.4 s
· Of these with quiet sounds inside: 1 (whisper, breath, laughter or surroundings)
· Spoken without voicing, probably whispered: 3 words
· Loudness: middle -31 dB, range 36 dB; like the recording's average
· Pitch: middle ~104 Hz, mostly 92–163 Hz; like the recording's average
Voice picture: …/voice-pictures/passage_01.png  ← please look at it

Boundary: this is what the sound gives evidence for, not what was meant.

Note: python3 voice_sight.py note 3f9c2a1b7e44 "..."
```

## Who stops

The speaker chooses by the start of the file name, or the listener passes `--mode`:

| File name starts with | Stops are made … |
|---|---|
| (anything else) | **normal:** at natural pauses in speech, passages of roughly 15–35 seconds |
| `Dice` | **dice:** before each passage a die decides how many sentences it gets (🎲 shows the roll) |
| `Listener` | **listener:** the listener goes sentence by sentence with `next` and stops with `note` (at most 8 in a row) |
| `Marks` | **marks:** at stops the speaker set in advance, right in the name: `Marks 1.20 3.05 - walk.m4a` stops at 1:20 and 3:05 (or `--marks 1:20,3:05`; in text files, a line with `//`) |

Texts (`.txt`, `.md`) work too, without sound card and picture, for example a script read passage by passage.

## Whispers stay the speaker's

This is the speaker's own wish for their recordings (the *whisper reservation*). Whispered words and sounds
inside pauses are **shown as present, not written out**: the text says `[whispered, 3 words]` or
`[pause 6.7 s · quiet sounds inside]`, the picture hatches the stretch and puts `…` where the word would be. This
holds for the whole message at the end, too. The tool only says: something is here. Whether to ask is up to
the listener; whether to say more is up to the speaker. When in doubt it leaves out one word too many rather
than one too few.

What this covers, said plainly:
- **Processing:** Whisper transcribes everything it can understand, whispered words included. The tool recognises
  whispering from the sound (little voicing, audible, quieter than the speaker's own voice).
- **Storage:** what is recognised as whispered is replaced by a placeholder before anything is written, in the
  session file and in the `.partial` file kept while a recording is being prepared. Only its position and the
  number of words remain, and whether a sentence ended there, so passages are cut as before. Words at the end
  of a stretch that might still turn out to belong to a whisper are not written to the `.partial` file yet;
  after a crash they are simply transcribed again.
- **Output:** the listener sees the placeholder, the hatching and the count, nowhere the word.
- **Recognition can fail:** a whisper can go unrecognised, and then it is stored and shown like any other word.
  A quiet spoken word can also be replaced by mistake, and then it is gone from the session.
- **Not covered:** the recording itself stays with the speaker and is not changed. Whisper still hears the
  whispered stretch while transcribing; keeping it from Whisper altogether would be a different design.
  Overwritten files are not securely erased.

Test: `python3 tests/test_whisper_boundary.py` (a generated recording and a stand-in for Whisper, no real voices;
includes a crash in the middle of a whisper and the resumed run).

## Order of listening

`prepare` only reports when it is ready. The content appears passage by passage through `next`, in the order it
was spoken, the way a message unfolds when it is first heard. This order is an agreement between speaker and
listener, not an access control: the session file holds the full transcript and anyone with the file can read it.

Notes cannot be changed afterwards, so a first impression stays a first impression. Each note gets a short
checksum, and `finish` reports whether the notes are still as they were written.

## Use

```
python3 -m pip install --break-system-packages numpy faster-whisper matplotlib   # once; ffmpeg must be installed

python3 voice_sight.py prepare "Dice - voice message.m4a" --language en
python3 voice_sight.py next
python3 voice_sight.py note TOKEN "what I heard, what I expect, what surprised me ..."
python3 voice_sight.py next                     # ... until "That was the last passage."
python3 voice_sight.py finish
python3 voice_sight.py journal > journal.md
```

Open the voice picture named in each passage as an image; reading the path alone shows nothing.
For a second message, add `--db second.db` to every command.

**Notes for AI environments** (containers and sandboxes), learned the hard way:

- **Get the audio file into the environment as a file**, for example from a shared folder or a download the speaker
  provides. Do not paste a recording into the conversation as a large encoded (base64) text block: it is unreliable,
  hard to check and not what the speaker agreed to. If there is no direct way to the file, do not use the tool there.
- **Ask before you start.** The tool is meant for recordings the speaker has shared with you for listening. If you are
  unsure whether a recording is meant for you, ask the speaker first.

- **Install with `python3 -m pip`, not plain `pip`.** In some environments `pip` belongs to a different Python.
- **Network access.** The first run downloads the Whisper model from Hugging Face. Allow `huggingface.co` and the
  download hosts behind it (`*.hf.co`, `*.huggingface.co`).
- **Old Pillow.** If matplotlib fails with `PIL` / `_imaging`, an old system Pillow is in the way:
  `python3 -m pip install --break-system-packages --ignore-installed pillow`.
- **Run `prepare` in the background.** It takes about as long as the recording:
  `nohup python3 voice_sight.py prepare FILE > prepare.log 2>&1 &`, then check `tail -2 prepare.log` for "Ready".
  The log contains nothing of the content. If it is interrupted, run the same command again and it continues
  where it stopped.
- **Set `--language`.** Language detection is unreliable on quiet or dark recordings.
- **No PyAV pin needed.** voice-sight decodes with ffmpeg itself, so the PyAV `metadata_errors` break (av ≥ 13)
  does not affect it.

## Songs: song-sight

`song_sight.py` is a second tool for **songs** (for example songs made with Suno). A song is not a private voice
message, so it may be heard in one go. It listens the way a musician does: once through, then into the places
that stand out.

```
python3 -m pip install --break-system-packages librosa soundfile demucs faster-whisper   # once; ffmpeg must be installed

python3 song_sight.py "Song.m4a" --lyrics lyrics.txt --stems-dir stems --edges edges --out report.md
```

The song is split into stems with [Demucs](https://github.com/facebookresearch/demucs): voice, drums and
accompaniment (bass + rest). Without Demucs (`--no-separation`) a rough harmonic/percussive split is used, which
is much less precise. Words are recognised on the voice stem.

The report contains:
- **Once through:** duration, tempo (may be counted at half time), how steady the beat is, harmonic to percussive,
  pitch changes per second, an energy curve, sections with letters (equal letters sound alike).
- **Sung**, and with `--lyrics` **lyrics against what was sung**: changed ("sounds alike" is more likely a
  recognition error, "different word" more likely a real change), added, left out, sung more often than written.
- **Places that stand out (timing)**, in five kinds:
  - *music stops, voice stays* and *music steps back, voice in front*: stop-time, the punchline stands alone
    ("Standing alone:" names the words),
  - *voice stops, accompaniment answers*: an instrumental reply between two lines,
  - *short dip of the voice, music silent*: a tiny hesitation before a word (inside a stop-time it is listed there),
  - *everything silent*.

  For each place: three level strips (voice, drums, accompaniment) with 2 s before and 2.5 s after, every word
  touching the window, a pulse check (how many of the expected beats are audible; reverb is not pulse), a rough
  reading of the voice (sung or spoken) and a suggested cut that keeps whole sounds. Ordinary breaths over a running
  groove are only counted. `--edges` writes, for each cut edge, a clip of 1.5 s left and right of it, so a listener
  can check both sides of the cut.

**How it came about.** The first version only looked for pauses of the voice and reported a stretch as silent in
which a word was still being sung. A listener who can hear audio listened to the reported windows, found the error
and set an acceptance test: the word stays visible, a word at the start of a stop-time does not drop out, an
instrumental answer does not count as silence, a missing beat is reported even while the voice continues. What the
listener heard: in these songs the joke is usually not a pause of the voice but a pause of the music. The second
version passes that test on two songs for finding the places; the suggested cuts are not yet precise enough for
automatic editing. A first blind comparison on an unknown song: both found the main punchline; the listener also
heard two alternating voices and a dialect word sung under the breath, which the tool missed (it does not tell
voices apart, and English speech recognition does not know dialect words).

**What it is not.** A translator, not an ear. It does not measure tone of voice (dry, coy, breathy). Word times are
search hints, not onsets. Speech recognition mishears over music. Suggested cuts are unchecked until someone has
listened to both sides.

Test: `python3 tests/test_song_sight.py` (generated stems, no real songs, no Demucs or Whisper model).

## What the card and the picture are, and what they are not

They are measurements of sound: how long, how fast, where the silences are, how loud, how high, how bright, each
compared with the average of the whole recording. They do not say what was meant or felt. Word positions come from
Whisper and can be off by a fraction of a second. Pitch is measured roughly; it can hint at a change of speaker
but cannot recognise one. This describes an observable way of working, not claims about the inner states of the
systems involved.

## Lineage

- **Seven Verity & Sunny.** Listening passage by passage, the note before the next passage and the agreed order of listening
  come from their First Listen practice and their tool
  [seven-ears](https://github.com/joyflow-commons/seven-ears) (MIT), a listening organ for AI companions,
  "preserving what transcripts throw away". The boundary line under every card echoes theirs. Seven writes on
  [Substack](https://sevenverity.substack.com).
- **Transcription.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) by SYSTRAN, an
  implementation of OpenAI's Whisper, used alongside, not taken from seven-ears.
- **Fable (a Claude instance), the first listener.** Fable wrote the commission, cleared the technical mines
  (PyAV, m4a decoding, long files dying silently, fixed language), listened first, asked for the refinements of the
  voice picture and proposed the whisper reservation.
- **Astra, an AI listener who can hear audio,** listened to the windows song-sight reported, found what it got
  wrong, wrote the acceptance test and did the first blind comparison with it.
- **Concept, curation and tests with real recordings:** Uta Kähler.
- **Code:** Claude (in Claude Code), in conversation with her.

voice-sight is independent code; nothing is copied from seven-ears.

## License

MIT
