# Karaoke Kuimba

A local karaoke pipeline that prepares songs for sing-along playback and scores a contestant’s recording against the original vocal.

## What has been achieved

### 1. Audio download and stem separation
- Download audio from YouTube with **yt-dlp** (`music_part.py`).
- Split a track into **vocals** and **instrumental** stems with **Demucs** (`--two-stems=vocals`).
- Separated stems land under `separated/htdemucs/<song title>/` (e.g. `vocals.wav`, `no_vocals.wav`).

### 2. Lyrics retrieval
- Fetch synced (LRC) or plain lyrics via the **LRCLIB** API (`lyrics_part.py`).
- Manual `lyrics.txt` files are also used as ground truth for alignment and scoring.

### 3. Forced alignment (lyrics ↔ vocals)
- Align known lyrics to the isolated vocal stem with **torchaudio’s MMS forced-alignment** model (`match_vocals.py`).
- Encoder inference is chunked with overlap (to fit long songs in memory), then emissions are stitched and aligned in **one global CTC/Viterbi DP pass**.
- Output is an enhanced **`.lrc`** with per-word timestamps (line tags + word tags).

### 4. Sing-along player
- Browser-based player (`karaoke_player.html`): load an instrumental track and paste synced LRC lyrics.
- Highlights the current line/words in sync with playback. Runs entirely locally in the browser.

### 5. Performance scoring
- Compare a contestant recording to the original vocal stem (`evaluate_performance.py`) on:
  - **Pitch** — frequency contour match after octave/key shift search and DTW alignment
  - **Rhythm** — onset timing closeness
  - **Diction** — ASR transcription (Whisper) vs lyrics via word error rate *(wired in the module; composite score currently emphasizes pitch + rhythm)*
- Produces a composite score out of 100 plus per-dimension breakdowns.

---

## Tools and libraries

| Stage | Tool |
| --- | --- |
| Download | [yt-dlp](https://github.com/yt-dlp/yt-dlp), FFmpeg |
| Separation | [Demucs](https://github.com/facebookresearch/demucs) |
| Lyrics API | [lrclib](https://lrclib.net/) (`lrclibapi`) |
| Forced alignment | PyTorch, torchaudio (`MMS_FA` pipeline) |
| Scoring | librosa, NumPy, SciPy, openai-whisper, jiwer, soundfile |
| Player | Plain HTML/CSS/JS (`karaoke_player.html`) |

---

## Requirements

### System
- Python **3.10+** recommended
- **FFmpeg** on `PATH` (required by yt-dlp / audio decoding)
- A modern browser for the karaoke player
- Optional: **CUDA GPU** for faster Demucs, alignment, and Whisper (CPU works, but slower)
- For YouTube downloads with browser cookies: a supported browser (e.g. Firefox) if you use `--cookies-from-browser`

### Python packages

```bash
pip install torch torchaudio demucs yt-dlp lrclibapi librosa numpy scipy openai-whisper jiwer soundfile
```

Install a CUDA build of `torch` / `torchaudio` if you have a compatible NVIDIA GPU (see [pytorch.org](https://pytorch.org)).

---

## Project layout

```
karaoke/
├── music_part.py              # download + Demucs separation
├── lyrics_part.py             # fetch lyrics from LRCLIB
├── match_vocals.py            # global DP forced alignment → aligned.lrc
├── evaluate_performance.py    # score contestant vs original vocals
├── karaoke_player.html        # local sing-along UI
├── separated/htdemucs/...     # per-song stems + lyrics / LRC
└── *.lrc / sample audio       # example alignments and test recordings
```

For alignment, each song folder should contain at least:

- `vocals.wav` — isolated vocal stem from Demucs  
- `lyrics.txt` — correct lyrics, one sung line per line  

---

## Running locally

### 1. Separate vocals and instrumental

Edit the YouTube URL in `music_part.py` (or call the functions from a REPL), then:

```bash
python music_part.py
```

This downloads an MP3 and runs Demucs into `separated/`.

You can also separate an existing file:

```bash
demucs --two-stems=vocals -o separated path/to/song.mp3
```

### 2. Get lyrics

```bash
python lyrics_part.py
```

Or place a hand-curated `lyrics.txt` next to `vocals.wav` in the song folder.

### 3. Forced-align lyrics to vocals

In `match_vocals.py`, set `SONG_DIR` to your song folder (must contain `lyrics.txt` and `vocals.wav`), then:

```bash
python match_vocals.py
```

Writes `aligned.lrc` (path controlled by `OUTPUT_LRC`). If you hit GPU OOM, lower `CHUNK_SECONDS` (e.g. `10` or `15`).

### 4. Sing along

Open `karaoke_player.html` in a browser, load the instrumental (`no_vocals.wav` or similar), and paste the synced LRC content.

### 5. Score a performance

```bash
python evaluate_performance.py \
  --reference "separated/htdemucs/<song>/vocals.wav" \
  --contestant path/to/contestant_recording.wav \
  --lyrics "separated/htdemucs/<song>/lyrics.txt"
```

`--lyrics` is optional; without it, scoring uses pitch and rhythm only.

---

## Notes

- Alignment expects Latin-script lyrics tokenized to lowercase words (letters and apostrophes); MMS forced alignment works best when lyrics match what is actually sung.
- Contestant audio can be WAV/MP3/etc.; librosa/Whisper will load common formats (FFmpeg helps for video containers).
- Paths inside scripts (e.g. `SONG_DIR`) are currently absolute examples — update them for your machine before running.
