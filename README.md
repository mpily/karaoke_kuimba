# Karaoke Kuimba

A local karaoke pipeline that prepares songs for sing-along playback and scores a contestant’s recording against the original vocal.

## What has been achieved

### 1. Audio download and stem separation
- Download audio from YouTube with **yt-dlp** (`kuimba/pipeline.py`).
- Split a track into **vocals** and **instrumental** stems with **Demucs** (`--two-stems=vocals`).
- Stems are stored per song in the library (`vocals.wav`, `instrumental.wav`).

### 2. Lyrics retrieval
- Fetch synced (LRC) or plain lyrics via the **LRCLIB** API (`kuimba/lyrics.py`).
- Manual `lyrics.txt` files are also used as ground truth for alignment and scoring.

### 3. Forced alignment (lyrics ↔ vocals)
- Align known lyrics to the isolated vocal stem with **torchaudio’s MMS forced-alignment** model (`kuimba/align.py`).
- Encoder inference is chunked with overlap (to fit long songs in memory), then emissions are stitched and aligned in **one global CTC/Viterbi DP pass**.
- Output is an enhanced **`.lrc`** with per-word timestamps (line tags + word tags).

### 4. Sing-along player
- Browser-based player (`kuimba/static/player.html`) served locally: pick a song from the library, highlights the current line and word in sync with playback.

### 5. Competitions
- Home page with two modes: free **Sing** and **Competition**.
- Singers sign up and pick up to 3 songs on their phones; the host runs the show from the laptop.
- Configurable rounds: **solo** (each singer sings one of their songs) and **shared song** ("pass the mic", 1v1v1…: the lines are dealt out in blocks, every phone records the whole song and each singer is scored only on their own lines; groups of up to 4). A round can be for everyone or the top N so far (e.g. a final for the top 2).
- Songs longer than 3 minutes are cut to a 3-minute section that ends on a line boundary, with fades.
- Smooth flow: round intros, "up next" cards with a countdown that starts the next song; the takes are kept while people sing and all scored together once the round's last song ends (so playback never competes with Demucs for the CPU), then results are revealed with points and standings, and finally a podium for the champion. Takes left unscored when the server stopped are picked up when it starts again.
- After scoring, each turn gets a **replay**: the singers' separated voices (only their own lines on shared songs) mixed over the instrumental.

### 6. Performance scoring
- Every phone take is scored automatically in the background (`kuimba/score.py`):
  1. Demucs removes the music the phone picked up from the laptop speakers;
  2. the recording is synced to the song by cross-correlating it with the instrumental (phones start recording with a second or more of latency);
  3. each lyric line is force-aligned in the singer's voice and in the original vocals;
  4. each line is scored on **words** (40%: were the lyrics clearly sung, relative to the original), **timing** (30%: word starts vs the original's) and **pitch** (30%: octave-free note accuracy plus melody shape).
- The total out of 100 shows on the stage and the phone, with feedback such as "0.3 s ahead of the beat" or "1 octave lower, 1 semitone flat".
- Backing vocals in parentheses don't count; lines where the original itself can't be aligned are left out (a sign the song's lyric timing needs fixing).
- Sanity checks on song 1: the original singer scores 100, music with nobody singing scores 0-1, and the original shifted 0.4 s late scores 84 (timing penalised).

---

## Tools and libraries

| Stage | Tool |
| --- | --- |
| Download | [yt-dlp](https://github.com/yt-dlp/yt-dlp), FFmpeg |
| Separation | [Demucs](https://github.com/facebookresearch/demucs) |
| Lyrics API | [lrclib](https://lrclib.net/) (`lrclibapi`) |
| Forced alignment | PyTorch, torchaudio (`MMS_FA` pipeline) |
| Scoring | Demucs, MMS forced alignment, librosa (pYIN pitch), NumPy, SciPy |
| Library | SQLite (Python stdlib) |
| Player | Plain HTML/CSS/JS served by Python's `http.server` |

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
pip install -r requirements.txt
```

Without an NVIDIA GPU, install the much smaller CPU build first: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`. Otherwise install a CUDA build of `torch` / `torchaudio` if you have a compatible NVIDIA GPU (see [pytorch.org](https://pytorch.org)).

---

## Project layout

```
karaoke/
├── kuimba/
│   ├── cli.py              # python -m kuimba <command>
│   ├── db.py               # SQLite song library
│   ├── pipeline.py         # download -> separate -> align (resumable)
│   ├── align.py            # chunked MMS encoder + one global forced-alignment pass
│   ├── lrc.py              # lyrics normalization + enhanced LRC output
│   ├── lyrics.py           # optional LRCLIB lookup
│   ├── server.py           # stage server + JSON API + phone listener + background worker
│   ├── competition.py      # sign-up, picks, rounds, clips, line splitting, points, replays
│   ├── session.py          # live stage <-> phone-mic link (Server-Sent Events)
│   ├── lan.py              # Wi-Fi IP, self-signed HTTPS cert, QR code
│   ├── export.py           # standalone HTML export
│   ├── score.py            # performance scoring
│   └── static/             # home.html, player.html (sing), compete.html (competition stage), mic.html (phone)
└── library/                # created on first use (git-ignored)
    ├── songs.db
    └── 0001/  original.mp3  instrumental.wav  vocals.wav  lyrics.txt  lyrics.lrc
```

### The song library

Each song row in `library/songs.db` stores: title, artist, language, YouTube URL,
duration, the three audio tracks (paths to **original** = music + words,
**instrumental** = music without words, **vocals** = words without music),
the plain lyrics, the timed lyrics (enhanced LRC with per-word timestamps),
and a processing status (`pending → downloading → separating → aligning → ready`, or `failed` with an error).

Set `KUIMBA_LIBRARY=/some/path` to keep the library somewhere else.

---

## Running locally

Install the requirements (see above) and FFmpeg, then from the repo root:

### Add a song

Give a YouTube link and a lyrics file (one sung line per line; lines like `[Chorus]` are skipped):

```bash
python -m kuimba add "https://www.youtube.com/watch?v=eOGKpXVSkDU" --lyrics hello.txt --language sw
```

This downloads the audio, separates vocals/instrumental with Demucs and aligns the
lyrics, storing everything in the library. Optional: `--title`, `--artist`,
`--cookies-from-browser firefox|chrome|none` (default `firefox`, or set
`KUIMBA_COOKIES_BROWSER`).

Need a starting point for the lyrics? `python -m kuimba lyrics "Hello" --artist Nyashinski > hello.txt`, then edit it to match what is actually sung.

### Manage the library

```bash
python -m kuimba list                     # all songs and their status
python -m kuimba show 1 [--lrc]           # details / timed lyrics
python -m kuimba retry 1                  # resume a failed song where it stopped
python -m kuimba set-lyrics 1 fixed.txt   # replace lyrics and re-align
python -m kuimba remove 1                 # delete song + audio
```

If alignment hits GPU out-of-memory, lower `CHUNK_SECONDS` in `kuimba/align.py`.

### Sing along

```bash
python -m kuimba serve --open
```

Opens the home page at http://localhost:8000; **Sing** (`/sing`) is the player: pick a ready song from the library,
switch between the instrumental and the original (with vocals) as backing, and
follow word-by-word highlighted lyrics (space = play/pause). Songs can also be
added from the **Add a song** tab; they are processed in the background, one at a time.

### Phones as microphones

`serve` also listens on **https://&lt;this computer's Wi-Fi IP&gt;:8443** for phones
(browsers only allow the microphone over HTTPS, so it uses a self-signed
certificate stored in `library/certs/`). On the stage, open **Singers** (or the mic
button in the bottom bar) to show a QR code. On the phone:

1. join the same Wi-Fi and scan the code;
2. the first time, accept the "connection not private" warning (Advanced → Proceed);
3. enter your name and allow the microphone.

Choose the singer on the stage, then pick a song: the phone starts recording,
then the music starts. Pause/resume on the stage pause the recording; when the song
ends (or you press **Finish**) the phone uploads the take. Recordings are stored in
`library/performances/<id>/` (as uploaded + `recording.wav`, plus `voice.wav` once
separated), with a timeline of when recording and playback started. Scoring starts
automatically and takes a few minutes on a CPU; the stage shows the result when ready.
Keep the backing track on **Instrumental** while recording: with the original vocals
playing, the phone also records the original singer.

The QR code carries a random join key that changes every time the server starts,
so only people who can see the stage can join. If a firewall is on, allow the port
for your local network once, e.g. `sudo ufw allow from 192.168.0.0/24 to any port 8443 proto tcp`.
Use `serve --no-mics` to keep everything on this computer only.

### Run a competition

On the home page choose **Competition** (or open http://localhost:8000/compete):

1. Name it and set the rounds (default: Solo battles, Pass the mic, and a final for the top 2), then **Open sign-up**.
2. Everyone scans the QR code, enters their name and taps **Sign me up**. Rounds can still be changed.
3. **Everyone's in: pick songs**: each singer picks up to 3 songs on their phone. Anyone who doesn't pick gets songs chosen for them.
4. **Start the battle**: each song gets an "up next" card with a 10-second countdown (Hold / Start now / Skip).
   Phones start recording by themselves, then the music starts. On shared songs each line shows whose turn it is, in that singer's colour.
5. After the last song of a round, the stage waits for the scores (each take takes a few minutes on a CPU; scoring runs while the next people sing), then reveals the round's ranking. Points per round: last place 1, then up by one, so the winner of a 4-singer round gets 4. A take with no score gets 0. Ties in the standings go to the higher total score.

Replays (`library/competitions/<id>/turn-<id>.mp3`) are listed under each round's results and on the final podium.

### Standalone page (no server)

```bash
python -m kuimba export          # all ready songs
python -m kuimba export 1 3      # chosen songs
```

Writes one self-contained HTML file to `library/exports/` with the player,
timed lyrics and audio (instrumental + original as MP3) built in. Double-click it to
open it in a browser; nothing else needs to run. Each song adds about 12 MB.
Adding songs still needs the pipeline (`add`), so the page has no add form.
Open a song directly with `karaoke.html#song=<id>`.

### Score a performance

Takes are scored automatically by the server. From the command line:

```bash
python -m kuimba performances          # takes and their scores
python -m kuimba score 1 --lines       # (re)score take 1, with a per-line breakdown
```

The first take on a song also analyses the song's original vocals once (about a
minute); that is cached as `library/<song>/vocals.analysis.npz`.

---

## Notes

- Lyrics are shown as written but aligned in a normalized form (lowercase, accents removed, letters and apostrophes only). Words with no letters (e.g. `2`) keep their place in the lyrics and borrow timing from their neighbours; writing numbers as words gives better timing.
- MMS forced alignment works best when the lyrics match what is actually sung, including repeats.
- Pitch matters less on rap-heavy songs: lines without a measurable melody are scored on words and timing only.
