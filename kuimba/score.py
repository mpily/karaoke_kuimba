"""Score a karaoke performance against the song's original vocals.

1. voice   Demucs splits the phone recording, removing the music the phone
           picked up from the laptop speakers (cached as voice.wav).
2. sync    Finds where the song sits in the recording by cross-correlating
           onset envelopes: the recording against the instrumental the laptop
           played (the phone hears it), else the singer against the original
           vocals (headphones), else the event timeline. Phones start
           recording with a second or more of unpredictable latency, so the
           timeline alone is not good enough.
3. lines   Each lyric line is force-aligned (MMS) inside a window around its
           reference time, both in the singer's voice and in the original
           vocals, which gives per-word start times and confidences.
4. score   Per line, weighted by its number of words:
             words   how clearly the lyrics were sung, relative to how clearly
                     the aligner hears them in the original;
             timing  word starts against the original's;
             pitch   octave-free note accuracy plus melody shape.
           Words in parentheses are backing vocals and do not count; lines
           the aligner cannot find in the original itself are left out
           (usually a sign that the song's lyric timing needs fixing).

score_voice() is the core and takes the singer's voice already on the song's
timeline, an optional set of line indices (the singer's part in a shared song)
and an optional time range (a clipped round).
"""

import json

import numpy as np

from . import db, pipeline
from .lrc import normalize_word, parse_enhanced_lrc

SR = 16000            # analysis sample rate (= the aligner's)
ENV_HOP = 160         # 10 ms onset-envelope frames for syncing
PITCH_HOP = 320       # 20 ms pitch frames

WEIGHTS = {"words": 0.4, "timing": 0.3, "pitch": 0.3}

LINE_PAD = 1.0        # seconds searched around a line's reference time
CONF_FLOOR = 0.1      # aligner confidence on music/noise with nobody singing
REF_MIN = 0.2         # below this the original itself is unclear: line unscored
FULL_MARKS = 0.8      # reaching 80% of the original's confidence = all the words
SUNG = 0.3            # words score below this: the line counts as not sung
WORD_CONF = 0.3       # words used for timing and pitch must be at least this clear
TIMING = (0.15, 0.75)         # seconds off: full marks .. none
PITCH_ABS = (50, 300)         # cents off (octave-free): full marks .. none
PITCH_SHAPE = (50, 250)       # mean melody-shape error in cents: full marks .. none
SYNC_MIN_QUALITY = 3.5        # correlation peak / median: below this the match is a guess
SYNC_SEARCH = (-1.0, 6.0)     # seconds around the timeline's estimate
# Demucs for phone takes: less chunk overlap is ~20% faster, and no random
# shift makes it deterministic (the same take always gets the same score);
# neither moves scores beyond Demucs's own run-to-run noise (~1 point).
DEMUCS_ARGS = ("--overlap", "0.1", "--shifts", "0")


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def _load(path):
    import librosa

    return librosa.load(str(path), sr=SR, mono=True)[0]


def _ramp(x, good, bad):
    """1 at or below good, 0 at or above bad, linear between."""
    return float(np.clip((bad - x) / (bad - good), 0.0, 1.0))


def _fold(cents):
    """Pitch difference ignoring octaves, in [-600, 600) cents."""
    return (np.asarray(cents) + 600) % 1200 - 600


def _pitch(y):
    import librosa

    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR, hop_length=PITCH_HOP, frame_length=1280)
    return np.where(voiced, f0, np.nan).astype(np.float32)


def _median_cents(f0, start, end):
    x = f0[int(start * SR / PITCH_HOP): int(end * SR / PITCH_HOP) + 1]
    x = x[~np.isnan(x)]
    return float(1200 * np.log2(np.median(x) / 440.0)) if len(x) >= 3 else None


def _onset_env(y):
    import librosa

    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=ENV_HOP)
    return (e - e.mean()) / (e.std() + 1e-9)


def find_lag(recording, reference, lo, hi):
    """Seconds into `recording` at which `reference` starts, searched in
    [lo, hi]. Returns (lag, quality); quality is the correlation peak over its
    median, around 1-2 when there is no real match."""
    from scipy.signal import correlate

    er, ef = _onset_env(recording), _onset_env(reference)
    c = correlate(er, ef, mode="full", method="fft")
    lags = np.arange(-len(ef) + 1, len(er))
    fps = SR / ENV_HOP
    m = (lags >= lo * fps) & (lags <= hi * fps)
    if m.sum() < 10:
        return None, 0.0
    c, lags = c[m], lags[m]
    k = int(np.argmax(c))
    return float(lags[k] / fps), float(c[k] / (np.median(np.abs(c)) + 1e-9))


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------
def played_range(timeline, duration=None):
    """From the performance timeline: (pos0, end_pos, coarse_lag, track).
    pos0 is the song position the music started at, end_pos where it ended,
    coarse_lag the recording time at pos0 by the server's clock."""
    rec = next((e for e in timeline if e["event"] == "mic:recording"), None)
    play = next((e for e in timeline if e["event"] == "stage:playing"), None)
    end = next((e for e in reversed(timeline) if e["event"] in ("stage:ended", "stage:stopped")), None)
    pos0 = float((play or {}).get("position") or 0.0)
    end_pos = (end or {}).get("position")
    end_pos = float(end_pos) if end_pos is not None else duration
    coarse = None
    if rec and play and rec.get("t") is not None and play.get("t") is not None:
        coarse = play["t"] - rec["t"]
    return pos0, end_pos, coarse, (play or {}).get("track")


def on_song_timeline(voice, lag, pos0, n):
    """Place the recorded voice on the song's timeline (n samples long):
    song position p is heard at recording time lag + (p - pos0)."""
    out = np.zeros(n, dtype=np.float32)
    shift = int(round((lag - pos0) * SR))  # recording sample = song sample + shift
    a, b = max(0, -shift), min(n, len(voice) - shift)
    if b > a:
        out[a:b] = voice[a + shift: b + shift]
    return out


# ---------------------------------------------------------------------------
# Reference (original vocals): computed once per song, cached next to them
# ---------------------------------------------------------------------------
def reference_analysis(song, log=print):
    """(emission, frame_rate, f0) of the song's original vocals."""
    import torch

    from . import align

    vocals = pipeline.abs_path(song["vocals_path"])
    cache = vocals.with_name("vocals.analysis.npz")
    st = vocals.stat()
    stamp = f"{st.st_size}-{st.st_mtime_ns}"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["stamp"]) == stamp:
                return torch.from_numpy(z["emission"]), float(z["frame_rate"]), z["f0"]
    log(f"analysing the original vocals of '{song['title']}' (once per song)")
    y = _load(vocals)
    emission, frame_rate = align.stitched_emission(y)
    f0 = _pitch(y)
    tmp = cache.with_name("vocals.analysis.tmp.npz")
    np.savez(tmp, emission=emission.numpy(), frame_rate=frame_rate, f0=f0, stamp=np.array(stamp))
    tmp.replace(cache)
    return emission, frame_rate, f0


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _line_words(line):
    """[(display, normalized, is_backing)] for the alignable words of a line."""
    out, depth = [], 0
    for w in line:
        text = w["word"]
        backing = depth > 0 or text.startswith("(")
        depth = max(0, depth + text.count("(") - text.count(")"))
        norm = normalize_word(text)
        if norm:
            out.append((text, norm, backing))
    return out


def _describe_offset(cents):
    if cents is None:
        return None
    octaves = int(round(cents / 1200))
    rest = int(round((cents - octaves * 1200) / 100))
    parts = []
    if octaves:
        parts.append(f"{abs(octaves)} octave{'s' if abs(octaves) > 1 else ''} {'higher' if octaves > 0 else 'lower'}")
    if rest:
        parts.append(f"{abs(rest)} semitone{'s' if abs(rest) > 1 else ''} {'sharp' if rest > 0 else 'flat'}")
    return ", ".join(parts) or "in tune with the original"


def score_voice(song, voice, reference, lines=None, start=None, end=None, log=print):
    """Score `voice` (mono, SR, on the song's timeline) against the song.
    lines: indices of the lyric lines this singer is responsible for (None = all).
    start/end: only lines inside this song-time range count."""
    from . import align

    import torch

    ref_em, frame_rate, ref_f0 = reference
    todo = []
    for idx, line in enumerate(parse_enhanced_lrc(song["timed_lyrics"] or "")):
        if lines is not None and idx not in lines:
            continue
        ls, le = line[0]["start"], line[-1]["end"]
        if (start is not None and ls < start - 0.05) or (end is not None and le > end + 0.05):
            continue
        todo.append((idx, line, ls, le))

    # The singer is only analysed where the scored lines are (plus the search
    # padding), not over the whole song: songs can be far longer than the clip
    # that was sung, and a shared song's singer only has some of the lines.
    # Outside that span the emission and pitch are filler that is never read.
    cont_em = torch.zeros_like(ref_em)
    cont_f0 = np.full(int(len(voice) / PITCH_HOP) + 1, np.nan, dtype=np.float32)
    if todo:
        # start on the encoder's chunk grid, so the singer is heard exactly as
        # in a whole-song pass (other chunk boundaries shift scores slightly)
        grid = int((align.CHUNK_SECONDS - align.OVERLAP_SECONDS) * SR)
        s0 = max(0, int((min(t[2] for t in todo) - LINE_PAD - 0.5) * SR) // grid * grid)
        need = int((max(t[3] for t in todo) + LINE_PAD + 0.5) * SR)
        chunk = int(align.CHUNK_SECONDS * SR)
        s1 = min(len(voice), s0 + max(0, -(-(need - s0 - chunk) // grid)) * grid + chunk)  # whole chunks
        segment = voice[s0:s1]
        log(f"listening to the singer's words ({(s1 - s0) / SR:.0f} s)")
        em, _ = align.stitched_emission(segment)
        k0 = int(round(s0 / SR * frame_rate))
        k1 = min(cont_em.shape[0], k0 + em.shape[0])
        cont_em[k0:k1] = em[: k1 - k0]
        log("tracking the singer's pitch")
        f0 = _pitch(segment)
        p0 = s0 // PITCH_HOP
        cont_f0[p0: p0 + len(f0)] = f0[: len(cont_f0) - p0]

    results, timing_offsets, pitch_offsets = [], [], []
    for idx, line, ls, le in todo:
        entry = {"index": idx, "start": round(ls, 2), "end": round(le, 2),
                 "text": " ".join(w["word"] for w in line), "scored": False}
        results.append(entry)
        words = _line_words(line)
        if not words:
            entry["reason"] = "nothing to sing"
            continue
        norms = [n for _, n, _ in words]
        ref = align.align_words(ref_em, frame_rate, norms, ls - LINE_PAD, le + LINE_PAD)
        sung = align.align_words(cont_em, frame_rate, norms, ls - LINE_PAD, le + LINE_PAD)
        if ref is None or sung is None:
            entry["reason"] = "line too short to align"
            continue
        lead = [i for i, (_, _, backing) in enumerate(words) if not backing] or list(range(len(words)))
        ref_conf = float(np.mean([ref[i][2] for i in lead]))
        sung_conf = float(np.mean([sung[i][2] for i in lead]))
        if ref_conf < REF_MIN:
            entry["reason"] = "original unclear here"
            continue

        w = float(np.clip((sung_conf - CONF_FLOOR) / max(FULL_MARKS * ref_conf - CONF_FLOOR, 0.1), 0, 1))
        clear = [i for i in lead if ref[i][2] >= WORD_CONF and sung[i][2] >= WORD_CONF]
        if w < SUNG:
            t, p = 0.0, 0.0
        else:
            diffs = [sung[i][0] - ref[i][0] for i in clear]
            timing_offsets += diffs
            t = float(np.mean([_ramp(abs(d), *TIMING) for d in diffs])) if diffs else w
            pairs = []
            for i in clear:
                rc = _median_cents(ref_f0, ref[i][0], ref[i][1])
                cc = _median_cents(cont_f0, sung[i][0], sung[i][1])
                if rc is not None and cc is not None:
                    pairs.append((rc, cc))
            if pairs:
                r_c, c_c = np.array(pairs).T
                pitch_offsets += list(c_c - r_c)
                p = float(np.mean([_ramp(abs(x), *PITCH_ABS) for x in _fold(c_c - r_c)]))
                if len(pairs) >= 3:
                    shape_err = float(np.mean(np.abs((r_c - np.median(r_c)) - (c_c - np.median(c_c)))))
                    p = (p + _ramp(shape_err, *PITCH_SHAPE)) / 2
            else:
                p = None  # spoken or unpitched: pitch doesn't count for this line

        parts = {"words": w, "timing": t, "pitch": p}
        weights = {k: v for k, v in WEIGHTS.items() if parts[k] is not None}
        line_score = sum(parts[k] * weights[k] for k in weights) / sum(weights.values())
        entry.update(scored=True, weight=len(lead), score=round(100 * line_score, 1),
                     **{k: (None if v is None else round(100 * v, 1)) for k, v in parts.items()})

    scored = [e for e in results if e["scored"]]

    def avg(key):
        items = [(e[key], e["weight"]) for e in scored if e[key] is not None]
        total = sum(wt for _, wt in items)
        return round(sum(v * wt for v, wt in items) / total, 1) if total else None

    pitch_offset = float(np.median(pitch_offsets)) if pitch_offsets else None
    return {
        "total": avg("score") or 0.0,
        "words": avg("words"),
        "timing": avg("timing"),
        "pitch": avg("pitch"),
        "weights": WEIGHTS,
        "lines_scored": len(scored),
        "lines_total": len(results),
        "timing_bias_s": round(float(np.median(timing_offsets)), 2) if timing_offsets else None,
        "pitch_offset_cents": round(pitch_offset) if pitch_offset is not None else None,
        "pitch_offset": _describe_offset(pitch_offset),
        "lines": results,
    }


def separate_voice(perf_dir, wav, log=print):
    """Demucs the recording into perf_dir/voice.wav (cached)."""
    voice = perf_dir / "voice.wav"
    if not voice.exists():
        log("separating the singer from the music (slow on CPU)")
        vocals, instrumental = pipeline.separate(wav, perf_dir, DEMUCS_ARGS)
        instrumental.unlink(missing_ok=True)
        vocals.replace(voice)
    return voice


def score_performance(perf_id, lines=None, log=print):
    """Score a submitted performance and store the result. Returns the score dict.
    lines defaults to the performance's own part (all lines unless it was a shared song)."""
    perf = db.get_performance(perf_id)
    if perf is None:
        raise KeyError(f"no performance with id {perf_id}")
    if lines is None and perf["lines"]:
        lines = set(json.loads(perf["lines"]))
    song = db.get_song(perf["song_id"])
    if not perf["wav_path"] or not pipeline.abs_path(perf["wav_path"]).exists():
        raise ValueError(f"performance {perf_id} has no recording")
    if not song["timed_lyrics"] or not song["vocals_path"]:
        raise ValueError(f"song {song['id']} is not ready")

    before = perf["status"]
    db.update_performance(perf_id, status="scoring", error=None)
    try:
        wav = pipeline.abs_path(perf["wav_path"])
        voice_path = separate_voice(wav.parent, wav, log)
        timeline = json.loads(perf["timeline"] or "[]")
        pos0, end_pos, coarse, track = played_range(timeline, song["duration"])

        log("syncing the recording with the song")
        recording, voice = _load(wav), _load(voice_path)
        instrumental = _load(pipeline.abs_path(song["instrumental_path"]))
        ref_vocals = _load(pipeline.abs_path(song["vocals_path"]))
        stop = int((end_pos if end_pos is not None else len(instrumental) / SR) * SR)
        base = coarse if coarse is not None else 0.0
        lo, hi = base + SYNC_SEARCH[0], base + SYNC_SEARCH[1]
        warnings, sync = [], None
        for method, rec, ref in (("music", recording, instrumental), ("voice", voice, ref_vocals)):
            lag, quality = find_lag(rec, ref[int(pos0 * SR): stop], lo, hi)
            if lag is not None and quality >= SYNC_MIN_QUALITY:
                sync = {"method": method, "lag_s": round(lag, 3), "quality": round(quality, 1)}
                break
        if sync is None:
            sync = {"method": "timeline", "lag_s": round(base, 3), "quality": None}
            warnings.append("could not hear the song in the recording; timing may be off")
        if track == "original":
            warnings.append("the track with the original vocals was playing, so the score includes the original singer")

        reference = reference_analysis(song, log)
        on_song = on_song_timeline(voice, sync["lag_s"], pos0, len(ref_vocals))
        result = score_voice(song, on_song, reference, lines=lines, start=pos0, end=end_pos, log=log)
        result.update(sync=sync, played=[round(pos0, 2), None if end_pos is None else round(end_pos, 2)],
                      warnings=warnings)
        db.update_performance(perf_id, status="scored", score=json.dumps(result), error=None)
        log(f"performance {perf_id}: {result['total']} / 100")
        return result
    except Exception as e:
        db.update_performance(perf_id, status=before if before != "scoring" else "submitted",
                              error=f"scoring: {e}")
        raise
