"""
Whole-song forced alignment using a single global CTC/Viterbi DP pass.

Key idea: the alignment step itself (torchaudio's forced_align) is ALREADY
dynamic programming — given an emission matrix and a target sequence, it
finds the globally optimal frame-to-token assignment via DP. It never needed
pre-guessed segment boundaries or per-segment word counts.

The only real constraint was memory: the wav2vec2/MMS ENCODER can't process
a multi-minute song in one shot (self-attention memory scales with the
square of sequence length). So instead of chunking the *problem* (silence
detection -> guess word counts per chunk -> beam search), we chunk only the
*encoder inference* with overlap, stitch the resulting emissions into one
continuous sequence, and then run ONE global DP alignment over the whole
thing against the whole known lyric text. No silence detection, no LRC
timestamps, no word-count guessing required.

Usage:
    python align_global_dp.py

Expects a folder containing:
    lyrics.txt   - correct lyrics, one sung line per text line
    vocals.wav   - isolated vocal stem (e.g. from Demucs)

Outputs:
    aligned.lrc  - enhanced LRC with per-word timestamps
"""

import os
import re
import warnings

import torch
import torchaudio
from torchaudio.pipelines import MMS_FA as bundle

warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
SONG_DIR = "/home/mpily/karaoke/separated/htdemucs/Nyashinski - Hello (Official Music Video)"
OUTPUT_LRC = "aligned.lrc"

CHUNK_SECONDS = 20.0     # encoder inference chunk size — lower this if you
                          # still hit CUDA OOM on your GPU (try 10 or 15)
OVERLAP_SECONDS = 2.0     # overlap between chunks, trimmed away when stitching
                          # so boundary/edge effects in self-attention don't
                          # corrupt the frames that get kept

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = bundle.get_model().to(device)
tokenizer = bundle.get_tokenizer()
aligner = bundle.get_aligner()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_song_data(base_dir):
    base_dir = os.path.expanduser(base_dir)
    lyrics_path = os.path.join(base_dir, "lyrics.txt")
    vocals_path = os.path.join(base_dir, "vocals.wav")

    with open(lyrics_path, "r", encoding="utf-8") as f:
        raw_lines = [l.strip() for l in f.read().split("\n") if l.strip()]

    lines = [re.findall(r"[a-z']+", l.lower()) for l in raw_lines]
    lines = [l for l in lines if l]
    return {"lines": lines, "vocals_path": vocals_path}


# ---------------------------------------------------------------------------
# Chunked encoder inference, stitched into one continuous emission sequence
# ---------------------------------------------------------------------------
def get_stitched_emission(vocals_path):
    waveform, sr = torchaudio.load(vocals_path)
    waveform = waveform.mean(dim=0, keepdim=True)  # stereo -> mono
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)
    sr = bundle.sample_rate
    total_samples = waveform.shape[1]

    chunk_samples = int(CHUNK_SECONDS * sr)
    overlap_samples = int(OVERLAP_SECONDS * sr)
    step_samples = chunk_samples - overlap_samples

    emissions = []
    frame_rate = None  # frames per second — constant regardless of chunking,
                        # since it's fixed by the model's conv stride

    pos = 0
    chunk_idx = 0
    while pos < total_samples:
        chunk = waveform[:, pos: pos + chunk_samples].to(device)
        if chunk.shape[1] < sr * 0.1:  # skip a trailing sliver too short to process
            break

        with torch.inference_mode():
            emission, _ = model(chunk)
        emission = emission[0].cpu()  # (frames, vocab) — move off GPU immediately

        if frame_rate is None:
            frame_rate = emission.shape[0] / (chunk.shape[1] / sr)

        overlap_frames = int(round(OVERLAP_SECONDS * frame_rate))
        is_first = (pos == 0)
        is_last = (pos + chunk_samples >= total_samples)

        start_trim = 0 if is_first else overlap_frames // 2
        end_trim = 0 if is_last else overlap_frames // 2
        end_idx = emission.shape[0] - end_trim if end_trim > 0 else emission.shape[0]

        emissions.append(emission[start_trim:end_idx])

        print(f"  chunk {chunk_idx}: [{pos/sr:6.1f}s - {(pos+chunk.shape[1])/sr:6.1f}s] "
              f"-> kept {end_idx - start_trim} frames")

        pos += step_samples
        chunk_idx += 1
        del chunk
        if device == "cuda":
            torch.cuda.empty_cache()

    full_emission = torch.cat(emissions, dim=0)
    print(f"Stitched emission: {full_emission.shape[0]} frames total, "
          f"frame_rate={frame_rate:.2f} fps")
    return full_emission, frame_rate


# ---------------------------------------------------------------------------
# ONE global DP alignment over the whole song + whole lyric list
# ---------------------------------------------------------------------------
def align_whole_song(vocals_path, lines):
    flat_words = [w for line in lines for w in line]
    print(f"Aligning {len(flat_words)} words against the full song in one pass...")

    emission, frame_rate = get_stitched_emission(vocals_path)
    tokens = tokenizer(flat_words)

    # this single call is the actual DP/Viterbi forced alignment — no
    # pre-guessed segment boundaries, no word-count search, it finds the
    # globally optimal path over the whole song at once
    token_spans = aligner(emission, tokens)

    word_times = [(w, spans[0].start / frame_rate) for spans, w in zip(token_spans, flat_words)]
    return word_times


def regroup_into_lines(lines, flat_word_times):
    grouped = []
    idx = 0
    for line_words in lines:
        n = len(line_words)
        chunk = flat_word_times[idx: idx + n]
        idx += n
        if len(chunk) == n:
            grouped.append(chunk)
    return grouped


# ---------------------------------------------------------------------------
# LRC output
# ---------------------------------------------------------------------------
def fmt_time(t):
    m, s = divmod(max(t, 0), 60)
    return f"{int(m):02d}:{s:05.2f}"


def to_enhanced_lrc(all_word_times):
    lrc_lines = []
    for line_words in all_word_times:
        if not line_words:
            continue
        line_tag = f"[{fmt_time(line_words[0][1])}]"
        word_tags = "".join(f"<{fmt_time(t)}>{w} " for w, t in line_words)
        lrc_lines.append(line_tag + word_tags.strip())
    return "\n".join(lrc_lines)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    song = load_song_data(SONG_DIR)
    print(f"Loaded {len(song['lines'])} lyric lines "
          f"({sum(len(l) for l in song['lines'])} words total)")

    flat_word_times = align_whole_song(song["vocals_path"], song["lines"])
    all_word_times = regroup_into_lines(song["lines"], flat_word_times)

    lrc_text = to_enhanced_lrc(all_word_times)
    print("\n--- LRC preview ---")
    print(lrc_text[:500])

    with open(OUTPUT_LRC, "w", encoding="utf-8") as f:
        f.write(lrc_text)
    print(f"\nWrote {OUTPUT_LRC}")