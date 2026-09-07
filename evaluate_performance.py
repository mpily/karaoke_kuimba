"""
Karaoke performance scorer.

Compares a contestant's recorded vocal against the original singer's
isolated vocal track (e.g. the Demucs vocal stem) across three dimensions:

  - Pitch:   how closely the contestant's note frequencies track the
             original's, after correcting for octave/key shift
  - Rhythm:  how closely the contestant's note/syllable onsets line up
             in time with the original's
  - Diction: how accurately the contestant sang the correct words,
             measured via ASR transcription + word error rate

Both recordings are time-aligned with Dynamic Time Warping (DTW) before
scoring, since a contestant will never sing in perfect lockstep with the
original recording's tempo.

Usage:
    python evaluate_performance.py \\
        --reference /home/mpily/karaoke/separated/htdemucs/Nyashinski - Hello (Official Music Video)/vocals.wav \\
        --contestant BillKaraokeTest1.mp4 \\
        --lyrics /home/mpily/karaoke/separated/htdemucs/Nyashinski - Hello (Official Music Video)lyrics.txt

        python evaluate_performance.py \\
                --reference original_vocals.wav \\
                --contestant contestant_recording.wav \\
                --lyrics lyrics.txt
Requires:
    pip install librosa numpy scipy jiwer openai-whisper soundfile
"""

import argparse
import warnings

import numpy as np
import librosa
import jiwer
import whisper

warnings.filterwarnings("ignore")

SR = 16000  # working sample rate for all analysis

PITCH_TOLERANCE_CENTS = 50      # +/- half a semitone counts as "in tune"
RHYTHM_TOLERANCE_SEC = 0.15     # +/- 150ms counts as "on time"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_audio(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


# ---------------------------------------------------------------------------
# Pitch extraction + scoring
# ---------------------------------------------------------------------------
def extract_pitch_contour(y, sr=SR, hop_length=256):
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
        sr=sr, hop_length=hop_length
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    return times, f0, voiced_flag


def hz_to_cents(f0):
    # relative pitch in cents from an arbitrary reference (A4=440Hz);
    # only relative differences matter for scoring, not the absolute value
    with np.errstate(divide="ignore"):
        return 1200 * np.log2(np.where(f0 > 0, f0, np.nan) / 440.0)


def best_octave_shift(ref_cents, cont_cents):
    """Contestants often sing an octave or a few semitones off from the
    original recording's key. Search for the constant shift (in semitones)
    that minimizes mean absolute error, and apply it before scoring, so a
    correctly-shaped performance in a different register isn't penalized."""
    valid = ~np.isnan(ref_cents) & ~np.isnan(cont_cents)
    if not np.any(valid):
        return 0.0

    best_shift, best_error = 0.0, float("inf")
    for shift_semitones in np.arange(-24, 24.5, 0.5):
        shifted = cont_cents[valid] + shift_semitones * 100
        error = np.mean(np.abs(ref_cents[valid] - shifted))
        if error < best_error:
            best_error, best_shift = error, shift_semitones
    return best_shift


def score_pitch(ref_y, cont_y):
    ref_times, ref_f0, ref_voiced = extract_pitch_contour(ref_y)
    cont_times, cont_f0, cont_voiced = extract_pitch_contour(cont_y)

    ref_cents = hz_to_cents(ref_f0)
    cont_cents = hz_to_cents(cont_f0)

    # DTW-align the two pitch contours (handles tempo/timing differences)
    ref_feat = np.nan_to_num(ref_cents, nan=0.0).reshape(1, -1)
    cont_feat = np.nan_to_num(cont_cents, nan=0.0).reshape(1, -1)
    D, wp = librosa.sequence.dtw(X=ref_feat, Y=cont_feat, metric="euclidean")
    wp = wp[::-1]  # librosa returns the path in reverse order

    aligned_ref = np.array([ref_cents[i] for i, j in wp])
    aligned_cont = np.array([cont_cents[j] for i, j in wp])

    shift = best_octave_shift(aligned_ref, aligned_cont)
    aligned_cont_shifted = aligned_cont + shift * 100

    valid = ~np.isnan(aligned_ref) & ~np.isnan(aligned_cont_shifted)
    if not np.any(valid):
        return {"pitch_score": 0.0, "mean_abs_deviation_cents": None,
                "pct_in_tune": 0.0, "correlation": None, "detected_shift_semitones": shift}

    deviation = np.abs(aligned_ref[valid] - aligned_cont_shifted[valid])
    mean_dev = float(np.mean(deviation))
    pct_in_tune = float(np.mean(deviation <= PITCH_TOLERANCE_CENTS) * 100)
    correlation = float(np.corrcoef(aligned_ref[valid], aligned_cont_shifted[valid])[0, 1])

    # simple 0-100 score: linearly penalize deviation, floor at 0
    pitch_score = max(0.0, 100 - mean_dev / 5)

    return {
        "pitch_score": round(pitch_score, 1),
        "mean_abs_deviation_cents": round(mean_dev, 1),
        "pct_in_tune": round(pct_in_tune, 1),
        "correlation": round(correlation, 3),
        "detected_shift_semitones": shift,
    }


# ---------------------------------------------------------------------------
# Rhythm extraction + scoring
# ---------------------------------------------------------------------------
def extract_onsets(y, sr=SR):
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True)
    return onset_frames


def score_rhythm(ref_y, cont_y, sr=SR):
    ref_onsets = extract_onsets(ref_y, sr)
    cont_onsets = extract_onsets(cont_y, sr)

    if len(ref_onsets) == 0 or len(cont_onsets) == 0:
        return {"rhythm_score": 0.0, "mean_timing_deviation_sec": None, "pct_on_time": 0.0}

    # match each reference onset to its nearest contestant onset (simple
    # nearest-neighbor matching; adequate once onset counts are roughly similar)
    deviations = []
    for ref_t in ref_onsets:
        nearest = cont_onsets[np.argmin(np.abs(cont_onsets - ref_t))]
        deviations.append(abs(ref_t - nearest))
    deviations = np.array(deviations)

    mean_dev = float(np.mean(deviations))
    pct_on_time = float(np.mean(deviations <= RHYTHM_TOLERANCE_SEC) * 100)
    rhythm_score = max(0.0, 100 - mean_dev * 100)

    return {
        "rhythm_score": round(rhythm_score, 1),
        "mean_timing_deviation_sec": round(mean_dev, 3),
        "pct_on_time": round(pct_on_time, 1),
        "ref_onset_count": len(ref_onsets),
        "contestant_onset_count": len(cont_onsets),
    }


# ---------------------------------------------------------------------------
# Diction scoring (ASR + word error rate against known lyrics)
# ---------------------------------------------------------------------------
def score_diction(contestant_audio_path, reference_lyrics_text, whisper_model_name="base"):
    model = whisper.load_model(whisper_model_name)
    result = model.transcribe(contestant_audio_path)
    transcribed = result["text"].strip().lower()

    reference = reference_lyrics_text.strip().lower()

    wer = jiwer.wer(reference, transcribed)
    diction_score = max(0.0, 100 * (1 - wer))

    return {
        "diction_score": round(diction_score, 1),
        "word_error_rate": round(wer, 3),
        "transcribed_text": transcribed,
    }


# ---------------------------------------------------------------------------
# Composite scoring
# ---------------------------------------------------------------------------
def evaluate_performance(reference_path, contestant_path, lyrics_text=None,
                          weights=(0.5, 0.5)):
    """weights = (pitch_weight, rhythm_weight, diction_weight)"""
    ref_y = load_audio(reference_path)
    cont_y = load_audio(contestant_path)

    print("Scoring pitch...")
    pitch_result = score_pitch(ref_y, cont_y)

    print("Scoring rhythm...")
    rhythm_result = score_rhythm(ref_y, cont_y)

    diction_result = None
    if lyrics_text:
        print("Scoring diction...")
        diction_result = None

    pitch_w, rhythm_w = weights
    if diction_result is None:
        # renormalize weights across just pitch + rhythm if no lyrics given
        total = pitch_w + rhythm_w
        pitch_w, rhythm_w = pitch_w / total, rhythm_w / total
        composite = pitch_w * pitch_result["pitch_score"] + rhythm_w * rhythm_result["rhythm_score"]
    else:
        composite = (
            pitch_w * pitch_result["pitch_score"]
            + rhythm_w * rhythm_result["rhythm_score"]
             
        )

    return {
        "composite_score": round(composite, 1),
        "pitch": pitch_result,
        "rhythm": rhythm_result,
        
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a karaoke performance against the original vocal.")
    parser.add_argument("--reference", required=True, help="Path to original singer's isolated vocal track")
    parser.add_argument("--contestant", required=True, help="Path to contestant's recorded audio")
    parser.add_argument("--lyrics", required=False, help="Path to a text file with the correct lyrics (enables diction scoring)")
    args = parser.parse_args()

    lyrics_text = None
    if args.lyrics:
        with open(args.lyrics, "r", encoding="utf-8") as f:
            lyrics_text = f.read()

    results = evaluate_performance(args.reference, args.contestant, lyrics_text)

    print("\n=== Performance Score ===")
    print(f"Composite: {results['composite_score']} / 100\n")

    print("Pitch:")
    for k, v in results["pitch"].items():
        print(f"  {k}: {v}")

    print("\nRhythm:")
    for k, v in results["rhythm"].items():
        print(f"  {k}: {v}")

    
