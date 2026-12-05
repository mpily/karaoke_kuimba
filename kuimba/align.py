"""Whole-song forced alignment of known lyrics to an isolated vocal stem.

torchaudio's forced_align is already a global CTC/Viterbi dynamic program,
so no segment boundaries or per-segment word counts are needed. The only
constraint is encoder memory: the MMS (wav2vec2) encoder can't take a
multi-minute song at once, so we run it in overlapping chunks, stitch the
emissions into one continuous sequence, and align the whole lyric text
against the whole song in a single pass.
"""

from pathlib import Path

import numpy as np

from .lrc import fill_unaligned, normalize_word, parse_lyrics, to_enhanced_lrc

CHUNK_SECONDS = 20.0    # lower (10-15) if the encoder runs out of GPU memory
OVERLAP_SECONDS = 2.0   # trimmed away when stitching to avoid edge effects

SAMPLE_RATE = 16000     # MMS_FA's input rate (checked when the model loads)

_model = None  # (bundle, model, tokenizer, aligner, device), loaded on first use


def _load_model():
    global _model
    if _model is None:
        import torch
        from torchaudio.pipelines import MMS_FA as bundle

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading MMS forced-alignment model on {device}...")
        assert bundle.sample_rate == SAMPLE_RATE
        model = bundle.get_model().to(device).eval()
        _model = (bundle, model, bundle.get_tokenizer(), bundle.get_aligner(), device)
    return _model


def _load_mono(path, target_sr):
    import soundfile as sf
    import torch
    import torchaudio

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(np.ascontiguousarray(data.mean(axis=1))).unsqueeze(0)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform


def stitched_emission(source):
    """Run the encoder over overlapping chunks; return (emission, frames_per_second).
    source: an audio file path, or a mono float array already at SAMPLE_RATE."""
    import torch

    bundle, model, _, _, device = _load_model()
    sr = bundle.sample_rate
    if isinstance(source, (str, Path)):
        waveform = _load_mono(source, sr)
    else:
        waveform = torch.as_tensor(np.asarray(source, dtype=np.float32)).reshape(1, -1)
    total = waveform.shape[1]

    chunk_n = int(CHUNK_SECONDS * sr)
    step_n = chunk_n - int(OVERLAP_SECONDS * sr)

    pieces, frame_rate, pos = [], None, 0
    while pos < total:
        chunk = waveform[:, pos: pos + chunk_n].to(device)
        if chunk.shape[1] < sr * 0.1:  # trailing sliver too short to encode
            break
        with torch.inference_mode():
            emission, _ = model(chunk)
        emission = emission[0].cpu()
        if frame_rate is None:
            frame_rate = emission.shape[0] / (chunk.shape[1] / sr)

        half_overlap = int(round(OVERLAP_SECONDS * frame_rate)) // 2
        is_first = pos == 0
        is_last = pos + chunk_n >= total
        start = 0 if is_first else half_overlap
        end = emission.shape[0] if is_last else emission.shape[0] - half_overlap
        pieces.append(emission[start:end])

        del chunk
        if device == "cuda":
            torch.cuda.empty_cache()
        if is_last:  # without this, a final chunk can duplicate the overlap region
            break
        pos += step_n

    if not pieces:
        raise ValueError("audio too short to align")
    return torch.cat(pieces, dim=0), frame_rate


def align_lyrics(vocals_path, lyrics_text):
    """Return enhanced-LRC text with per-word start times for lyrics_text."""
    lines = parse_lyrics(lyrics_text)
    timed = [[{"word": w, "norm": normalize_word(w), "start": None, "end": None} for w in line]
             for line in lines]
    alignable = [w for line in timed for w in line if w["norm"]]
    if not alignable:
        raise ValueError("lyrics contain no alignable words")

    _, _, tokenizer, aligner, _ = _load_model()
    emission, frame_rate = stitched_emission(vocals_path)
    print(f"Aligning {len(alignable)} words over {emission.shape[0] / frame_rate:.0f}s of audio...")
    token_spans = aligner(emission, tokenizer([w["norm"] for w in alignable]))

    for w, spans in zip(alignable, token_spans):
        w["start"] = spans[0].start / frame_rate
        w["end"] = spans[-1].end / frame_rate

    return to_enhanced_lrc(fill_unaligned(timed))


def align_words(emission, frame_rate, words, start, end):
    """Force-align normalized words inside [start, end) seconds of an emission.
    Returns one (start_s, end_s, confidence) per word, or None when the window
    is too short for the words. confidence is the mean posterior probability of
    the word's letters: near 1 when clearly sung, near 0 when absent."""
    import torch

    _, _, tokenizer, aligner, _ = _load_model()
    a = max(0, int(start * frame_rate))
    b = min(emission.shape[0], int(end * frame_rate))
    tokens = tokenizer(words)
    if b - a <= sum(len(t) for t in tokens):  # CTC needs at least one frame per letter
        return None
    spans = aligner(emission[a:b], tokens)
    out = []
    for word_spans in spans:
        frames = sum(s.end - s.start for s in word_spans)
        conf = sum(s.score * (s.end - s.start) for s in word_spans) / max(frames, 1)
        out.append(((a + word_spans[0].start) / frame_rate, (a + word_spans[-1].end) / frame_rate, float(conf)))
    return out
