"""Lyrics text handling and enhanced-LRC output (no ML dependencies).

Words are displayed exactly as written in lyrics.txt, but aligned using a
normalized form: lowercase, accents stripped, only a-z and apostrophes (the
MMS aligner's alphabet). Words with nothing alignable left ("2", "&", "--")
still appear in the LRC and borrow timing from their neighbours.
"""

import re
import unicodedata

# whole-line section markers are not sung: anything in [square] or {curly}
# brackets, and (parentheses) only around a heading word such as (Chorus) or (x2).
# Other lines in parentheses are sung backing vocals, e.g. "(Je ni nani)".
_HEADING = (r"(?:pre-?\s*)?(?:chorus|verse|bridge|intro|outro|hook|refrain|interlude|instrumental|"
            r"repeat|breakdown|coda|ad-?libs?)\b[^)]*|(?:x|×)\s*\d+|\d+\s*(?:x|×)")
_SECTION_LINE = re.compile(r"^\s*(?:\[.*\]|\{.*\}|\(\s*(?:" + _HEADING + r")\s*\))\s*$", re.IGNORECASE)


def normalize_word(word):
    s = unicodedata.normalize("NFKD", word.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^a-z']", "", s).strip("'")
    return s


def parse_lyrics(text):
    """Split lyrics into lines of display words, skipping blanks and section markers."""
    lines = []
    for raw in text.splitlines():
        if not raw.strip() or _SECTION_LINE.match(raw):
            continue
        words = raw.split()
        if words:
            lines.append(words)
    return lines


def fill_unaligned(lines_timed):
    """Give words without timing (None) the end of the previous timed word,
    or the start of the next one at the very beginning."""
    flat = [w for line in lines_timed for w in line]
    prev_end = None
    for w in flat:
        if w["start"] is None:
            if prev_end is not None:
                w["start"] = w["end"] = prev_end
        else:
            prev_end = w["end"]
    next_start = None
    for w in reversed(flat):
        if w["start"] is None:
            w["start"] = w["end"] = next_start if next_start is not None else 0.0
        else:
            next_start = w["start"]
    return lines_timed


def fmt_time(t):
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:05.2f}"


def to_enhanced_lrc(lines_timed):
    """lines_timed: [[{"word", "start", "end"}, ...], ...] ->
    [mm:ss.xx]<mm:ss.xx>word <mm:ss.xx>word <mm:ss.xx>   (last tag = line end)"""
    out = []
    for line in lines_timed:
        if not line:
            continue
        words = "".join(f"<{fmt_time(w['start'])}>{w['word']} " for w in line)
        out.append(f"[{fmt_time(line[0]['start'])}]{words}<{fmt_time(line[-1]['end'])}>")
    return "\n".join(out) + "\n"


_TAG = re.compile(r"<(\d+):(\d+(?:\.\d+)?)>")


def parse_enhanced_lrc(text):
    """Inverse of to_enhanced_lrc: [[{"word", "start", "end"}, ...], ...].
    A word ends where the next one starts; the last ends at the line's end tag."""
    lines = []
    for raw in text.splitlines():
        body = re.sub(r"^\[[^\]]*\]", "", raw.strip())
        parts = _TAG.split(body)  # ["", m, s, "word ", m, s, "word ", m, s, ""]
        times = [int(parts[i]) * 60 + float(parts[i + 1]) for i in range(1, len(parts) - 1, 3)]
        words = [parts[i].strip() for i in range(3, len(parts), 3)]
        line = [{"word": w, "start": times[k], "end": times[k + 1] if k + 1 < len(times) else times[k]}
                for k, w in enumerate(words) if w]
        if line:
            lines.append(line)
    return lines
