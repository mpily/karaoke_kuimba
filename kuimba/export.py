"""Export songs into one self-contained HTML player (no server needed).

The page embeds the timed lyrics and, per song, the instrumental and the
original as base64 MP3 (WAV stems are re-encoded with ffmpeg to keep the
file small). Open it straight from disk in any browser.
"""

import base64
import json
import shutil
import subprocess
from pathlib import Path

from . import config, db, pipeline

TRACKS = ("instrumental", "original")
_INJECT_BEFORE = "<script>\n(function () {"


def _mp3_bytes(path, bitrate):
    path = Path(path)
    if path.suffix.lower() == ".mp3":
        return path.read_bytes()
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is needed to encode the audio for export")
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-codec:a", "libmp3lame",
         "-b:a", bitrate, "-f", "mp3", "pipe:1"],
        capture_output=True, check=True)
    return result.stdout


def export(song_ids=None, out_path=None, bitrate="192k", log=print):
    songs = [s for s in db.list_songs() if s["status"] == "ready"]
    if song_ids:
        wanted = set(song_ids)
        missing = wanted - {s["id"] for s in songs}
        if missing:
            raise ValueError(f"not ready or not found: {sorted(missing)}")
        songs = [s for s in songs if s["id"] in wanted]
    if not songs:
        raise ValueError("no ready songs to export")

    meta, audio_blocks = [], []
    for s in songs:
        tracks = []
        for track in TRACKS:
            rel = s[f"{track}_path"]
            if not rel or not pipeline.abs_path(rel).exists():
                continue
            log(f"[{s['id']}] encoding {track}")
            b64 = base64.b64encode(_mp3_bytes(pipeline.abs_path(rel), bitrate)).decode("ascii")
            audio_blocks.append(
                f'<script type="text/plain" id="audio-{s["id"]}-{track}">{b64}</script>')
            tracks.append(track)
        meta.append({
            "id": s["id"], "title": s["title"], "artist": s["artist"], "language": s["language"],
            "youtube_url": s["youtube_url"], "duration": s["duration"], "status": "ready",
            "error": None, "queued": False, "tracks": tracks, "timed_lyrics": s["timed_lyrics"],
        })

    data = json.dumps({"songs": meta}).replace("</", "<\\/")
    html = config.PLAYER_HTML.read_text(encoding="utf-8")
    if html.count(_INJECT_BEFORE) != 1:
        raise RuntimeError("player.html layout changed; update export._INJECT_BEFORE")
    inject = "\n".join(audio_blocks) + f"\n<script>window.KUIMBA_STATIC = {data};</script>\n"
    html = html.replace(_INJECT_BEFORE, inject + _INJECT_BEFORE)

    if out_path is None:
        name = "karaoke" if len(songs) > 1 else f"karaoke-{songs[0]['id']:04d}"
        out_path = config.LIBRARY_DIR / "exports" / f"{name}.html"
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    log(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(songs)} song(s))")
    return out_path
