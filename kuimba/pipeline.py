"""Song processing: YouTube download -> Demucs separation -> lyric alignment.

process(song_id) is resumable: each stage is skipped if its output already
exists, so after a failure (or after fixing the lyrics) it continues from
where it stopped.
"""

import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import config, db


def song_dir(song_id):
    d = config.LIBRARY_DIR / f"{song_id:04d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def abs_path(rel):
    return config.LIBRARY_DIR / rel


def _rel(path):
    return Path(path).resolve().relative_to(config.LIBRARY_DIR).as_posix()


def _exists(song, key):
    return bool(song[key]) and abs_path(song[key]).exists()


def _tool(command, module):
    """Prefer the Python module in this interpreter's env, else the command on PATH."""
    if importlib.util.find_spec(module) is not None:
        return [sys.executable, "-m", module]
    exe = shutil.which(command)
    if exe:
        return [exe]
    raise RuntimeError(f"'{command}' not found: pip install {command}")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def download(url, dest, cookies_from_browser=None):
    """Download audio as dest/original.mp3. Returns {path, title, duration}."""
    cmd = [
        *_tool("yt-dlp", "yt_dlp"),
        "--no-playlist", "--no-simulate",
        "--remote-components", "ejs:github",
        "-x", "--audio-format", "mp3",
        "-o", str(Path(dest) / "original.%(ext)s"),
        "--print", "video:%(title)s",
        "--print", "video:%(duration)s",
        "--print", "after_move:filepath",
    ]
    # YouTube needs a JS runtime; use the venv's deno even if the venv isn't activated
    deno = Path(sys.executable).parent / "deno"
    if deno.exists():
        cmd += ["--js-runtimes", f"deno:{deno}"]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd += ["--", url]  # "--" so a URL can never be read as an option

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"yt-dlp failed: {tail or 'exit code ' + str(result.returncode)}")

    lines = result.stdout.strip().splitlines()
    if len(lines) < 3:
        raise RuntimeError(f"unexpected yt-dlp output: {result.stdout!r}")
    title, duration, path = lines[0], lines[1], lines[-1]
    try:
        duration = float(duration)
    except ValueError:
        duration = None
    return {"path": Path(path), "title": title, "duration": duration}


def separate(original, dest, extra_args=()):
    """Split into dest/vocals.wav and dest/instrumental.wav with Demucs."""
    original, dest = Path(original), Path(dest)
    with tempfile.TemporaryDirectory(dir=dest, prefix="demucs-") as tmp:
        cmd = [*_tool("demucs", "demucs"), "--two-stems=vocals", *extra_args, "-o", tmp, str(original)]
        subprocess.run(cmd, check=True)  # progress bar goes to the terminal
        found = list(Path(tmp).glob(f"*/{original.stem}/vocals.wav"))
        if not found:
            raise RuntimeError("demucs finished but produced no vocals.wav")
        stems = found[0].parent
        vocals, instrumental = dest / "vocals.wav", dest / "instrumental.wav"
        shutil.move(stems / "vocals.wav", vocals)
        shutil.move(stems / "no_vocals.wav", instrumental)
    return vocals, instrumental


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def process(song_id, cookies_from_browser=config.COOKIES_FROM_BROWSER, log=print):
    song = db.get_song(song_id)
    if song is None:
        raise KeyError(f"no song with id {song_id}")
    dest = song_dir(song_id)
    name = song["title"] or song["youtube_url"]
    stage = "starting"

    try:
        if not _exists(song, "original_path"):
            stage = "downloading"
            log(f"[{song_id}] downloading {song['youtube_url']}")
            db.update_song(song_id, status=stage, error=None)
            info = download(song["youtube_url"], dest, cookies_from_browser)
            fields = {"original_path": _rel(info["path"]), "duration": info["duration"]}
            if not song["title"]:
                fields["title"] = name = info["title"]
            db.update_song(song_id, **fields)
            song = db.get_song(song_id)

        if not (_exists(song, "vocals_path") and _exists(song, "instrumental_path")):
            stage = "separating"
            log(f"[{song_id}] separating vocals for '{name}' (slow on CPU)")
            db.update_song(song_id, status=stage, error=None)
            vocals, instrumental = separate(abs_path(song["original_path"]), dest)
            db.update_song(song_id, vocals_path=_rel(vocals), instrumental_path=_rel(instrumental))
            song = db.get_song(song_id)

        if not song["timed_lyrics"]:
            stage = "aligning"
            log(f"[{song_id}] aligning lyrics for '{name}'")
            db.update_song(song_id, status=stage, error=None)
            from .align import align_lyrics  # heavy import (torch) only when needed
            lrc = align_lyrics(abs_path(song["vocals_path"]), song["lyrics"])
            (dest / "lyrics.lrc").write_text(lrc, encoding="utf-8")
            db.update_song(song_id, timed_lyrics=lrc)

        (dest / "lyrics.txt").write_text(song["lyrics"], encoding="utf-8")
        db.update_song(song_id, status="ready", error=None)
        log(f"[{song_id}] ready: '{name}'")
    except Exception as e:
        db.update_song(song_id, status="failed", error=f"{stage}: {e}")
        raise


def normalize_url(url):
    """Reduce YouTube links to https://www.youtube.com/watch?v=<id>, dropping
    playlist/radio/timestamp parameters, so the same song is recognised however
    it was pasted. Other URLs are returned unchanged."""
    from urllib.parse import parse_qs, urlparse

    u = urlparse(url.strip())
    host = (u.hostname or "").lower().removeprefix("www.").removeprefix("m.").removeprefix("music.")
    video_id = None
    if host == "youtu.be":
        video_id = u.path.strip("/").split("/")[0]
    elif host == "youtube.com":
        if u.path == "/watch":
            video_id = parse_qs(u.query).get("v", [None])[0]
        elif u.path.startswith(("/shorts/", "/live/", "/embed/")):
            video_id = u.path.split("/")[2]
    if video_id and re.fullmatch(r"[\w-]{11}", video_id):
        return f"https://www.youtube.com/watch?v={video_id}"
    return url.strip()


def add_song(url, lyrics, language, title=None, artist=None):
    """Register a song (processing happens separately via process())."""
    url, lyrics, language = normalize_url(url), lyrics.strip(), language.strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("expected an http(s) YouTube URL")
    if not lyrics:
        raise ValueError("lyrics are required")
    if not language:
        raise ValueError("language is required")
    existing = db.find_by_url(url)
    if existing:
        raise FileExistsError(f"already in the library as song {existing['id']}")
    return db.create_song(youtube_url=url, lyrics=lyrics + "\n", language=language,
                          title=(title or "").strip() or None, artist=(artist or "").strip() or None)


def set_lyrics(song_id, lyrics):
    """Replace a song's lyrics; its timing is cleared so process() re-aligns."""
    db.update_song(song_id, lyrics=lyrics.strip() + "\n", timed_lyrics=None)


def remove_song(song_id, delete_files=True):
    db.delete_song(song_id)
    if delete_files:
        shutil.rmtree(config.LIBRARY_DIR / f"{song_id:04d}", ignore_errors=True)
