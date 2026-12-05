"""SQLite song library.

Audio lives on disk under LIBRARY_DIR/<id as 0001>/; the database stores
paths relative to LIBRARY_DIR (so the library folder can be moved) plus the
lyrics and the timed (enhanced LRC) lyrics as text.
"""

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    title             TEXT,              -- NULL until known (taken from YouTube unless given)
    artist            TEXT,
    language          TEXT NOT NULL,
    youtube_url       TEXT NOT NULL UNIQUE,
    duration          REAL,              -- seconds
    original_path     TEXT,              -- music + words
    instrumental_path TEXT,              -- music without words
    vocals_path       TEXT,              -- words without music
    lyrics            TEXT NOT NULL,     -- plain lyrics, one sung line per line
    timed_lyrics      TEXT,              -- enhanced LRC with per-word timestamps
    status            TEXT NOT NULL DEFAULT 'pending',
    error             TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS players (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at TEXT NOT NULL
);

-- one singer singing one song, recorded on their phone
CREATE TABLE IF NOT EXISTS performances (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    song_id        INTEGER NOT NULL REFERENCES songs(id),
    player_id      INTEGER NOT NULL REFERENCES players(id),
    mode           TEXT NOT NULL DEFAULT 'solo',
    status         TEXT NOT NULL DEFAULT 'starting',  -- starting|recording|uploading|submitted|scoring|scored|cancelled|failed
    recording_path TEXT,      -- phone upload as received (webm/m4a), relative to LIBRARY_DIR
    wav_path       TEXT,      -- 16-bit mono WAV conversion for scoring
    timeline       TEXT,      -- JSON list of {event, t (server seconds since start), ...}
    score          TEXT,      -- JSON, filled in by scoring
    error          TEXT,
    turn_id        INTEGER REFERENCES turns(id),  -- set when sung in a competition
    lines          TEXT,      -- JSON list of the lyric lines this singer is scored on (NULL = all)
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);

-- competitions: sign-up -> song picking -> rounds of turns -> finished
CREATE TABLE IF NOT EXISTS competitions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'signup',   -- signup|picking|running|finished
    plan       TEXT NOT NULL,                    -- JSON list of round settings
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS competitors (
    competition_id INTEGER NOT NULL REFERENCES competitions(id),
    player_id      INTEGER NOT NULL REFERENCES players(id),
    picks          TEXT NOT NULL DEFAULT '[]',   -- JSON list of song ids, in order of preference
    joined_at      TEXT NOT NULL,
    PRIMARY KEY (competition_id, player_id)
);

CREATE TABLE IF NOT EXISTS rounds (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    competition_id INTEGER NOT NULL REFERENCES competitions(id),
    idx            INTEGER NOT NULL,             -- 0-based position in the plan
    kind           TEXT NOT NULL,                -- solo|split
    title          TEXT NOT NULL,
    players        TEXT NOT NULL,                -- JSON list of player ids taking part
    status         TEXT NOT NULL DEFAULT 'running',  -- running|done
    UNIQUE (competition_id, idx)
);

-- one song played once on the stage: one singer (solo) or several sharing it (split)
CREATE TABLE IF NOT EXISTS turns (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id     INTEGER NOT NULL REFERENCES rounds(id),
    idx          INTEGER NOT NULL,
    song_id      INTEGER NOT NULL REFERENCES songs(id),
    players      TEXT NOT NULL,                  -- JSON list of player ids
    clip_start   REAL NOT NULL,
    clip_end     REAL NOT NULL,
    parts        TEXT,                           -- JSON {player_id: [line indices]} for split turns
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending|live|sung|skipped
    mixdown_path TEXT                            -- replay: the singers' voices over the instrumental
);
"""

# columns added after the first release, for libraries created before them
_ADDED_COLUMNS = [("performances", "turn_id", "INTEGER REFERENCES turns(id)"), ("performances", "lines", "TEXT")]
_migrated = set()

# pending -> downloading -> separating -> aligning -> ready ; any -> failed
IN_PROGRESS = ("pending", "downloading", "separating", "aligning")

_UPDATABLE = {
    "title", "artist", "language", "duration", "original_path", "instrumental_path",
    "vocals_path", "lyrics", "timed_lyrics", "status", "error",
}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_setup_lock = threading.Lock()
_keepers = {}  # DB path -> a connection held open for the life of the process


def _setup(path):
    """Once per process and database: WAL mode, schema, added columns.
    One connection stays open so that closing the others is never the last
    close, which in WAL mode checkpoints under an exclusive lock and stalls
    concurrent requests."""
    with _setup_lock:
        if path in _migrated and path.exists():
            return
        conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        for table, column, decl in _ADDED_COLUMNS:
            have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            if column not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        conn.commit()
        old = _keepers.pop(path, None)
        if old is not None:
            old.close()
        _keepers[path] = conn
        _migrated.add(path)


@contextmanager
def connect():
    """Yield a connection inside a transaction (commit on success)."""
    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    _setup(config.DB_PATH)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def create_song(*, youtube_url, language, lyrics, title=None, artist=None):
    now = _now()
    with connect() as c:
        cur = c.execute(
            "INSERT INTO songs (title, artist, language, youtube_url, lyrics, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title, artist, language, youtube_url, lyrics, now, now),
        )
        return cur.lastrowid


def get_song(song_id):
    with connect() as c:
        row = c.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
    return dict(row) if row else None


def find_by_url(youtube_url):
    with connect() as c:
        row = c.execute("SELECT * FROM songs WHERE youtube_url = ?", (youtube_url,)).fetchone()
    return dict(row) if row else None


def list_songs():
    with connect() as c:
        rows = c.execute(
            "SELECT * FROM songs ORDER BY COALESCE(title, youtube_url) COLLATE NOCASE"
        ).fetchall()
    return [dict(r) for r in rows]


def update_song(song_id, **fields):
    bad = set(fields) - _UPDATABLE
    if bad:
        raise ValueError(f"cannot update fields: {sorted(bad)}")
    if not fields:
        return
    fields["updated_at"] = _now()
    cols = ", ".join(f"{k} = ?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE songs SET {cols} WHERE id = ?", (*fields.values(), song_id))


def delete_song(song_id):
    with connect() as c:
        c.execute("DELETE FROM songs WHERE id = ?", (song_id,))


# ---------------------------------------------------------------------------
# Players and performances
# ---------------------------------------------------------------------------
def get_or_create_player(name):
    name = " ".join(name.split())
    if not name:
        raise ValueError("name is required")
    if len(name) > 40:
        raise ValueError("name is too long (max 40 characters)")
    with connect() as c:
        row = c.execute("SELECT * FROM players WHERE name = ?", (name,)).fetchone()
        if row:
            return dict(row)
        cur = c.execute("INSERT INTO players (name, created_at) VALUES (?, ?)", (name, _now()))
        return {"id": cur.lastrowid, "name": name}


def get_player(player_id):
    with connect() as c:
        row = c.execute("SELECT * FROM players WHERE id = ?", (player_id,)).fetchone()
    return dict(row) if row else None


_PERF_UPDATABLE = {"status", "recording_path", "wav_path", "timeline", "score", "error"}


def create_performance(song_id, player_id, mode="solo", turn_id=None, lines=None):
    import json

    now = _now()
    with connect() as c:
        cur = c.execute(
            "INSERT INTO performances (song_id, player_id, mode, turn_id, lines, timeline, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, '[]', ?, ?)",
            (song_id, player_id, mode, turn_id, None if lines is None else json.dumps(sorted(lines)), now, now))
        return cur.lastrowid


def get_performance(perf_id):
    with connect() as c:
        row = c.execute(
            "SELECT p.*, s.title AS song_title, s.artist AS song_artist, pl.name AS player_name"
            " FROM performances p JOIN songs s ON s.id = p.song_id JOIN players pl ON pl.id = p.player_id"
            " WHERE p.id = ?", (perf_id,)).fetchone()
    return dict(row) if row else None


def list_performances(limit=50):
    with connect() as c:
        rows = c.execute(
            "SELECT p.id, p.song_id, p.player_id, p.mode, p.status, p.score, p.turn_id, p.created_at,"
            " s.title AS song_title, s.artist AS song_artist, pl.name AS player_name"
            " FROM performances p JOIN songs s ON s.id = p.song_id JOIN players pl ON pl.id = p.player_id"
            " ORDER BY p.id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def update_performance(perf_id, **fields):
    bad = set(fields) - _PERF_UPDATABLE
    if bad:
        raise ValueError(f"cannot update fields: {sorted(bad)}")
    fields["updated_at"] = _now()
    cols = ", ".join(f"{k} = ?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE performances SET {cols} WHERE id = ?", (*fields.values(), perf_id))
