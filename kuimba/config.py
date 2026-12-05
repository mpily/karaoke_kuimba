"""Paths and defaults. Override with environment variables."""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent

# Where the database and per-song audio folders live.
LIBRARY_DIR = Path(os.environ.get("KUIMBA_LIBRARY", PROJECT_DIR / "library")).expanduser().resolve()
DB_PATH = LIBRARY_DIR / "songs.db"

PLAYER_HTML = PACKAGE_DIR / "static" / "player.html"

# Browser yt-dlp borrows cookies from (helps with YouTube's bot checks).
# Set KUIMBA_COOKIES_BROWSER=none to disable.
_cookies = os.environ.get("KUIMBA_COOKIES_BROWSER", "firefox").strip()
COOKIES_FROM_BROWSER = None if _cookies.lower() in ("", "none") else _cookies
