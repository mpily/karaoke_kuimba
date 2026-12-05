"""Optional helper: look up lyrics on LRCLIB to use as a starting point."""


def fetch_lyrics(track_name, artist_name=None):
    """Return (synced_lrc, plain_text) from LRCLIB; either may be None."""
    from lrclib import LrcLibAPI

    api = LrcLibAPI(user_agent="karaoke-kuimba/0.1")
    try:
        lyrics = api.get_lyrics(track_name=track_name, artist_name=artist_name,
                                album_name=None, duration=None)
    except Exception as e:  # lrclibapi raises on 404 / network errors
        raise RuntimeError(f"LRCLIB lookup failed: {e}") from e
    if lyrics is None:
        return None, None
    return lyrics.synced_lyrics, lyrics.plain_lyrics
