from lrclib import LrcLibAPI

def getLyrics(track_name="Never Gonna Give You Up", artist_name="Rick Astley",duration = 214):
    api = LrcLibAPI(user_agent="my-karaoke-app/0.1")

    lyrics = api.get_lyrics(
        track_name=track_name,
        artist_name=artist_name,
        album_name =None,
        duration = None
    )

    synced = lyrics.synced_lyrics  # LRC-formatted string, or None if not available
    plain = lyrics.plain_lyrics    # unsynced fallback
    print (synced)
    return synced,plain

synced,plain = getLyrics()
print(synced)