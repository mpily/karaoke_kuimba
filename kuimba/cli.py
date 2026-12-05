"""Command line: python -m kuimba <command> ..."""

import argparse
import json
import sys

from . import config, db, pipeline


def _read_text(path):
    if path == "-":
        return sys.stdin.read()
    with open(path, encoding="utf-8") as f:
        return f.read()


def _cookies(value):
    return None if value.lower() == "none" else value


def _fmt_duration(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}" if sec else "-"


def _process(song_id, args):
    try:
        pipeline.process(song_id, cookies_from_browser=args.cookies_from_browser)
    except Exception as e:
        sys.exit(f"song {song_id} failed: {e}\n"
                 f"fix the problem, then: python -m kuimba retry {song_id}")


def cmd_add(args):
    try:
        song_id = pipeline.add_song(args.url, _read_text(args.lyrics), args.language,
                                    title=args.title, artist=args.artist)
    except (ValueError, FileExistsError) as e:
        sys.exit(f"error: {e}")
    print(f"added song {song_id}")
    if not args.no_process:
        _process(song_id, args)


def cmd_list(args):
    songs = db.list_songs()
    if not songs:
        print(f"library is empty ({config.LIBRARY_DIR})")
        return
    print(f"{'ID':>4}  {'STATUS':<11} {'LANG':<6} {'LEN':>5}  TITLE")
    for s in songs:
        title = s["title"] or s["youtube_url"]
        if s["artist"]:
            title = f"{s['artist']} - {title}"
        print(f"{s['id']:>4}  {s['status']:<11} {s['language']:<6} "
              f"{_fmt_duration(s['duration']):>5}  {title}")
        if s["status"] == "failed" and s["error"]:
            print(f"{'':>6}error: {s['error'].splitlines()[0]}")


def _get(song_id):
    song = db.get_song(song_id)
    if not song:
        sys.exit(f"error: no song with id {song_id}")
    return song


def cmd_show(args):
    s = _get(args.id)
    if args.lrc:
        print(s["timed_lyrics"] or "(not aligned yet)", end="")
        return
    for key in ("id", "title", "artist", "language", "youtube_url", "status", "error"):
        print(f"{key:>13}: {s[key] if s[key] is not None else '-'}")
    print(f"{'duration':>13}: {_fmt_duration(s['duration'])}")
    for label in ("original", "instrumental", "vocals"):
        rel = s[f"{label}_path"]
        print(f"{label:>13}: {pipeline.abs_path(rel) if rel else '-'}")
    print(f"{'timed lyrics':>13}: {'yes' if s['timed_lyrics'] else 'no'}")


def cmd_retry(args):
    _get(args.id)
    _process(args.id, args)


def cmd_set_lyrics(args):
    _get(args.id)
    pipeline.set_lyrics(args.id, _read_text(args.lyrics))
    print(f"lyrics updated for song {args.id}; re-aligning")
    _process(args.id, args)


def cmd_remove(args):
    s = _get(args.id)
    pipeline.remove_song(args.id, delete_files=not args.keep_files)
    print(f"removed song {args.id}: {s['title'] or s['youtube_url']}")


def cmd_serve(args):
    from .server import serve
    serve(args.host, args.port, open_browser=args.open, lan_port=0 if args.no_mics else args.mic_port)


def cmd_export(args):
    from .export import export
    try:
        export(args.ids, args.output, bitrate=args.bitrate)
    except (ValueError, RuntimeError) as e:
        sys.exit(f"error: {e}")


def cmd_lyrics(args):
    from .lyrics import fetch_lyrics
    try:
        synced, plain = fetch_lyrics(args.track, args.artist)
    except RuntimeError as e:
        sys.exit(f"error: {e}")
    if not plain:
        sys.exit("no lyrics found")
    print(plain)


def cmd_performances(args):
    perfs = db.list_performances(limit=args.limit)
    if not perfs:
        print("no performances yet")
        return
    print(f"{'ID':>4}  {'STATUS':<10} {'SCORE':>5}  SINGER / SONG")
    for p in perfs:
        sc = json.loads(p["score"]) if p["score"] else None
        total = f"{sc['total']:.0f}" if sc else ""
        print(f"{p['id']:>4}  {p['status']:<10} {total:>5}  {p['player_name']} / {p['song_title']}")


def cmd_score(args):
    from . import score
    perf = db.get_performance(args.id)
    if perf is None:
        sys.exit(f"no performance with id {args.id}")
    if args.fresh:  # redo the voice separation too
        (pipeline.abs_path(perf["wav_path"]).parent / "voice.wav").unlink(missing_ok=True)
    r = score.score_performance(args.id)
    print(f"\n{perf['player_name']} / {perf['song_title']}: {r['total']} / 100")
    print(f"  words {r['words']}  timing {r['timing']}  pitch {r['pitch']}  "
          f"({r['lines_scored']} of {r['lines_total']} lines scored)")
    if r["timing_bias_s"] is not None:
        print(f"  timing bias {r['timing_bias_s']:+.2f} s (negative = early)")
    if r["pitch_offset"]:
        print(f"  pitch: {r['pitch_offset']}")
    print(f"  synced by {r['sync']['method']}: recording lags the song by {r['sync']['lag_s']} s")
    for w in r["warnings"]:
        print(f"  warning: {w}")
    if args.lines:
        for line in r["lines"]:
            val = f"{line['score']:5.1f}" if line["scored"] else "    -"
            print(f"  {line['start']:6.1f}s {val}  {line['text'][:60]}"
                  + (f"  ({line['reason']})" if not line["scored"] else ""))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m kuimba", description="Karaoke Kuimba song library")
    sub = p.add_subparsers(dest="command", required=True)

    def with_cookies(sp):
        sp.add_argument("--cookies-from-browser", type=_cookies, default=config.COOKIES_FROM_BROWSER,
                        metavar="BROWSER",
                        help="browser yt-dlp takes YouTube cookies from, or 'none' "
                             f"(default: {config.COOKIES_FROM_BROWSER or 'none'})")

    sp = sub.add_parser("add", help="add a song from a YouTube link + lyrics and process it")
    sp.add_argument("url")
    sp.add_argument("--lyrics", required=True, metavar="FILE",
                    help="lyrics text file, one sung line per line ('-' = stdin)")
    sp.add_argument("--language", required=True, help="e.g. en, sw, sheng")
    sp.add_argument("--title", help="defaults to the YouTube title")
    sp.add_argument("--artist")
    sp.add_argument("--no-process", action="store_true", help="only register it; process later with retry")
    with_cookies(sp)
    sp.set_defaults(func=cmd_add)

    sp = sub.add_parser("list", help="list songs in the library")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("show", help="show one song")
    sp.add_argument("id", type=int)
    sp.add_argument("--lrc", action="store_true", help="print the timed lyrics")
    sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("retry", help="resume processing a song from where it stopped")
    sp.add_argument("id", type=int)
    with_cookies(sp)
    sp.set_defaults(func=cmd_retry)

    sp = sub.add_parser("set-lyrics", help="replace a song's lyrics and re-align")
    sp.add_argument("id", type=int)
    sp.add_argument("lyrics", metavar="FILE")
    with_cookies(sp)
    sp.set_defaults(func=cmd_set_lyrics)

    sp = sub.add_parser("remove", help="delete a song and its audio")
    sp.add_argument("id", type=int)
    sp.add_argument("--keep-files", action="store_true")
    sp.set_defaults(func=cmd_remove)

    sp = sub.add_parser("serve", help="run the sing-along player")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--open", action="store_true", help="open it in the browser")
    sp.add_argument("--mic-port", type=int, default=8443, help="HTTPS port phones join on (default 8443)")
    sp.add_argument("--no-mics", action="store_true", help="don't accept phone mics on the network")
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("export", help="write a standalone HTML player with songs built in (no server)")
    sp.add_argument("ids", type=int, nargs="*", help="song ids (default: all ready songs)")
    sp.add_argument("-o", "--output", help="output .html (default: library/exports/...)")
    sp.add_argument("--bitrate", default="192k", help="MP3 bitrate for embedded audio (default 192k)")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("performances", help="list recorded performances and their scores")
    sp.add_argument("--limit", type=int, default=50)
    sp.set_defaults(func=cmd_performances)

    sp = sub.add_parser("score", help="score (or re-score) a recorded performance")
    sp.add_argument("id", type=int)
    sp.add_argument("--lines", action="store_true", help="show the score of every lyric line")
    sp.add_argument("--fresh", action="store_true", help="redo the voice separation as well")
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("lyrics", help="look up plain lyrics on LRCLIB (to save and edit)")
    sp.add_argument("track")
    sp.add_argument("--artist")
    sp.set_defaults(func=cmd_lyrics)

    args = p.parse_args(argv)
    args.func(args)
