"""Karaoke competitions.

    signup   singers join from their phones
    picking  each singer picks up to MAX_PICKS songs (on the phone)
    running  rounds, each made of turns (one playback of one song on the stage):
               solo   every singer sings a song on their own
               split  singers share a song ("pass the mic", 1v1v1...): the lines
                      are dealt out in blocks, every phone records the whole
                      song, and each singer is scored on their own lines only.
                      More than GROUP_MAX singers are split into groups.
             A round's settings name who takes part: everyone, or the top N so
             far (e.g. a final for the top 2). Turns are generated when the
             round starts, so later rounds can depend on the standings.
    finished

Each round ranks its singers by score and gives points (most to the winner);
the standings add the points up, with the total of scores as a tie-break.
Songs longer than MAX_CLIP seconds are clipped to a section that starts just
before the first lyric line and ends on a line boundary.
"""

import json
import random

from . import config, db, pipeline
from .lrc import parse_enhanced_lrc

MAX_PICKS = 3
MAX_CLIP = 180.0
GROUP_MAX = 4
MAX_ROUNDS = 10
KINDS = {"solo": "Solo battles", "split": "Pass the mic"}
DEFAULT_PLAN = [
    {"kind": "solo", "players": "all", "title": "Solo battles"},
    {"kind": "split", "players": "all", "title": "Pass the mic"},
    {"kind": "split", "players": 2, "title": "The final"},
]
# a performance is settled when no score is still to come for it
_SETTLED = ("scored", "failed", "cancelled")


def _now():
    return db._now()


def _loads(text, default=None):
    return json.loads(text) if text else default


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------
def current():
    """The most recent competition (finished ones stay current until a new one starts)."""
    with db.connect() as c:
        row = c.execute("SELECT * FROM competitions ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def _require(status=None):
    comp = current()
    if comp is None or comp["status"] == "finished" and status != "finished":
        raise ValueError("no competition is running: start one on the stage")
    if status and comp["status"] not in (status if isinstance(status, tuple) else (status,)):
        raise ValueError(f"the competition is in the {comp['status']} stage")
    return comp


def _competitors(comp_id):
    with db.connect() as c:
        rows = c.execute(
            "SELECT k.player_id, k.picks, p.name FROM competitors k JOIN players p ON p.id = k.player_id"
            " WHERE k.competition_id = ? ORDER BY k.joined_at, k.player_id", (comp_id,)).fetchall()
    return [{"id": r["player_id"], "name": r["name"], "picks": _loads(r["picks"], [])} for r in rows]


def _rounds(comp_id):
    with db.connect() as c:
        rows = c.execute("SELECT * FROM rounds WHERE competition_id = ? ORDER BY idx", (comp_id,)).fetchall()
    return [dict(r) for r in rows]


def get_turn(turn_id):
    with db.connect() as c:
        row = c.execute(
            "SELECT t.*, r.competition_id, r.kind, r.status AS round_status FROM turns t"
            " JOIN rounds r ON r.id = t.round_id WHERE t.id = ?", (turn_id,)).fetchone()
    return dict(row) if row else None


def _turns(round_id):
    with db.connect() as c:
        rows = c.execute("SELECT * FROM turns WHERE round_id = ? ORDER BY idx", (round_id,)).fetchall()
    return [dict(r) for r in rows]


def _set_turn(turn_id, **fields):
    cols = ", ".join(f"{k} = ?" for k in fields)
    with db.connect() as c:
        c.execute(f"UPDATE turns SET {cols} WHERE id = ?", (*fields.values(), turn_id))


def turn_performances(turn_id):
    """The latest take of each singer in a turn: {player_id: performance}."""
    with db.connect() as c:
        rows = c.execute("SELECT * FROM performances WHERE turn_id = ? ORDER BY id", (turn_id,)).fetchall()
    latest = {}
    for r in rows:
        latest[r["player_id"]] = dict(r)
    return latest


def _settled(perf):
    if perf["status"] in _SETTLED:
        return True
    # scoring failed: the recording is kept as submitted, with the error noted
    return perf["status"] == "submitted" and (perf["error"] or "").startswith("scoring:")


# ---------------------------------------------------------------------------
# Setting up
# ---------------------------------------------------------------------------
def check_plan(plan):
    if not isinstance(plan, list) or not 1 <= len(plan) <= MAX_ROUNDS:
        raise ValueError(f"a competition needs 1 to {MAX_ROUNDS} rounds")
    out = []
    for r in plan:
        kind = r.get("kind")
        if kind not in KINDS:
            raise ValueError(f"unknown round type {kind!r}")
        players = r.get("players", "all")
        if players != "all":
            players = int(players)
            if players < 1:
                raise ValueError("a round needs at least one singer")
        title = " ".join(str(r.get("title") or KINDS[kind]).split())[:40]
        out.append({"kind": kind, "players": players, "title": title})
    return out


def create(name, plan=None):
    """Start a new competition (an unfinished earlier one is closed)."""
    name = " ".join(str(name or "").split())[:60] or "Karaoke battle"
    plan = check_plan(plan or DEFAULT_PLAN)
    now = _now()
    with db.connect() as c:
        c.execute("UPDATE competitions SET status = 'finished', updated_at = ? WHERE status != 'finished'", (now,))
        cur = c.execute("INSERT INTO competitions (name, status, plan, created_at, updated_at)"
                        " VALUES (?, 'signup', ?, ?, ?)", (name, json.dumps(plan), now, now))
        return cur.lastrowid


def set_plan(plan):
    comp = _require(("signup", "picking"))
    with db.connect() as c:
        c.execute("UPDATE competitions SET plan = ?, updated_at = ? WHERE id = ?",
                  (json.dumps(check_plan(plan)), _now(), comp["id"]))


def join(player_id):
    comp = _require(("signup", "picking"))
    if not db.get_player(player_id):
        raise ValueError("no such singer")
    with db.connect() as c:
        c.execute("INSERT OR IGNORE INTO competitors (competition_id, player_id, joined_at) VALUES (?, ?, ?)",
                  (comp["id"], player_id, _now()))


def remove(player_id):
    comp = _require(("signup", "picking"))
    with db.connect() as c:
        c.execute("DELETE FROM competitors WHERE competition_id = ? AND player_id = ?", (comp["id"], player_id))


def set_picks(player_id, song_ids):
    comp = _require(("signup", "picking"))
    if not any(p["id"] == player_id for p in _competitors(comp["id"])):
        raise ValueError("sign up for the competition first")
    picks = []
    for sid in song_ids:
        sid = int(sid)
        song = db.get_song(sid)
        if not song or song["status"] != "ready":
            raise ValueError("that song is not available")
        if sid not in picks:
            picks.append(sid)
    if len(picks) > MAX_PICKS:
        raise ValueError(f"pick at most {MAX_PICKS} songs")
    with db.connect() as c:
        c.execute("UPDATE competitors SET picks = ? WHERE competition_id = ? AND player_id = ?",
                  (json.dumps(picks), comp["id"], player_id))


def _set_status(comp_id, status):
    with db.connect() as c:
        c.execute("UPDATE competitions SET status = ?, updated_at = ? WHERE id = ?", (status, _now(), comp_id))


# ---------------------------------------------------------------------------
# Songs: clips and parts
# ---------------------------------------------------------------------------
def _song_lines(song):
    return parse_enhanced_lrc(song["timed_lyrics"] or "")


def clip_range(song, max_len=MAX_CLIP):
    """(start, end) seconds of the song to play: all of it if it fits in
    max_len, else from just before the first line to the end of the last line
    that fits (plus a short tail)."""
    lines = _song_lines(song)
    duration = song["duration"] or (lines[-1][-1]["end"] + 5 if lines else max_len)
    if duration <= max_len or not lines:
        return 0.0, float(min(duration, max_len) if not lines else duration)
    first = lines[0][0]["start"]
    start = max(0.0, first - 4.0)
    if first - start > 0 and start + max_len > duration:
        start = max(0.0, duration - max_len)
    limit = start + max_len - 2.0
    last_end = None
    for line in lines:
        if line[0]["start"] >= start and line[-1]["end"] <= limit:
            last_end = line[-1]["end"]
    end = min(duration, (last_end + 2.0) if last_end else start + max_len)
    return round(start, 2), round(end, 2)


def lines_in(song, start, end):
    return [i for i, line in enumerate(_song_lines(song))
            if line[0]["start"] >= start - 0.05 and line[-1]["end"] <= end + 0.05]


def assign_parts(song, start, end, player_ids, rotations=3, gap=1.5):
    """Deal the clip's lyric lines out in turns: blocks of consecutive lines of
    similar length (each singer gets about `rotations` blocks), broken at
    pauses where possible, handed out in rotation."""
    lines = _song_lines(song)
    idx = lines_in(song, start, end)
    total = sum(len(lines[i]) for i in idx)
    target = min(40, max(8, total / (len(player_ids) * rotations)))
    blocks, block, words = [], [], 0
    for i in idx:
        if block:
            pause = lines[i][0]["start"] - lines[block[-1]][-1]["end"] > gap
            if words >= target or (pause and words >= 0.6 * target):
                blocks.append(block)
                block, words = [], 0
        block.append(i)
        words += len(lines[i])
    if block:
        if blocks and words < 0.4 * target:  # a short tail joins the last block
            blocks[-1] += block
        else:
            blocks.append(block)
    parts = {pid: [] for pid in player_ids}
    for n, b in enumerate(blocks):
        parts[player_ids[n % len(player_ids)]] += b
    return parts


# ---------------------------------------------------------------------------
# Rounds and turns
# ---------------------------------------------------------------------------
def _ready_songs():
    return [s for s in db.list_songs() if s["status"] == "ready"]


def _used_songs(comp_id):
    with db.connect() as c:
        rows = c.execute("SELECT t.song_id, t.players FROM turns t JOIN rounds r ON r.id = t.round_id"
                         " WHERE r.competition_id = ? AND t.status != 'skipped'", (comp_id,)).fetchall()
    return [(r["song_id"], _loads(r["players"], [])) for r in rows]


def _pick_song(rng, candidates, used, ready_ids):
    for sid in candidates:
        if sid in ready_ids and sid not in used:
            return sid
    fresh = [s for s in ready_ids if s not in used]
    if fresh:
        return rng.choice(fresh)
    if not ready_ids:
        raise ValueError("there are no ready songs in the library")
    return rng.choice(ready_ids)


def _plan_round(comp, idx):
    """Create round idx and its turns. Returns the round id."""
    plan = _loads(comp["plan"])[idx]
    everyone = _competitors(comp["id"])
    if plan["players"] == "all":
        players = [p["id"] for p in everyone]
    else:
        ranked = [s["player_id"] for s in standings(comp["id"])]
        players = ranked[: plan["players"]]
    if not players:
        raise ValueError("nobody has signed up")
    picks = {p["id"]: p["picks"] for p in everyone}
    rng = random.Random(comp["id"] * 1000 + idx)
    order = players[:]
    rng.shuffle(order)
    ready = {s["id"]: s for s in _ready_songs()}
    ready_ids = sorted(ready)
    used_by = _used_songs(comp["id"])
    used = {sid for sid, _ in used_by}

    if plan["kind"] == "solo" or len(order) == 1:
        groups = [[p] for p in order]
    else:
        n_groups = -(-len(order) // GROUP_MAX)
        groups = [order[i::n_groups] for i in range(n_groups)]

    turns = []
    for group in groups:
        if len(group) == 1:
            sung_by_me = {sid for sid, who in used_by if group[0] in who}
            candidates = [s for s in picks.get(group[0], []) if s not in sung_by_me]
        else:  # the song most of the group picked, earlier picks first
            votes = {}
            for p in group:
                for rank, sid in enumerate(picks.get(p, [])):
                    votes.setdefault(sid, [0, 0])
                    votes[sid][0] -= 1
                    votes[sid][1] += rank
            candidates = sorted(votes, key=lambda s: tuple(votes[s]))
        sid = _pick_song(rng, candidates, used, ready_ids)
        used.add(sid)
        song = db.get_song(sid)
        start, end = clip_range(song)
        parts = assign_parts(song, start, end, group) if len(group) > 1 else None
        turns.append((sid, group, start, end, parts))

    with db.connect() as c:
        cur = c.execute("INSERT INTO rounds (competition_id, idx, kind, title, players, status)"
                        " VALUES (?, ?, ?, ?, ?, 'running')",
                        (comp["id"], idx, plan["kind"], plan["title"], json.dumps(players)))
        round_id = cur.lastrowid
        for n, (sid, group, start, end, parts) in enumerate(turns):
            c.execute("INSERT INTO turns (round_id, idx, song_id, players, clip_start, clip_end, parts)"
                      " VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (round_id, n, sid, json.dumps(group), start, end,
                       json.dumps({str(k): v for k, v in parts.items()}) if parts else None))
    return round_id


def advance():
    """Move the competition on: sign-up -> picking -> first round; after a
    round's results, to the next round or the end."""
    comp = _require()
    if comp["status"] == "signup":
        if not _competitors(comp["id"]):
            raise ValueError("nobody has signed up yet")
        _set_status(comp["id"], "picking")
    elif comp["status"] == "picking":
        if not _competitors(comp["id"]):
            raise ValueError("nobody has signed up yet")
        _plan_round(comp, 0)
        _set_status(comp["id"], "running")
    elif comp["status"] == "running":
        rounds = _rounds(comp["id"])
        last = rounds[-1]
        if last["status"] != "done":
            settle_round(last["id"])
        if len(rounds) < len(_loads(comp["plan"])):
            _plan_round(comp, len(rounds))
        else:
            _set_status(comp["id"], "finished")


def takes_to_score(round_id):
    """Competition takes are scored together once the round's singing is over,
    so the laptop's CPU stays free for playback while people sing. Returns the
    ids of the latest takes still waiting, or [] while turns are left to sing."""
    turns = _turns(round_id)
    if any(t["status"] in ("pending", "live") for t in turns):
        return []
    return [p["id"] for t in turns if t["status"] == "sung"
            for p in turn_performances(t["id"]).values()
            # "scoring" too: a take cut off mid-scoring (server stopped) starts over
            if p["status"] in ("submitted", "scoring") and p["wav_path"] and not p["error"]]


def rounds_to_score():
    """Rounds of the current competition whose singing is over but which are not closed."""
    comp = current()
    if not comp or comp["status"] != "running":
        return []
    return [r["id"] for r in _rounds(comp["id"]) if r["status"] != "done"]


def settle_round(round_id, force=False):
    """Close a round once every turn is sung (or skipped) and scored.
    force=True stops waiting for scores still missing (they count as 0)."""
    turns = _turns(round_id)
    if any(t["status"] in ("pending", "live") for t in turns):
        raise ValueError("this round still has songs to sing")
    if not force:
        for t in turns:
            if t["status"] == "sung" and not all(_settled(p) for p in turn_performances(t["id"]).values()):
                raise ValueError("still waiting for scores")
    with db.connect() as c:
        c.execute("UPDATE rounds SET status = 'done' WHERE id = ?", (round_id,))


def begin_turn(turn_id, hub):
    """Arm the turn's phones. Returns the performance ids."""
    turn = get_turn(turn_id)
    if turn is None:
        raise KeyError("no such turn")
    if turn["round_status"] != "running" or turn["status"] not in ("pending", "live", "sung"):
        raise ValueError("this turn is over")
    players = _loads(turn["players"])
    parts = {int(k): v for k, v in _loads(turn["parts"], {}).items()} or None
    perf_ids = hub.start(turn["song_id"], players, turn_id=turn_id, parts=parts,
                         clip=(turn["clip_start"], turn["clip_end"]))
    _set_turn(turn_id, status="live")
    return perf_ids


def end_turn(turn_id, how):
    """The stage finished playing the turn: 'ended' (sung) or 'cancelled' (back to pending)."""
    turn = get_turn(turn_id)
    if turn is None:
        raise KeyError("no such turn")
    _set_turn(turn_id, status="sung" if how == "ended" else "pending")


def skip_turn(turn_id):
    if get_turn(turn_id) is None:
        raise KeyError("no such turn")
    _set_turn(turn_id, status="skipped")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def _perf_summary(perf):
    score = _loads(perf["score"])
    out = {"id": perf["id"], "player_id": perf["player_id"], "status": perf["status"],
           "settled": _settled(perf), "total": None}
    if score:
        out.update({k: score.get(k) for k in ("total", "words", "timing", "pitch", "timing_bias_s",
                                              "pitch_offset", "lines_scored", "lines_total")})
    return out


def round_results(round_id, players):
    """Ranking of one round: [{player_id, score, points, rank}], best first."""
    scores = {p: [] for p in players}
    for t in _turns(round_id):
        if t["status"] == "skipped":
            continue
        perfs = turn_performances(t["id"])
        for p in _loads(t["players"]):
            perf = perfs.get(p)
            score = _loads(perf["score"]) if perf else None
            scores.setdefault(p, []).append(score["total"] if score else 0.0)
    avg = {p: (sum(v) / len(v) if v else 0.0) for p, v in scores.items()}
    order = sorted(avg, key=lambda p: -avg[p])
    out, n = [], len(order)
    for i, p in enumerate(order):
        rank = next(j for j, q in enumerate(order) if avg[q] == avg[p]) + 1  # ties share a place
        out.append({"player_id": p, "score": round(avg[p], 1), "rank": rank,
                    "points": (n - rank + 1) if avg[p] > 0 else 0})
    return out


def standings(comp_id):
    """Overall table from the finished rounds, best first."""
    names = {p["id"]: p["name"] for p in _competitors(comp_id)}
    table = {p: {"player_id": p, "name": names[p], "points": 0, "total_score": 0.0, "rounds": 0} for p in names}
    for r in _rounds(comp_id):
        if r["status"] != "done":
            continue
        for res in round_results(r["id"], _loads(r["players"])):
            row = table.get(res["player_id"])
            if row:
                row["points"] += res["points"]
                row["total_score"] = round(row["total_score"] + res["score"], 1)
                row["rounds"] += 1
    return sorted(table.values(), key=lambda r: (-r["points"], -r["total_score"], r["name"].lower()))


def state():
    """Everything the stage needs to draw the competition."""
    comp = current()
    if comp is None:
        return None
    people = _competitors(comp["id"])
    names = {p["id"]: p["name"] for p in people}
    songs = {s["id"]: s for s in db.list_songs()}

    def song_info(sid):
        s = songs.get(sid) or {}
        return {"id": sid, "title": s.get("title"), "artist": s.get("artist"), "duration": s.get("duration")}

    rounds = []
    for r in _rounds(comp["id"]):
        players = _loads(r["players"])
        turns = []
        for t in _turns(r["id"]):
            perfs = turn_performances(t["id"])
            turns.append({
                "id": t["id"], "idx": t["idx"], "status": t["status"], "song": song_info(t["song_id"]),
                "players": [{"id": p, "name": names.get(p, "?")} for p in _loads(t["players"])],
                "clip": [t["clip_start"], t["clip_end"]],
                "parts": _loads(t["parts"]),
                "performances": [_perf_summary(perfs[p]) for p in _loads(t["players"]) if p in perfs],
                "replay": bool(t["mixdown_path"]),
            })
        sung = [t for t in turns if t["status"] == "sung"]
        waiting = sum(1 for t in sung for p in t["performances"] if not p["settled"])
        results = round_results(r["id"], players)
        for res in results:
            res["name"] = names.get(res["player_id"], "?")
        rounds.append({"id": r["id"], "idx": r["idx"], "kind": r["kind"], "title": r["title"],
                       "status": r["status"], "players": players, "turns": turns,
                       "scores_pending": waiting, "results": results})
    return {
        "id": comp["id"], "name": comp["name"], "status": comp["status"], "plan": _loads(comp["plan"]),
        "max_picks": MAX_PICKS, "max_clip": MAX_CLIP, "kinds": KINDS,
        "players": [{**p, "picks": [song_info(s) for s in p["picks"]]} for p in people],
        "songs": [song_info(s["id"]) for s in _ready_songs()],
        "rounds": rounds, "standings": standings(comp["id"]),
    }


def phone_state(player_id):
    """What a singer's phone shows: no other singers' details beyond names and points."""
    comp = current()
    if comp is None:
        return {"status": "none"}
    people = _competitors(comp["id"])
    me = next((p for p in people if p["id"] == player_id), None)
    rounds = _rounds(comp["id"])
    table = standings(comp["id"])
    place = next((i + 1 for i, r in enumerate(table) if r["player_id"] == player_id), None)
    return {
        "id": comp["id"], "name": comp["name"], "status": comp["status"], "max_picks": MAX_PICKS,
        "joined": me is not None, "picks": me["picks"] if me else [],
        "players": [p["name"] for p in people],
        "songs": [{"id": s["id"], "title": s["title"], "artist": s["artist"], "duration": s["duration"]}
                  for s in _ready_songs()],
        "round": ({"title": rounds[-1]["title"], "idx": rounds[-1]["idx"], "count": len(_loads(comp["plan"]))}
                  if rounds else None),
        "place": place, "points": next((r["points"] for r in table if r["player_id"] == player_id), 0),
    }


# ---------------------------------------------------------------------------
# Replays: rearrange the singers' recordings into one track
# ---------------------------------------------------------------------------
def build_mixdown(turn_id, log=print):
    """Once all of a turn's takes are scored, mix each singer's separated voice
    (only their own lines, for shared songs) over the instrumental clip.
    Saved as library/competitions/<id>/turn-<id>.mp3."""
    import shutil
    import subprocess

    import librosa
    import numpy as np
    import soundfile as sf
    from scipy.signal import fftconvolve

    turn = get_turn(turn_id)
    perfs = [p for p in turn_performances(turn_id).values() if p["status"] == "scored"]
    if not perfs:
        return None
    song = db.get_song(turn["song_id"])
    sr = 44100
    start, end = turn["clip_start"], turn["clip_end"]
    music, _ = librosa.load(str(pipeline.abs_path(song["instrumental_path"])), sr=sr, mono=True,
                            offset=start, duration=end - start)
    n = len(music)
    mix = music * 0.55
    lines = _song_lines(song)
    ramp = np.hanning(int(0.12 * sr))
    ramp /= ramp.sum()
    for perf in perfs:
        score = _loads(perf["score"])
        voice_path = pipeline.abs_path(perf["wav_path"]).parent / "voice.wav"
        if not voice_path.exists():
            continue
        voice, _ = librosa.load(str(voice_path), sr=sr, mono=True)
        # song position p was recorded at lag + (p - pos0)
        r0 = int(round((score["sync"]["lag_s"] + start - score["played"][0]) * sr))
        seg = np.zeros(n, dtype=np.float32)
        a, b = max(0, -r0), min(n, len(voice) - r0)
        if b > a:
            seg[a:b] = voice[a + r0: b + r0]
        mask = np.ones(n, dtype=np.float32)
        if perf["lines"]:
            mask[:] = 0
            for i in _loads(perf["lines"]):
                if i < len(lines):
                    s0 = int(max(0, (lines[i][0]["start"] - 0.25 - start) * sr))
                    s1 = int(min(n, (lines[i][-1]["end"] + 0.6 - start) * sr))
                    mask[s0:s1] = 1
            mask = np.clip(fftconvolve(mask, ramp, mode="same"), 0, 1).astype(np.float32)
        sung = seg[mask > 0.5]
        rms = float(np.sqrt(np.mean(sung ** 2))) if len(sung) else 0.0
        gain = min(0.12 / rms, 8.0) if rms > 1e-4 else 0.0
        mix += seg * mask * gain
    fade = min(int(1.5 * sr), n // 4)
    if fade:
        mix[:fade] *= np.linspace(0, 1, fade)
        mix[-fade:] *= np.linspace(1, 0, fade)
    peak = float(np.max(np.abs(mix))) if n else 0.0
    if peak > 0.97:
        mix *= 0.97 / peak

    out_dir = config.LIBRARY_DIR / "competitions" / f"{turn['competition_id']:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"turn-{turn_id:05d}.wav"
    sf.write(str(wav), mix, sr)
    out = wav
    if shutil.which("ffmpeg"):
        mp3 = wav.with_suffix(".mp3")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-b:a", "160k", str(mp3)],
                       check=True, capture_output=True)
        wav.unlink()
        out = mp3
    _set_turn(turn_id, mixdown_path=pipeline._rel(out))
    log(f"replay for turn {turn_id}: {out}")
    return out


def after_scoring(perf_id, log=print):
    """Called when a take's scoring finished: build the turn's replay once all its takes are settled."""
    perf = db.get_performance(perf_id)
    if not perf or not perf["turn_id"]:
        return
    turn = get_turn(perf["turn_id"])
    if turn["status"] == "sung" and all(_settled(p) for p in turn_performances(turn["id"]).values()):
        build_mixdown(turn["id"], log)
