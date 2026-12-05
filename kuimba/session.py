"""Live session between the stage (laptop player) and phone mics.

Clients hold a Server-Sent Events stream open; the hub pushes JSON events
to them. A performance runs as a handshake so recording starts before the
music:

    stage  POST /api/performances            -> mic gets "arm"
    mic    starts recording, reports "recording" -> stage gets "mic-recording"
    stage  starts the music, reports "playing" {position}
    stage  pause / resume / ended / stopped  -> mic pauses / resumes / stops + uploads
    mic    uploads the recording             -> stage gets "submitted"

Every step is logged with server time (seconds since the performance was
created) in the performance's timeline, so scoring can line the recording up
with the song.
"""

import itertools
import json
import queue
import threading
import time

from . import db

# stage events -> command forwarded to the mic
_STAGE_TO_MIC = {"paused": "pause", "resumed": "resume", "ended": "stop", "stopped": "stop",
                 "cancelled": "cancel"}
MIC_EVENTS = {"recording", "paused", "resumed", "uploading", "error"}
STAGE_EVENTS = {"playing"} | set(_STAGE_TO_MIC)


class Client:
    def __init__(self, role, player=None):
        self.role, self.player = role, player
        self.queue = queue.Queue()


class Hub:
    def __init__(self):
        self.lock = threading.Lock()
        self.clients = set()
        self.active = {}        # performance id -> player id, while their music is running
        self.t0 = {}            # performance id -> monotonic start time, for the timeline
        self._ids = itertools.count(1)

    # -- connections ---------------------------------------------------------
    def subscribe(self, role, player=None):
        client = Client(role, player)
        with self.lock:
            self.clients.add(client)
        if role == "mic":
            self._send_mics()
        return client

    def unsubscribe(self, client):
        with self.lock:
            self.clients.discard(client)
        if client.role == "mic":
            self._send_mics()

    def mics(self):
        with self.lock:
            seen = {}
            for c in self.clients:
                if c.role == "mic" and c.player:
                    seen[c.player["id"]] = {"id": c.player["id"], "name": c.player["name"]}
            busy = set(self.active.values())
        return sorted(({**m, "busy": m["id"] in busy} for m in seen.values()),
                      key=lambda m: m["name"].lower())

    def _send(self, event, role=None, player_id=None):
        with self.lock:
            targets = [c for c in self.clients
                       if (role is None or c.role == role)
                       and (player_id is None or (c.player and c.player["id"] == player_id))]
        for c in targets:
            c.queue.put(event)
        return len(targets)

    def _send_mics(self):
        self._send({"type": "mics", "mics": self.mics()}, role="stage")

    # -- performances --------------------------------------------------------
    def _log(self, perf_id, event, **data):
        perf = db.get_performance(perf_id)
        timeline = json.loads(perf["timeline"] or "[]")
        t0 = self.t0.get(perf_id)
        entry = {"event": event, "t": round(time.monotonic() - t0, 3) if t0 else None, **data}
        timeline.append(entry)
        db.update_performance(perf_id, timeline=json.dumps(timeline))

    def start(self, song_id, player_ids, turn_id=None, parts=None, clip=None):
        """Arm one phone per singer for the same playback of a song. parts maps a
        player id to the lyric lines they sing (shared songs); clip is the
        (start, end) song range played. Returns the new performance ids."""
        if isinstance(player_ids, int):
            player_ids = [player_ids]
        song = db.get_song(song_id)
        if not song or song["status"] != "ready":
            raise ValueError("song is not ready")
        if not player_ids:
            raise ValueError("no singers")
        connected = {m["id"] for m in self.mics()}
        for pid in player_ids:
            player = db.get_player(pid)
            if not player:
                raise ValueError("no such singer")
            if pid not in connected:
                raise ValueError(f"{player['name']}'s phone is not connected")
        self.cancel_active()  # one take at a time
        mode = "solo" if len(player_ids) == 1 else "split"
        perf_ids = []
        for pid in player_ids:
            lines = (parts or {}).get(pid)
            perf_id = db.create_performance(song_id, pid, mode=mode, turn_id=turn_id, lines=lines)
            with self.lock:
                self.active[perf_id] = pid
                self.t0[perf_id] = time.monotonic()
            self._log(perf_id, "created", **({"clip": list(clip)} if clip else {}))
            perf_ids.append(perf_id)
        for perf_id, pid in zip(perf_ids, player_ids):
            self._send({"type": "arm", "performance": perf_id, "title": song["title"],
                        "artist": song["artist"], "duration": (clip[1] - clip[0]) if clip else song["duration"],
                        "shared": len(player_ids) > 1, "competition": turn_id is not None},
                       role="mic", player_id=pid)
        self._send_mics()
        return perf_ids

    def cancel_active(self):
        with self.lock:
            running = list(self.active)
        for perf_id in running:
            self.stage_event(perf_id, "cancelled")

    def _check(self, perf_id):
        perf = db.get_performance(perf_id)
        if not perf:
            raise KeyError("no such performance")
        return perf

    def stage_event(self, perf_id, event, **data):
        if event not in STAGE_EVENTS:
            raise ValueError(f"unknown stage event {event!r}")
        perf = self._check(perf_id)
        self._log(perf_id, f"stage:{event}", **data)
        if event == "cancelled":
            db.update_performance(perf_id, status="cancelled")
        if event in _STAGE_TO_MIC:
            self._send({"type": _STAGE_TO_MIC[event], "performance": perf_id},
                       role="mic", player_id=perf["player_id"])
        if event in ("ended", "stopped", "cancelled"):
            self._finish(perf_id)  # the phone may still be uploading; that's fine

    def mic_event(self, perf_id, event, **data):
        if event not in MIC_EVENTS:
            raise ValueError(f"unknown mic event {event!r}")
        self._check(perf_id)
        self._log(perf_id, f"mic:{event}", **data)
        if event == "recording":
            db.update_performance(perf_id, status="recording")
        elif event == "uploading":
            db.update_performance(perf_id, status="uploading")
        elif event == "error":
            db.update_performance(perf_id, status="failed", error=str(data.get("message", ""))[:500])
            self._finish(perf_id)
        self._send({"type": f"mic-{event}", "performance": perf_id, **data}, role="stage")

    def submitted(self, perf_id):
        self._log(perf_id, "submitted")
        self._finish(perf_id)
        self._send({"type": "submitted", "performance": perf_id}, role="stage")

    def competition_changed(self):
        """Everyone re-reads the competition state."""
        self._send({"type": "competition"})

    def scoring(self, perf_id):
        self._send({"type": "scoring", "performance": perf_id}, role="stage")

    def scored(self, perf_id, result, error):
        """Called from the worker when scoring finishes (result) or fails (error)."""
        if result is None:
            self._send({"type": "score-failed", "performance": perf_id, "message": error}, role="stage")
            return
        summary = {k: result.get(k) for k in ("total", "words", "timing", "pitch", "lines_scored",
                                              "lines_total", "timing_bias_s", "pitch_offset", "warnings")}
        perf = db.get_performance(perf_id)
        self._send({"type": "scored", "performance": perf_id, "singer": perf["player_name"],
                    "title": perf["song_title"], "score": summary}, role="stage")
        self._send({"type": "scored", "performance": perf_id, "score": summary},
                   role="mic", player_id=perf["player_id"])

    def _finish(self, perf_id):
        with self.lock:
            self.active.pop(perf_id, None)
        self._send_mics()
