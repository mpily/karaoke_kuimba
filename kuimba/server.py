"""Local web server: the stage (sing-along player), a JSON API, audio
streaming, phone-mic sessions, and a background worker for new songs.

Two listeners share one handler:
  * http://localhost:PORT        - the laptop (stage). Full access.
  * https://<lan-ip>:LAN_PORT    - phones on the Wi-Fi (self-signed cert, needed
                                   for microphone access). Only the mic page and
                                   mic API, and only with the join key from the QR code.

Stage (localhost only)
    GET  /                              home: free singing or a competition
    GET  /sing                          sing-along player
    GET  /compete                       competition stage
    GET  /api/competition               competition state
    POST /api/competition               {name, plan?} -> new competition
    POST /api/competition/plan          {plan: [{kind: solo|split, players: "all"|N, title}]}
    POST /api/competition/advance       sign-up -> picking -> round 1 -> ... -> finished
    POST /api/competition/remove        {player_id}
    POST /api/competition/settle        close the round without waiting for missing scores
    POST /api/competition/turns/<id>/start|done|skip
    GET  /media/turn/<id>               replay of a competition turn
    GET  /api/songs, /api/songs/<id>    songs
    POST /api/songs                     {url, lyrics, language, title?, artist?} -> queued
    POST /api/songs/<id>/retry
    GET  /media/<id>/<track>            original | instrumental | vocals
    GET  /api/mics                      join URL, QR code, connected phones
    POST /api/performances              {song_id, player_id} -> arms that phone
    POST /api/performances/<id>/stage   {event: playing|paused|resumed|ended|stopped|cancelled}
    GET  /api/performances              recent performances
    GET  /api/performances/<id>         one performance with its timeline and score
    POST /api/performances/<id>/score   (re)score it in the background
Both (phones need the join key: header X-Kuimba-Key or ?k=)
    GET  /mic                           phone page
    GET  /api/events?role=stage|mic&player=<id>   Server-Sent Events
    POST /api/players                   {name} -> {id, name}
    POST /api/performances/<id>/mic     {event: recording|paused|resumed|uploading|error}
    POST /api/performances/<id>/upload?ext=webm   raw audio body
    GET  /api/competition/phone?player=<id>       what the singer's phone shows
    POST /api/competition/join          {player_id}
    POST /api/competition/picks         {player_id, song_ids}
"""

import hmac
import json
import mimetypes
import os
import queue
import re
import shutil
import ssl
import subprocess
import sys
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import competition, config, db, lan, pipeline
from .session import Hub

TRACKS = {"original": "original_path", "instrumental": "instrumental_path", "vocals": "vocals_path"}
LIST_FIELDS = ("id", "title", "artist", "language", "youtube_url", "duration", "status", "error",
               "created_at", "updated_at")
MIC_HTML = config.PACKAGE_DIR / "static" / "mic.html"
HOME_HTML = config.PACKAGE_DIR / "static" / "home.html"
COMPETE_HTML = config.PACKAGE_DIR / "static" / "compete.html"
UPLOAD_EXTS = {"webm", "ogg", "m4a", "mp4", "aac", "wav"}
MAX_UPLOAD = 200 * 1024 * 1024
MAX_JSON = 1024 * 1024


class Worker:
    """Runs heavy jobs one at a time (Demucs and alignment would fight over the
    CPU): processing new songs and scoring performances. Competition takes
    are only queued once their round's singing is over (App.score_rounds)."""

    def __init__(self, on_scored=None):
        self.queue = queue.Queue()
        self.queued = set()
        self.lock = threading.Lock()
        self.on_scored = on_scored  # callback(perf_id, result or None, error or None)
        threading.Thread(target=self._run, daemon=True).start()

    def _put(self, job):
        with self.lock:
            if job in self.queued:
                return False
            self.queued.add(job)
        self.queue.put(job)
        return True

    def submit(self, song_id):
        with self.lock:
            if ("song", song_id) in self.queued:
                return
        db.update_song(song_id, status="pending", error=None)
        self._put(("song", song_id))

    def submit_score(self, perf_id):
        return self._put(("score", perf_id))

    def is_queued(self, song_id):
        with self.lock:
            return ("song", song_id) in self.queued

    def _run(self):
        while True:
            job = self.queue.get()
            kind, item_id = job
            try:
                if kind == "song":
                    pipeline.process(item_id)
                else:
                    result = run_scoring(item_id)
                    if self.on_scored:
                        self.on_scored(item_id, result, None)
            except Exception as e:
                traceback.print_exc()  # status/error already recorded in the db
                if kind == "score" and self.on_scored:
                    self.on_scored(item_id, None, str(e))
            finally:
                with self.lock:
                    self.queued.discard(job)


def run_scoring(perf_id):
    """Score in a separate, lower-priority process so the stage's playback and
    this server stay responsive while Demucs and the aligner use the CPU."""
    cmd = [sys.executable, "-m", "kuimba", "score", str(perf_id)]
    nice = (lambda: os.nice(10)) if hasattr(os, "nice") else None
    proc = subprocess.run(cmd, capture_output=True, text=True, preexec_fn=nice,
                          env={**os.environ, "KUIMBA_LIBRARY": str(config.LIBRARY_DIR)})
    perf = db.get_performance(perf_id)
    if proc.returncode != 0 or not perf["score"] or perf["status"] != "scored":
        tail = (perf["error"] or proc.stderr.strip().splitlines()[-1:] or ["scoring failed"])
        raise RuntimeError(tail if isinstance(tail, str) else tail[0])
    return json.loads(perf["score"])


class App:
    """State shared by both listeners."""

    def __init__(self, join_url=None, join_key=None):
        self.hub = Hub()
        self.worker = Worker(on_scored=self._on_scored)
        self.join_url = join_url
        self.join_key = join_key

    def _on_scored(self, perf_id, result, error):
        self.hub.scored(perf_id, result, error)
        try:
            competition.after_scoring(perf_id)  # replay of a finished competition turn
        except Exception:
            traceback.print_exc()
        self.hub.competition_changed()

    def score_rounds(self):
        """Queue the takes of every competition round whose singing is over.
        Called when a turn ends, when a take arrives, and at start-up (which
        picks up takes left unscored when the server stopped)."""
        for round_id in competition.rounds_to_score():
            for perf_id in competition.takes_to_score(round_id):
                if self.worker.submit_score(perf_id):
                    self.hub.scoring(perf_id)


def performance_dir(perf_id):
    d = config.LIBRARY_DIR / "performances" / f"{perf_id:05d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_recording(perf_id, data, ext):
    """Store the phone's upload and a mono 44.1 kHz WAV copy for scoring."""
    d = performance_dir(perf_id)
    # a WAV upload keeps its own name, so it never collides with the converted copy
    raw = d / (f"recording.{ext}" if ext != "wav" else "recording-phone.wav")
    wav = d / "recording.wav"
    tmp_raw, tmp_wav = d / f".upload-raw.{ext}", d / ".upload-converted.wav"
    tmp_raw.write_bytes(data)
    try:
        if shutil.which("ffmpeg"):  # also proves the upload is readable audio
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp_raw), "-ac", "1", "-ar", "44100",
                            "-f", "wav", str(tmp_wav)], check=True, capture_output=True)
            tmp_wav.replace(wav)
        tmp_raw.replace(raw)
    finally:
        tmp_raw.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)
    fields = {"recording_path": pipeline._rel(raw)}
    if wav.exists():
        fields["wav_path"] = pipeline._rel(wav)
    db.update_performance(perf_id, status="submitted", error=None, **fields)


def make_handler(app, is_lan=False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Kuimba/0.2"

        def log_message(self, fmt, *args):
            if not self.path.startswith(("/media/", "/api/events")):
                super().log_message(fmt, *args)

        # -- helpers ---------------------------------------------------------
        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status, message):
            self._json({"error": message}, status)

        def _html(self, path):
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self, limit):
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length > limit:
                raise ValueError("request too large")
            self._body_read = True
            return self.rfile.read(length)

        def _drain_body(self):
            """Read an unread request body before replying: closing a socket with
            unread input makes the client see a reset instead of our error."""
            if getattr(self, "_body_read", False):
                return
            self._body_read = True
            remaining = min(int(self.headers.get("Content-Length", 0) or 0), MAX_UPLOAD)
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 16, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)

        def _read_json(self):
            data = json.loads(self._read_body(MAX_JSON) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data

        def _key_ok(self, query):
            if not is_lan:
                return True
            given = self.headers.get("X-Kuimba-Key") or query.get("k", [""])[0]
            return bool(app.join_key) and hmac.compare_digest(given.encode(), app.join_key.encode())

        def _summary(self, song):
            out = {k: song[k] for k in LIST_FIELDS}
            out["queued"] = app.worker.is_queued(song["id"])
            out["tracks"] = [t for t, key in TRACKS.items()
                             if song[key] and pipeline.abs_path(song[key]).exists()]
            return out

        def _send_file(self, path):
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end, status = 0, size - 1, HTTPStatus.OK
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:  # suffix range: last N bytes
                    start = max(0, size - int(m.group(2)))
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    while length > 0:
                        data = f.read(min(1 << 16, length))
                        if not data:
                            break
                        self.wfile.write(data)
                        length -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass  # browser cancelled the request (seeking) - normal

        def _events(self, query):
            role = query.get("role", [""])[0]
            player = None
            if role == "mic":
                try:
                    player = db.get_player(int(query.get("player", [""])[0]))
                except ValueError:
                    pass
                if not player:
                    return self._error(HTTPStatus.BAD_REQUEST, "unknown player")
            elif role != "stage" or is_lan:
                return self._error(HTTPStatus.BAD_REQUEST, "bad role")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            client = app.hub.subscribe(role, player)
            try:
                hello = {"type": "hello"}
                if role == "stage":
                    hello["mics"] = app.hub.mics()
                self.wfile.write(f"data: {json.dumps(hello)}\n\n".encode())
                self.wfile.flush()
                while True:
                    try:
                        event = client.queue.get(timeout=15)
                        chunk = f"data: {json.dumps(event)}\n\n"
                    except queue.Empty:
                        chunk = ": ping\n\n"  # keep-alive; also detects closed connections
                    self.wfile.write(chunk.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
                pass
            finally:
                app.hub.unsubscribe(client)

        # -- routes ----------------------------------------------------------
        def do_GET(self):
            url = urlparse(self.path)
            path, query = url.path, parse_qs(url.query)

            if path in ("/mic", "/mic/"):
                return self._html(MIC_HTML)
            if is_lan and not path.startswith("/api/"):
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            if path == "/api/events":
                if not self._key_ok(query):
                    return self._error(HTTPStatus.FORBIDDEN, "bad join key: scan the QR code again")
                return self._events(query)
            if path == "/api/competition/phone":
                if not self._key_ok(query):
                    return self._error(HTTPStatus.FORBIDDEN, "bad join key: scan the QR code again")
                try:
                    player_id = int(query.get("player", ["0"])[0])
                except ValueError:
                    return self._error(HTTPStatus.BAD_REQUEST, "bad player id")
                return self._json(competition.phone_state(player_id))
            if is_lan:
                return self._error(HTTPStatus.NOT_FOUND, "not found")

            # ---- stage only (localhost) ----
            if path in ("/", "/index.html"):
                return self._html(HOME_HTML)
            if path in ("/sing", "/sing/"):
                return self._html(config.PLAYER_HTML)
            if path in ("/compete", "/compete/"):
                return self._html(COMPETE_HTML)
            if path == "/api/competition":
                return self._json(competition.state())
            m = re.fullmatch(r"/media/turn/(\d+)", path)
            if m:
                turn = competition.get_turn(int(m.group(1)))
                if not turn or not turn["mixdown_path"] or not pipeline.abs_path(turn["mixdown_path"]).exists():
                    return self._error(HTTPStatus.NOT_FOUND, "no replay yet")
                return self._send_file(pipeline.abs_path(turn["mixdown_path"]))
            if path == "/api/songs":
                return self._json([self._summary(s) for s in db.list_songs()])
            m = re.fullmatch(r"/api/songs/(\d+)", path)
            if m:
                song = db.get_song(int(m.group(1)))
                if not song:
                    return self._error(HTTPStatus.NOT_FOUND, "no such song")
                return self._json({**self._summary(song), "lyrics": song["lyrics"],
                                   "timed_lyrics": song["timed_lyrics"]})
            m = re.fullmatch(r"/media/(\d+)/(\w+)", path)
            if m and m.group(2) in TRACKS:
                song = db.get_song(int(m.group(1)))
                rel = song and song[TRACKS[m.group(2)]]
                if not rel or not pipeline.abs_path(rel).exists():
                    return self._error(HTTPStatus.NOT_FOUND, "track not available")
                return self._send_file(pipeline.abs_path(rel))
            if path == "/api/mics":
                return self._json({
                    "join_url": app.join_url,
                    "qr_svg": lan.qr_svg(app.join_url) if app.join_url else None,
                    "mics": app.hub.mics()})
            if path == "/api/performances":
                return self._json(db.list_performances())
            m = re.fullmatch(r"/api/performances/(\d+)", path)
            if m:
                perf = db.get_performance(int(m.group(1)))
                if not perf:
                    return self._error(HTTPStatus.NOT_FOUND, "no such performance")
                perf["timeline"] = json.loads(perf["timeline"] or "[]")
                perf["score"] = json.loads(perf["score"]) if perf["score"] else None
                return self._json(perf)
            self._error(HTTPStatus.NOT_FOUND, "not found")

        def do_POST(self):
            url = urlparse(self.path)
            path, query = url.path, parse_qs(url.query)
            self._body_read = False
            try:
                if not self._key_ok(query):
                    self._drain_body()
                    return self._error(HTTPStatus.FORBIDDEN, "bad join key: scan the QR code again")
                try:
                    return self._post(path, query)
                except KeyError as e:
                    self._drain_body()
                    return self._error(HTTPStatus.NOT_FOUND, str(e).strip("'\""))
                except (ValueError, TypeError, AttributeError, json.JSONDecodeError) as e:
                    self._drain_body()
                    return self._error(HTTPStatus.BAD_REQUEST, str(e))
            finally:
                self._drain_body()

        def _post(self, path, query):
            # ---- phones and stage ----
            if path == "/api/players":
                player = db.get_or_create_player(str(self._read_json().get("name", "")))
                return self._json({"id": player["id"], "name": player["name"]})
            if path == "/api/competition/join":
                competition.join(int(self._read_json().get("player_id")))
                app.hub.competition_changed()
                return self._json({"ok": True})
            if path == "/api/competition/picks":
                data = self._read_json()
                competition.set_picks(int(data.get("player_id")), list(data.get("song_ids") or []))
                app.hub.competition_changed()
                return self._json({"ok": True})
            m = re.fullmatch(r"/api/performances/(\d+)/mic", path)
            if m:
                data = self._read_json()
                event = data.pop("event", None)
                app.hub.mic_event(int(m.group(1)), event, **data)
                return self._json({"ok": True})
            m = re.fullmatch(r"/api/performances/(\d+)/upload", path)
            if m:
                perf_id = int(m.group(1))
                perf = db.get_performance(perf_id)
                if not perf:
                    raise KeyError("no such performance")
                if perf["status"] not in ("starting", "recording", "uploading", "failed"):
                    self._drain_body()
                    return self._error(HTTPStatus.CONFLICT, f"this performance is already {perf['status']}")
                ext = query.get("ext", ["webm"])[0].lower()
                if ext not in UPLOAD_EXTS:
                    raise ValueError(f"unsupported recording format {ext!r}")
                data = self._read_body(MAX_UPLOAD)
                if not data:
                    raise ValueError("recording is empty")
                try:
                    save_recording(perf_id, data, ext)
                except subprocess.CalledProcessError as e:
                    msg = e.stderr.decode(errors="replace").strip()[-300:]
                    db.update_performance(perf_id, status="failed", error=f"convert: {msg}")
                    app.hub.mic_event(perf_id, "error", message="could not read the recording")
                    return self._error(HTTPStatus.BAD_REQUEST, "could not read the recording")
                app.hub.submitted(perf_id)
                if perf["turn_id"]:  # competition: scored with the rest of its round
                    app.score_rounds()
                    app.hub.competition_changed()
                elif app.worker.submit_score(perf_id):
                    app.hub.scoring(perf_id)
                return self._json({"ok": True})

            if is_lan:
                return self._error(HTTPStatus.NOT_FOUND, "not found")

            # ---- stage only (localhost) ----
            if path == "/api/songs":
                data = self._read_json()
                try:
                    song_id = pipeline.add_song(
                        data.get("url", ""), data.get("lyrics", ""), data.get("language", ""),
                        title=data.get("title"), artist=data.get("artist"))
                except FileExistsError as e:
                    return self._error(HTTPStatus.CONFLICT, str(e))
                app.worker.submit(song_id)
                return self._json(self._summary(db.get_song(song_id)), HTTPStatus.CREATED)
            m = re.fullmatch(r"/api/songs/(\d+)/retry", path)
            if m:
                song_id = int(m.group(1))
                if not db.get_song(song_id):
                    raise KeyError("no such song")
                app.worker.submit(song_id)
                return self._json(self._summary(db.get_song(song_id)))
            if path == "/api/performances":
                data = self._read_json()
                ids = app.hub.start(int(data.get("song_id")), int(data.get("player_id")))
                return self._json({"id": ids[0], "ids": ids}, HTTPStatus.CREATED)
            if path.startswith("/api/competition"):
                out = self._competition_post(path)
                app.hub.competition_changed()
                return self._json(out if out is not None else competition.state())
            m = re.fullmatch(r"/api/performances/(\d+)/score", path)
            if m:
                perf = db.get_performance(int(m.group(1)))
                if not perf:
                    raise KeyError("no such performance")
                if not perf["wav_path"]:
                    raise ValueError("this performance has no recording")
                if app.worker.submit_score(perf["id"]):
                    app.hub.scoring(perf["id"])
                return self._json({"ok": True}, HTTPStatus.ACCEPTED)
            m = re.fullmatch(r"/api/performances/(\d+)/stage", path)
            if m:
                data = self._read_json()
                event = data.pop("event", None)
                app.hub.stage_event(int(m.group(1)), event, **data)
                return self._json({"ok": True})
            self._error(HTTPStatus.NOT_FOUND, "not found")

        def _competition_post(self, path):
            data = self._read_json() if int(self.headers.get("Content-Length") or 0) else {}
            if path == "/api/competition":
                competition.create(data.get("name"), data.get("plan"))
            elif path == "/api/competition/plan":
                competition.set_plan(data.get("plan"))
            elif path == "/api/competition/advance":
                competition.advance()
            elif path == "/api/competition/remove":
                competition.remove(int(data.get("player_id")))
            elif path == "/api/competition/settle":  # stop waiting for missing scores
                rounds = (competition.state() or {}).get("rounds") or []
                if not rounds:
                    raise ValueError("no round to settle")
                competition.settle_round(rounds[-1]["id"], force=True)
            else:
                m = re.fullmatch(r"/api/competition/turns/(\d+)/(start|done|skip)", path)
                if not m:
                    raise KeyError("not found")
                turn_id, action = int(m.group(1)), m.group(2)
                if action == "start":
                    return {"performances": competition.begin_turn(turn_id, app.hub)}
                if action == "done":
                    competition.end_turn(turn_id, data.get("how", "ended"))
                else:
                    competition.skip_turn(turn_id)
                app.score_rounds()
            return None

    return Handler


class LanHTTPSServer(ThreadingHTTPServer):
    """HTTPS server that does the TLS handshake in the request thread, so a
    slow or broken client can't block new connections."""

    def __init__(self, addr, handler, ctx):
        super().__init__(addr, handler)
        self.ctx = ctx

    def finish_request(self, request, client_address):
        request.settimeout(15)
        try:
            request = self.ctx.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError) as e:
            # usually the phone hasn't accepted the self-signed certificate yet
            print(f"phone {client_address[0]}: HTTPS handshake failed ({e})", flush=True)
            return
        request.settimeout(None)
        self.RequestHandlerClass(request, client_address, self)


def serve(host="127.0.0.1", port=8000, open_browser=False, lan_port=8443):
    join_url = join_key = None
    lan_server = None
    if lan_port:
        ip = lan.lan_ip()
        join_key = lan.new_join_key()
        join_url = f"https://{ip}:{lan_port}/mic#k={join_key}"
    app = App(join_url, join_key)
    app.score_rounds()

    stage = ThreadingHTTPServer((host, port), make_handler(app))
    if lan_port:
        lan_server = LanHTTPSServer(("0.0.0.0", lan_port), make_handler(app, is_lan=True),
                                    lan.ssl_context(ip))
        threading.Thread(target=lan_server.serve_forever, daemon=True).start()

    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    print(f"Karaoke Kuimba stage: {url}  (library: {config.LIBRARY_DIR})")
    if lan_port:
        print(f"Phones join at:       https://{ip}:{lan_port}/mic  (scan the QR code on the stage)")
    print("Ctrl+C to stop")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        stage.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        stage.server_close()
        if lan_server:
            lan_server.shutdown()
            lan_server.server_close()
