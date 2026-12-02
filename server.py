"""Local web server for the Sermon-Snip interface. Standard library only.

Security (this process can read files and start programs, so web pages must not be able to drive it):
 * binds to 127.0.0.1 only;
 * every API call needs the per-launch token (sent as X-Token; media URLs carry ?t=);
 * the Host header must be this server (blocks DNS-rebinding);
 * media is served only from the session's work and export folders, never from arbitrary paths.
"""
import json
import mimetypes
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import native
from session import Session, WorkflowError
import models
import image_gen

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_BODY = 1 << 20


class App:
    """Everything the request handler needs; also what tests construct."""

    def __init__(self, session, token=None, pick_file=None, pick_folder=None, open_folder=None, on_quit=None):
        self.session = session
        self.on_quit = on_quit
        self.token = token or secrets.token_urlsafe(16)
        self.pick_file = pick_file or native.pick_file
        self.pick_folder = pick_folder or native.pick_folder
        self.open_folder = open_folder or native.open_folder
        self.port = None
        # Desktop-shell hooks, set by shell.py when the WebView2 window is running
        # (None in the browser fallback, so the window routes answer "no window").
        self.window = None
        self.win_minimize = None
        self.win_toggle_maximize = None
        self.close_window = None
        self.frame_hook = None
        self.window_info = lambda: {"shell": "browser", "maximized": False}

    def quit(self):
        if self.on_quit:
            threading.Timer(0.3, self.on_quit).start()        # reply first, then stop


def _json_ok(**extra):
    return dict({"ok": True}, **extra)


def make_routes(app):
    s = app.session

    def source_file(body):
        path = body.get("path") or app.pick_file()
        if not path:
            return _json_ok(cancelled=True)
        s.load_file(path)
        return _json_ok(path=path)

    def refresh(_):
        return _json_ok(found=s.refresh_from_resolve())

    def connect(_):
        ok = s.link.connect_direct()
        if ok:
            s.refresh_from_resolve()
        return _json_ok(connected=ok, reason=s.link.reason)

    def install(_):
        import resolve_link
        dest, written = resolve_link.install_scripts()
        return _json_ok(folder=str(dest), files=written)

    def tracks(body):
        s.select_tracks([int(i) for i in body.get("audio", [])], [int(i) for i in body.get("video", [])])
        return _json_ok()

    def analyze(body):
        s.analyze(body)
        return _json_ok()

    def rerank(body):
        s.rerank(body.get("target", 60), body.get("sort_key", "score"))
        return _json_ok()

    def select(body):
        s.set_selected(body.get("ids", []))
        return _json_ok()

    def preview(body):
        s.request_preview(body["id"])
        return _json_ok()

    def cut(body):
        s.cut_in_resolve(body.get("ids"))
        return _json_ok()

    def reframe(body):
        s.reframe(body.get("ids"), body.get("options", {}))
        return _json_ok()

    def export(body):
        s.export(body.get("ids"), body.get("caption_options", {}), body.get("export_options", {}), body.get("folder") or None)
        return _json_ok()

    def export_all(body):
        s.export_all(body.get("ids"), body.get("reframe_options", {}), body.get("caption_options", {}), body.get("export_options", {}), body.get("folder") or None)
        return _json_ok()

    def adjust(body):
        s.adjust(body["id"], body.get("start"), body.get("end"), bool(body.get("reset")))
        return _json_ok()

    def captions(body):
        s.captions(body.get("ids"), body.get("options", {}))
        return _json_ok()

    def caption_preview(body):
        s.request_caption_preview(body["id"], body.get("options", {}))
        return _json_ok()

    def gemini_test(body):
        from gemini_rank import GeminiError
        try:
            names = s.test_gemini(body.get("key"))
        except GeminiError as exc:
            return {"ok": False, "error": str(exc)}
        return _json_ok(models=names[:12])

    def gemini_models(body):
        from gemini_rank import GeminiError
        try:
            names = s.gemini_models(body.get("key"))
        except GeminiError as exc:
            return {"ok": False, "error": str(exc)}
        return _json_ok(models=names)

    def gemini_key(body):
        s.set_gemini_key(body.get("key", ""))
        return _json_ok()

    def nemotron_test(body):
        from nemotron_rank import NemotronError
        try:
            names = s.test_nemotron(body.get("key"), body.get("model"))
        except NemotronError as exc:
            return {"ok": False, "error": str(exc)}
        return _json_ok(models=names[:12])

    def nemotron_models(body):
        from nemotron_rank import NemotronError
        try:
            names = s.nemotron_models(body.get("key"))
        except NemotronError as exc:
            return {"ok": False, "error": str(exc)}
        return _json_ok(models=names)

    def nemotron_key(body):
        s.set_nemotron_key(body.get("key", ""))
        return _json_ok()

    def nvidia_key(body):
        s.set_nvidia_key(body.get("key", ""))
        return _json_ok()

    def nvidia_test(body):
        try:
            names = s.test_nvidia_key(body.get("key"))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return _json_ok(models=names)

    def nvidia_models(body):
        try:
            names = image_gen.list_models(body.get("key"))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return _json_ok(models=names)

    def import_presets(body):
        path = body.get("path") or app.pick_file("Choose autosubs-presets.json")
        if path:
            s.locate_tool("autosubs_presets_path", path)
        return _json_ok(path=path, count=s.presets_info.get("user_count"))

    def pick_folder(_):
        path = app.pick_folder("Choose the export folder")
        if path:
            s.custom_export_dir = path
            s.export_dir = Path(path)
            s.bump()
        return _json_ok(path=path)

    def open_export(_):
        folder = s.export_dir or s.planned_export_dir()
        Path(folder).mkdir(parents=True, exist_ok=True)
        app.open_folder(folder)
        return _json_ok()

    def locate(body):
        path = body.get("path") or app.pick_file("Choose the program")
        if path:
            s.locate_tool(body["tool"], path)
        return _json_ok(path=path)

    def tracking_prepare(body):
        ids = body.get("ids", [])
        return _json_ok(**s.prepare_tracking(ids))

    def tracking_save(body):
        return _json_ok(**s.save_tracking(body["clip_id"], body["tracking"]))

    def tracking_get(body):
        clip_id = body.get("clip_id")
        if clip_id is None:
            return {"ok": False, "error": "clip_id required"}
        return _json_ok(tracking=s.get_tracking(clip_id))

    def dfine_status(_):
        status = models.download_status()
        # If the model file is already on disk, report ready even after a server restart
        if models.dfine_model_path():
            status["status"] = "ready"
            status["progress"] = 1.0
            status["message"] = "Model ready"
            status["error"] = None
        return _json_ok(**status)

    def dfine_download(_):
        models.ensure_dfine_model(force=False)
        return _json_ok(**models.download_status())

    def scripture_detect(body):
        return _json_ok(**s.detect_scripture(body["id"]))

    def scripture_save(body):
        return _json_ok(**s.save_scripture_sections(body["clip_id"], body["sections"]))

    def scripture_overlay(body):
        return _json_ok(**s.detect_and_overlay_scripture(body.get("ids", [])))

    def _win(name):
        def h(_):
            fn = getattr(app, name, None)
            if fn is None:
                return {"ok": False, "error": "not a native window"}
            try:
                fn()
                return _json_ok()
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        return h

    def window_close(_):
        app.quit()  # reply first, then stop the server
        if app.close_window:
            threading.Timer(0.35, app.close_window).start()  # close the window after the reply
        return _json_ok()

    def window_frame(body):
        if app.frame_hook:
            app.frame_hook(body.get("drag_h") or 44, body.get("keep") or [], body.get("sb_w"))
        return _json_ok()

    return {
        "/api/source/file": source_file, "/api/resolve/refresh": refresh, "/api/resolve/connect": connect,
        "/api/resolve/install": install, "/api/tracks": tracks, "/api/analyze": analyze, "/api/rerank": rerank,
        "/api/moments/select": select, "/api/moments/preview": preview, "/api/cut": cut, "/api/reframe": reframe,
        "/api/export": export, "/api/export_all": export_all, "/api/export/folder": pick_folder, "/api/moments/adjust": adjust,
        "/api/captions": captions, "/api/captions/preview": caption_preview, "/api/captions/thumbs": lambda _: (s.request_preset_thumbs(), _json_ok())[1],
        "/api/captions/test": lambda _: (s.run_caption_test(), _json_ok())[1], "/api/captions/presets/import": import_presets,
        "/api/verthor/gpu/check": lambda b: (s.check_verthor_gpu(force=bool(b.get("force"))), _json_ok())[1],
        "/api/verthor/gpu/enable": lambda _: (s.enable_verthor_gpu(), _json_ok())[1],
        "/api/gemini/test": gemini_test, "/api/gemini/models": gemini_models, "/api/gemini/key": gemini_key, "/api/export/open": open_export,
        "/api/nemotron/test": nemotron_test, "/api/nemotron/models": nemotron_models, "/api/nemotron/key": nemotron_key,
        "/api/nvidia/test": nvidia_test, "/api/nvidia/models": nvidia_models, "/api/nvidia/key": nvidia_key,
        "/api/import": lambda _: (s.import_to_resolve(), _json_ok())[1], "/api/cancel": lambda _: (s.cancel(), _json_ok())[1],
        "/api/gpu/check": lambda _: (s.gpu_check(), _json_ok())[1], "/api/gpu/install": lambda _: (s.gpu_install(), _json_ok())[1],
        "/api/quit": lambda _: (app.quit(), _json_ok())[1], "/api/tools/locate": locate, "/api/tools/refresh": lambda _: (s.refresh_tools(), _json_ok())[1],
        "/api/tracking/prepare": tracking_prepare, "/api/tracking/save": tracking_save, "/api/tracking/get": tracking_get,
        "/api/models/dfine/status": dfine_status, "/api/models/dfine/download": dfine_download,
        "/api/scripture/detect": scripture_detect, "/api/scripture/save": scripture_save,
        "/api/scripture/overlay": scripture_overlay,
        "/api/window/minimize": _win("win_minimize"), "/api/window/toggle_maximize": _win("win_toggle_maximize"),
        "/api/window/close": window_close, "/api/window/frame": window_frame,
    }


def make_handler(app):
    routes = make_routes(app)

    def scripture_sections_get(query):
        # GET route (query params, not a JSON body) — defined here so do_GET can reach it
        clip_id = query.get("clip_id", [None])[0]
        if clip_id is None:
            return {"ok": False, "error": "clip_id required"}
        return _json_ok(sections=app.session.get_scripture_sections(clip_id))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "SermonSnip"

        def log_message(self, *args):
            pass

        # ---- helpers
        def _host_ok(self):
            host = (self.headers.get("Host") or "").lower()
            return host in (f"127.0.0.1:{app.port}", f"localhost:{app.port}")

        def _send(self, code, body=b"", ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code, data):
            self._send(code, json.dumps(data).encode("utf-8"))

        def _token_ok(self, query):
            supplied = self.headers.get("X-Token") or (query.get("t") or [""])[0]
            return secrets.compare_digest(supplied, app.token)

        # ---- GET / HEAD
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self._host_ok():
                return self._json(403, {"error": "bad host"})
            url = urlparse(self.path)
            query = parse_qs(url.query)
            path = unquote(url.path)
            if path == "/":
                html = (WEB_DIR / "index.html").read_text(encoding="utf-8").replace("{{TOKEN}}", app.token)
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            if path in ("/app.css", "/app.js", "/sermon-snip-logo.png", "/sermon-snip-icon.png"):
                return self._send(200, (WEB_DIR / path[1:]).read_bytes(), "image/png" if path.endswith("png") else "text/css" if path.endswith("css") else "text/javascript; charset=utf-8")
            if not self._token_ok(query):
                return self._json(401, {"error": "missing or wrong token"})
            if path == "/api/state":
                data = app.session.state()
                if app.window_info:
                    data["win"] = app.window_info()
                return self._json(200, data)
            if path == "/api/scripture/sections":
                return self._json(200, scripture_sections_get(query))
            if path == "/models/dfine-nano.onnx":
                model_path = models.dfine_model_path()
                if model_path and model_path.is_file():
                    return self._send(200, model_path.read_bytes(), "application/octet-stream")
                return self._json(404, {"error": "model not found"})
            if path.startswith("/media/"):
                return self._media(path[len("/media/"):])
            return self._json(404, {"error": "not found"})

        def _media(self, rel):
            target = None
            for root in app.session.media_roots():
                candidate = (Path(root) / rel).resolve()
                try:
                    candidate.relative_to(Path(root).resolve())
                except ValueError:
                    continue
                if candidate.is_file():
                    target = candidate
                    break
            if target is None:
                return self._json(404, {"error": "no such file"})
            size = target.stat().st_size
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range")
            if rng:
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
                if m and (m.group(1) or m.group(2)):
                    if m.group(1):
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else size - 1
                    else:
                        start, end = max(0, size - int(m.group(2))), size - 1
                    if start >= size or start > end:
                        return self._send(416, b"", extra={"Content-Range": f"bytes */{size}"})
                    end, code = min(end, size - 1), 206
            length = end - start + 1
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                with open(target, "rb") as f:
                    f.seek(start)
                    left = length
                    while left > 0:
                        chunk = f.read(min(1 << 16, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass                                    # the browser closed the stream (normal while scrubbing)

        # ---- POST
        def do_POST(self):
            if not self._host_ok():
                return self._json(403, {"error": "bad host"})
            url = urlparse(self.path)
            if not self._token_ok(parse_qs(url.query)):
                return self._json(401, {"error": "missing or wrong token"})
            handler = routes.get(url.path)
            if not handler:
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    return self._json(413, {"error": "body too large"})
                body = json.loads(self.rfile.read(length) or b"{}") if length else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
            except ValueError as exc:
                return self._json(400, {"error": f"bad request: {exc}"})
            try:
                self._json(200, handler(body))
            except WorkflowError as exc:
                self._json(200, {"ok": False, "error": str(exc)})
            except KeyError as exc:
                self._json(400, {"ok": False, "error": f"missing field {exc}"})
            except Exception as exc:
                self._json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return Handler


def start(session, port=0, **kwargs):
    """Start the server in a background thread. Returns (app, httpd)."""
    app = App(session, **kwargs)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    httpd.daemon_threads = True
    app.port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True, name="http").start()
    return app, httpd


def make_session(**kwargs):
    import resolve_link
    return Session(link=resolve_link.ResolveLink(), **kwargs)
