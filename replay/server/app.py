"""HTTP layer: routes, validation, static files with byte ranges, uploads."""

from __future__ import annotations

import csv
import gzip
import io
import ipaddress
import json
import logging
import mimetypes
import os
import re
import shutil
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import ValidationError

from replay import __version__
from replay.server import schemas
from replay.server.jobs import DETECTION_WEIGHTS, JobRunner
from replay.server.matches import SAMPLE_ID, AnalysisUnavailable, MatchLibrary
from replay.server.store import Conflict, NotFound, Store, new_id

logger = logging.getLogger(__name__)

MAX_JSON = 1024 * 1024
MAX_UPLOAD = 4 * 1024 ** 3
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
WORKSPACE_KEYS = {"teams", "preferences"}
MATCH_ID = re.compile(r"[A-Za-z0-9_-]{1,120}")
CHUNK = 1024 * 1024


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.status, self.body = status, {"error": {"code": code, "message": message, **extra}}


class Application:
    """Everything a request needs. Holds no per-request state."""

    def __init__(self, root: Path, data_dir: Path):
        self.root, self.data_dir = root.resolve(), data_dir.resolve()
        self.uploads_dir = self.data_dir / "matches"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.data_dir / "replay.db")
        self.library = MatchLibrary(self.root, self.uploads_dir)
        self.jobs = JobRunner(self.store, self.root, self.uploads_dir)
        viewer = self.root / "viewer"
        self.static = {
            "ui-a": viewer / "ui-a", "ui-b": viewer / "ui-b", "shared": viewer / "shared",
            "viewer-3d": viewer / "tactical-3d" / "dist",
        }

    # -- matches ------------------------------------------------------------
    def require_match(self, match_id: str) -> None:
        if match_id != SAMPLE_ID:
            self.store.get_upload(match_id)

    def match(self, match_id: str, upload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        analysed = self.library.has_analysis(match_id)
        media = {key: f"/api/matches/{match_id}/media/{key}" for key in self.library.media(match_id)}
        if match_id == SAMPLE_ID:
            data = self.library.analysis(match_id) if analysed else None
            return {
                "id": SAMPLE_ID, "title": "Sample match", "origin": "bundled", "team": None, "competition": None,
                "created_at": None, "status": "ready" if analysed else "failed", "analysis_available": analysed,
                "metadata": {"duration_ms": data.duration_ms, "fps": data.fps} if data else None, "media": media, "job": None,
            }
        upload = upload or self.store.get_upload(match_id)
        job = self.store.job_for_match(match_id)
        status = "ready" if analysed else {
            "queued": "queued", "running": "processing", "failed": "failed", "cancelled": "cancelled",
        }.get(job["status"] if job else "", "video_only")
        return {**{k: upload[k] for k in ("id", "title", "team", "competition", "created_at", "metadata", "file_name", "size_bytes")},
                "origin": "upload", "status": status, "analysis_available": analysed, "media": media, "job": job}

    def matches(self) -> List[Dict[str, Any]]:
        return [self.match(u["id"], u) for u in self.store.list_uploads()] + [self.match(SAMPLE_ID)]

    def events(self, match_id: str) -> List[Dict[str, Any]]:
        """Pipeline output joined with the coach's verdict. The pipeline's own
        answer is always kept next to it."""
        self.require_match(match_id)
        reviews = self.store.reviews(match_id)
        return [{**event, "review": reviews.get(event["event_id"]),
                 "review_state": reviews[event["event_id"]]["verdict"] if event["event_id"] in reviews else "candidate"}
                for event in self.library.analysis(match_id).events]

    def alerts(self) -> List[Dict[str, Any]]:
        out = []
        for match in self.matches():
            job = match["job"]
            if match["status"] == "failed" and job:
                out.append({"level": "error", "title": f"{match['title']} failed", "detail": job["error"], "match_id": match["id"], "at": job["updated_at"]})
            elif match["status"] in ("queued", "processing"):
                out.append({"level": "info", "title": f"{match['title']} is processing", "detail": None, "match_id": match["id"], "at": job["updated_at"]})
            elif match["status"] == "video_only":
                out.append({"level": "warning", "title": f"{match['title']} needs analysis", "detail": "The video is ready to watch. Player tracking has not been run.", "match_id": match["id"], "at": match["created_at"]})
            if match["analysis_available"]:
                for event in self.events(match["id"]):
                    if event["flagged"] and event["review_state"] == "candidate":
                        out.append({"level": "review", "title": f"{event['actor'] or 'A player'}: {event['action'].lower()} to review",
                                    "detail": f"{match['title']} at {event['timestamp_ms'] / 1000:.2f} s", "match_id": match["id"],
                                    "event_id": event["event_id"], "at": None})
        return out

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok", "version": __version__,
            "capabilities": {
                "sample_analysis": self.library.has_analysis(SAMPLE_ID),
                "viewer_3d": (self.static["viewer-3d"] / "index.html").is_file(),
                "tracking_weights": all((self.root / name).exists() for name in DETECTION_WEIGHTS),
            },
        }


Handler = Callable[..., Any]


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "RePlay"
    sys_version = ""
    app: Application

    # -- plumbing -----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("%s %s", self.address_string(), fmt % args)

    def do_GET(self) -> None: self._handle("GET")
    def do_HEAD(self) -> None: self._handle("GET")
    def do_POST(self) -> None: self._handle("POST")
    def do_PUT(self) -> None: self._handle("PUT")
    def do_PATCH(self) -> None: self._handle("PATCH")
    def do_DELETE(self) -> None: self._handle("DELETE")

    def _handle(self, method: str) -> None:
        self._body_read = False
        url = urlsplit(self.path)
        self.query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            self._check_caller(method)
            if url.path.startswith("/api/"):
                self._api(method, unquote(url.path))
            elif method == "GET":
                self._static(unquote(url.path))
            else:
                raise ApiError(405, "method_not_allowed", "Only the API accepts changes.")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser moved on, usually a video seek
        except ApiError as error:
            self._json(error.status, error.body)
        except Conflict as error:
            self._json(409, {"error": {"code": "version_conflict", "message": "This changed somewhere else. The latest copy is included."}, "current": error.current})
        except AnalysisUnavailable as error:
            self._json(404, {"error": {"code": "analysis_unavailable", "message": str(error)}})
        except NotFound as error:
            self._json(404, {"error": {"code": "not_found", "message": f"Not found: {error}"}})
        except ValidationError as error:
            details = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in error.errors()]
            self._json(422, {"error": {"code": "invalid", "message": "Some fields are not valid.", "details": details}})
        except Exception:
            logger.exception("%s %s", method, self.path)
            self._json(500, {"error": {"code": "server_error", "message": "The server hit an unexpected problem. Its log has the details."}})

    def _check_caller(self, method: str) -> None:
        """The server has no login, so it must not be reachable from another site.
        A foreign Host is DNS rebinding; a foreign Origin is a cross-site write."""
        host = (self.headers.get("Host") or "").strip()
        name = host.rsplit(":", 1)[0].strip("[]").lower() if not host.endswith("]") else host.strip("[]")
        if name not in self.server.allowed_hosts:  # type: ignore[attr-defined]
            raise ApiError(403, "forbidden_host", "Open RE:PLAY with the address the server printed.")
        origin = self.headers.get("Origin")
        if method != "GET" and origin and urlsplit(origin).netloc != host:
            raise ApiError(403, "forbidden_origin", "Changes are only accepted from RE:PLAY's own pages.")

    def _json(self, status: int, body: Any) -> None:
        data = json.dumps(body, separators=(",", ":")).encode()
        headers = {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"}
        if len(data) > 2048 and "gzip" in self.headers.get("Accept-Encoding", ""):
            data, headers["Content-Encoding"] = gzip.compress(data, 5), "gzip"
        self._send(status, data, headers)

    def _send(self, status: int, data: bytes, headers: Dict[str, str]) -> None:
        if not self._body_read and int(self.headers.get("Content-Length") or 0) > 0:
            self.close_connection = True  # an unread body would be parsed as the next request
        self.send_response(status)
        for key, value in {**headers, "Content-Length": str(len(data)), "X-Content-Type-Options": "nosniff"}.items():
            self.send_header(key, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _length(self, limit: int) -> int:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            raise ApiError(400, "bad_length", "The request size is not valid.")
        if length > limit:
            raise ApiError(413, "too_large", f"The limit is {limit // 1024 ** 2} MB.")
        return length

    def _body(self, model: Any) -> Any:
        raw = self.rfile.read(self._length(MAX_JSON))
        self._body_read = True
        try:
            data = json.loads(raw or b"{}")
        except ValueError:
            raise ApiError(400, "bad_json", "The request is not valid JSON.") from None
        if not isinstance(data, dict):
            raise ApiError(400, "bad_json", "The request must be a JSON object.")
        return model(**data)

    def _int(self, name: str, default: Optional[int] = None) -> Optional[int]:
        if name not in self.query:
            return default
        try:
            return int(self.query[name])
        except ValueError:
            raise ApiError(422, "invalid", f"{name} must be a whole number.") from None

    # -- API ----------------------------------------------------------------
    def _api(self, method: str, path: str) -> None:
        allowed = set()
        for verb, pattern, handler in ROUTES:
            found = pattern.fullmatch(path)
            if found and verb == method:
                result = handler(self, **found.groupdict())
                if result is not None:
                    status, body = result if isinstance(result, tuple) else (200, result)
                    self._json(status, body)
                return
            if found:
                allowed.add(verb)
        if allowed:
            raise ApiError(405, "method_not_allowed", f"Use {', '.join(sorted(allowed))}.")
        raise ApiError(404, "not_found", "There is no such address in the API.")

    def get_health(self) -> Any:
        return self.app.health()

    def list_matches(self) -> Any:
        return {"matches": self.app.matches()}

    def get_match(self, mid: str) -> Any:
        return self.app.match(mid)

    def patch_match(self, mid: str) -> Any:
        self._uploaded(mid)
        changes = self._body(schemas.MatchPatch).model_dump(exclude_unset=True)
        if changes.get("title", "") is None:
            changes.pop("title")
        self.app.store.update_upload(mid, **changes)
        return self.app.match(mid)

    def delete_match(self, mid: str) -> Any:
        self._uploaded(mid)
        job = self.app.store.job_for_match(mid)
        if job and job["status"] == "running":
            raise ApiError(409, "busy", "Cancel processing before deleting this match.")
        self.app.store.delete_upload(mid)
        shutil.rmtree(self.app.uploads_dir / mid, ignore_errors=True)
        return {"deleted": mid}

    def _uploaded(self, mid: str) -> None:
        if mid == SAMPLE_ID:
            raise ApiError(403, "read_only", "The bundled sample match cannot be changed.")
        self.app.store.get_upload(mid)

    def get_summary(self, mid: str) -> Any:
        self.app.require_match(mid)
        return self.app.library.analysis(mid).summary()

    def get_frames(self, mid: str) -> Any:
        self.app.require_match(mid)
        analysis = self.app.library.analysis(mid)
        start, end = self._int("start_ms", 0), self._int("end_ms", analysis.duration_ms)
        if start > end:
            raise ApiError(422, "invalid", "start_ms must not be after end_ms.")
        return analysis.frames_between(start, end, self.query.get("boxes") == "1")

    def get_players(self, mid: str) -> Any:
        self.app.require_match(mid)
        return {"players": self.app.library.analysis(mid).players}

    def get_events(self, mid: str) -> Any:
        return {"events": self.app.events(mid)}

    def get_positioning(self, mid: str) -> Any:
        self.app.require_match(mid)
        rows = self.app.library.analysis(mid).positioning(self.query.get("status"), self._int("track_id"), self.query.get("context"))
        reviews = self.app.store.reviews(mid)
        limit = max(1, min(self._int("limit", 100), 1000))
        return {"total": len(rows), "episodes": [
            {**r, "review_state": reviews[r["episode_id"]]["verdict"] if r["episode_id"] in reviews else "candidate"} for r in rows[:limit]]}

    def _known_event(self, mid: str, eid: str) -> None:
        self.app.require_match(mid)
        if not self.app.library.analysis(mid).has_event(eid):
            raise NotFound(f"event {eid}")

    def put_review(self, mid: str, eid: str) -> Any:
        self._known_event(mid, eid)
        data = self._body(schemas.ReviewPut)
        return self.app.store.put_review(mid, eid, data.verdict, data.note, data.author)

    def delete_review(self, mid: str, eid: str) -> Any:
        self._known_event(mid, eid)
        self.app.store.delete_review(mid, eid)
        return {"deleted": eid}

    def get_media(self, mid: str, key: str) -> None:
        self.app.require_match(mid)
        path = self.app.library.media(mid).get(key)
        if path is None:
            raise ApiError(404, "not_found", "This match has no such file.")
        self._file(path, "no-cache")

    def upload(self) -> Any:
        name = Path(self.query.get("filename", "").replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_TYPES:
            raise ApiError(415, "unsupported_video", f"Choose a video file ({', '.join(sorted(t[1:] for t in VIDEO_TYPES))}).")
        length = self._length(MAX_UPLOAD)
        if not length:
            raise ApiError(400, "empty", "The file is empty.")
        if shutil.disk_usage(self.app.uploads_dir).free < length + 512 * 1024 ** 2:
            raise ApiError(507, "disk_full", "There is not enough free disk space for this video.")
        details = schemas.MatchPatch(title=(self.query.get("title") or Path(name).stem)[:120],
                                     team=self.query.get("team") or None, competition=self.query.get("competition") or None)
        mid = new_id("match")
        staging = self.app.uploads_dir / f".incoming-{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            left = length
            with (staging / f"source{suffix}").open("wb") as out:
                while left:
                    chunk = self.rfile.read(min(CHUNK, left))
                    if not chunk:
                        self.close_connection = True
                        raise ApiError(400, "incomplete", "The upload stopped before it finished.")
                    out.write(chunk)
                    left -= len(chunk)
            self._body_read = True
            staging.rename(self.app.uploads_dir / mid)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        self.app.store.add_upload(mid, details.title, details.team, details.competition, name, length)
        self.app.jobs.submit(mid)
        return 201, self.app.match(mid)

    def list_jobs(self) -> Any:
        return {"jobs": self.app.store.list_jobs(self.query.get("status"))}

    def get_job(self, jid: str) -> Any:
        return self.app.store.get_job(jid)

    def retry_job(self, jid: str) -> Any:
        return 202, self.app.jobs.retry(jid)

    def cancel_job(self, jid: str) -> Any:
        return 202, self.app.jobs.cancel(jid)

    def list_sessions(self) -> Any:
        return {"sessions": self.app.store.list_sessions(self.query.get("status"), self.query.get("match_id"))}

    def create_session(self) -> Any:
        data = self._body(schemas.SessionCreate)
        match = self.app.match(data.match_id)
        return 201, self.app.store.create_session(data.match_id, data.title or f"{match['title']} review", data.interface)

    def get_session(self, sid: str) -> Any:
        return self.app.store.get_session(sid)

    def patch_session(self, sid: str) -> Any:
        data = self._body(schemas.SessionPatch)
        changes = data.model_dump(exclude={"version"}, exclude_none=True)
        if "match_id" in changes:
            self.app.require_match(changes["match_id"])
        return self.app.store.patch_session(sid, data.version, changes)

    def delete_session(self, sid: str) -> Any:
        self.app.store.delete_session(sid)
        return {"deleted": sid}

    def list_notes(self, sid: str) -> Any:
        return {"annotations": self.app.store.list_annotations(sid)}

    def add_note(self, sid: str) -> Any:
        return 201, self.app.store.add_annotation(sid, self._body(schemas.AnnotationCreate).model_dump())

    def edit_note(self, sid: str, aid: str) -> Any:
        return self.app.store.edit_annotation(sid, aid, self._body(schemas.AnnotationPatch).text)

    def delete_note(self, sid: str, aid: str) -> Any:
        self.app.store.delete_annotation(sid, aid)
        return {"deleted": aid}

    def _workspace_key(self, key: str) -> str:
        if key not in WORKSPACE_KEYS:
            raise NotFound(f"workspace {key}")
        return key

    def get_workspace(self, key: str) -> Any:
        return self.app.store.get_workspace(self._workspace_key(key))

    def put_workspace(self, key: str) -> Any:
        data = self._body(schemas.WorkspacePut)
        return self.app.store.put_workspace(self._workspace_key(key), data.version, data.value)

    def get_alerts(self) -> Any:
        return {"alerts": self.app.alerts()}

    def get_audit(self) -> Any:
        return {"entries": self.app.store.audit(max(1, min(self._int("limit", 200), 1000)))}

    def get_audit_csv(self) -> None:
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["time_utc", "kind", "summary", "reference"])
        for e in self.app.store.audit(100000):
            # a leading = + - @ would run as a formula in a spreadsheet
            writer.writerow([("'" + str(v)) if str(v)[:1] in "=+-@\t\r" and v else (v or "") for v in (e["at"], e["kind"], e["summary"], e["ref"])])
        self._send(200, ("\ufeff" + out.getvalue()).encode(), {
            "Content-Type": "text/csv; charset=utf-8", "Content-Disposition": 'attachment; filename="replay-audit-log.csv"'})

    # -- files --------------------------------------------------------------
    def _static(self, path: str) -> None:
        if path == "/":
            return self._file(self.app.root / "viewer" / "index.html", "no-cache")
        mount, _, rest = path.lstrip("/").partition("/")
        if mount in ("assets", "data"):  # the 3D viewer's build uses absolute paths
            folder, rest = self.app.static["viewer-3d"], f"{mount}/{rest}"
            if rest == "data/sample_match_source.mp4":
                return self.get_media(SAMPLE_ID, "broadcast")
            return self._inside(folder, rest)
        folder = self.app.static.get(mount)
        if folder is None:
            raise ApiError(404, "not_found", "Page not found.")
        if not rest and not path.endswith("/"):
            return self._send(301, b"", {"Location": f"/{mount}/"})
        if mount == "viewer-3d" and not (folder / "index.html").is_file():
            raise ApiError(503, "viewer_not_built", "The 3D viewer is not built. Run npm ci and then npm run build in viewer/tactical-3d.")
        self._inside(folder, rest)

    def _inside(self, folder: Path, rest: str) -> None:
        target = (folder / rest).resolve()
        if not target.is_relative_to(folder.resolve()):
            raise ApiError(404, "not_found", "Page not found.")
        self._file(target / "index.html" if target.is_dir() else target, "no-cache")

    def _file(self, path: Path, cache: str) -> None:
        if not path.is_file():
            raise ApiError(404, "not_found", "File not found.")
        stat = path.stat()
        size, tag = stat.st_size, f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        kind = TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        headers = {"Content-Type": kind, "Cache-Control": cache, "ETag": tag, "Accept-Ranges": "bytes", "X-Content-Type-Options": "nosniff"}
        if self.headers.get("If-None-Match") == tag:
            self.send_response(304)
            self.send_header("ETag", tag)
            self.end_headers()
            return
        start, end, status = 0, size - 1, 200
        wanted = self.headers.get("Range")
        if wanted and self.headers.get("If-Range", tag) == tag:
            span = parse_range(wanted, size)
            if span is None:
                return self._send(416, b"", {"Content-Range": f"bytes */{size}"})
            (start, end), status = span, 206
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        self.send_response(status)
        for key, value in {**headers, "Content-Length": str(end - start + 1)}.items():
            self.send_header(key, value)
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as handle:
            handle.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = handle.read(min(256 * 1024, left))
                if not chunk:
                    self.close_connection = True
                    return
                self.wfile.write(chunk)
                left -= len(chunk)


# Windows takes types from the registry, where .js is often text/plain
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8",
         ".svg": "image/svg+xml", ".json": "application/json", ".woff2": "font/woff2", ".mp4": "video/mp4",
         ".glb": "model/gltf-binary", ".gltf": "model/gltf+json", ".mov": "video/quicktime", ".webm": "video/webm"}


def parse_range(header: str, size: int) -> Optional[Tuple[int, int]]:
    """A single byte range, or None when it cannot be satisfied."""
    found = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not found or size == 0:
        return None
    first, last = found.groups()
    if not first and not last:
        return None
    if not first:
        return (max(0, size - int(last)), size - 1) if int(last) else None
    start, end = int(first), min(int(last), size - 1) if last else size - 1
    return (start, end) if start <= end else None


def _route(verb: str, path: str, handler: Handler) -> Tuple[str, "re.Pattern[str]", Handler]:
    names = {"mid": MATCH_ID.pattern, "sid": r"ses_[0-9a-f]{12}", "jid": r"job_[0-9a-f]{12}", "aid": r"note_[0-9a-f]{12}",
             "eid": r"[A-Za-z0-9_-]{1,80}", "key": r"[a-z_]{1,40}"}
    return verb, re.compile("/api" + re.sub(r"\{(\w+)\}", lambda m: f"(?P<{m[1]}>{names[m[1]]})", path)), handler


H = RequestHandler
ROUTES = [
    _route("GET", "/health", H.get_health),
    _route("GET", "/matches", H.list_matches),
    _route("POST", "/matches", H.upload),
    _route("GET", "/matches/{mid}", H.get_match),
    _route("PATCH", "/matches/{mid}", H.patch_match),
    _route("DELETE", "/matches/{mid}", H.delete_match),
    _route("GET", "/matches/{mid}/summary", H.get_summary),
    _route("GET", "/matches/{mid}/frames", H.get_frames),
    _route("GET", "/matches/{mid}/players", H.get_players),
    _route("GET", "/matches/{mid}/events", H.get_events),
    _route("GET", "/matches/{mid}/positioning", H.get_positioning),
    _route("PUT", "/matches/{mid}/events/{eid}/review", H.put_review),
    _route("DELETE", "/matches/{mid}/events/{eid}/review", H.delete_review),
    _route("GET", "/matches/{mid}/media/{key}", H.get_media),
    _route("GET", "/jobs", H.list_jobs),
    _route("GET", "/jobs/{jid}", H.get_job),
    _route("POST", "/jobs/{jid}/retry", H.retry_job),
    _route("POST", "/jobs/{jid}/cancel", H.cancel_job),
    _route("GET", "/sessions", H.list_sessions),
    _route("POST", "/sessions", H.create_session),
    _route("GET", "/sessions/{sid}", H.get_session),
    _route("PATCH", "/sessions/{sid}", H.patch_session),
    _route("DELETE", "/sessions/{sid}", H.delete_session),
    _route("GET", "/sessions/{sid}/annotations", H.list_notes),
    _route("POST", "/sessions/{sid}/annotations", H.add_note),
    _route("PATCH", "/sessions/{sid}/annotations/{aid}", H.edit_note),
    _route("DELETE", "/sessions/{sid}/annotations/{aid}", H.delete_note),
    _route("GET", "/workspace/{key}", H.get_workspace),
    _route("PUT", "/workspace/{key}", H.put_workspace),
    _route("GET", "/alerts", H.get_alerts),
    _route("GET", "/audit", H.get_audit),
    _route("GET", "/audit.csv", H.get_audit_csv),
]


class ReplayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows this flag would let two servers share a port

    def __init__(self, address: Tuple[str, int], app: Application):
        self.app = app
        super().__init__(address, type("BoundHandler", (RequestHandler,), {"app": app}))
        self.allowed_hosts = {"localhost", "127.0.0.1", "::1", address[0].lower()}

    def handle_error(self, request: Any, client_address: Any) -> None:
        logger.debug("connection from %s dropped", client_address, exc_info=True)


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_server(root: Path, data_dir: Path, host: str = "127.0.0.1", port: int = 8000) -> ReplayServer:
    if not is_loopback(host):
        raise ValueError("The server has no login, so it only listens on this computer (127.0.0.1).")
    app = Application(root, data_dir)
    try:
        server = ReplayServer((host, port), app)
    except OSError:
        app.store.close()
        raise
    app.jobs.start()
    return server


def serve(root: Path, data_dir: Path, port: int = 8000) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        server = create_server(root, data_dir, port=port)
    except OSError as error:
        print(f"[ERROR] Could not use port {port}: {error}. Try: python -m replay serve --port {port + 1}")
        return 1
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"RE:PLAY is running at {address}\n  UI A       {address}/ui-a/\n  UI B       {address}/ui-b/")
    print(f"  3D viewer  {address}/viewer-3d/" if server.app.health()["capabilities"]["viewer_3d"]
          else "  3D viewer  not built (see viewer/README.md)")
    print(f"  Saved work {data_dir}\nPress Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()
        server.app.jobs.stop()
        server.app.store.close()
    return 0
