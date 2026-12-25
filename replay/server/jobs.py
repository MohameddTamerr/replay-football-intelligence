"""Background processing of uploaded matches.

A job runs the real pipeline code, one step at a time, and stores what each step
did. Steps that need model weights or a GPU environment this machine does not
have are recorded as `blocked` with the reason. They are never reported as done.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from replay.server.store import NotFound, Store

logger = logging.getLogger(__name__)

DETECTION_WEIGHTS = ("models/detection/yolo_football_player_detection.pt", "models/tracking/osnet_x0_25_msmt17.pth")
MAX_CALIBRATION_SAMPLES = 240

STEPS = (
    ("ingest", "Read the video"),
    ("preview", "Make the contact sheet"),
    ("calibrate", "Fit the pitch lines"),
    ("track", "Find and track players"),
)


class Cancelled(Exception):
    pass


class Blocked(Exception):
    """This step cannot run on this machine. The message says what is missing."""


def fresh_steps() -> List[Dict[str, Any]]:
    return [{"id": sid, "title": title, "status": "waiting", "detail": None, "seconds": None} for sid, title in STEPS]


class JobRunner:
    def __init__(self, store: Store, root: Path, uploads_dir: Path):
        self.store, self.root, self.uploads_dir = store, root, uploads_dir
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._cancel: set = set()
        self._process: Optional[subprocess.Popen] = None
        self._current: Optional[str] = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="replay-jobs", daemon=True)

    def start(self) -> None:
        """A job that was running when the server stopped did not finish: say so."""
        for job in self.store.list_jobs("running"):
            steps = [{**s, "status": "failed", "detail": "The server stopped during this step."} if s["status"] == "running" else s
                     for s in job["steps"]]
            self.store.update_job(job["id"], status="failed", steps=steps,
                                  error="The server stopped before this finished. Retry to run it again.",
                                  log="Processing interrupted by a server restart")
        for job in reversed(self.store.list_jobs("queued")):
            self._queue.put(job["id"])
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)
        with self._lock:
            if self._process:
                self._process.terminate()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def submit(self, match_id: str) -> Dict[str, Any]:
        job = self.store.create_job(match_id, fresh_steps())
        self._queue.put(job["id"])
        return job

    def retry(self, job_id: str) -> Dict[str, Any]:
        job = self.store.get_job(job_id)
        if job["status"] in ("queued", "running"):
            return job
        job = self.store.update_job(job_id, status="queued", steps=fresh_steps(), attempt=job["attempt"] + 1, log="Processing retried")
        self._cancel.discard(job_id)
        self._queue.put(job_id)
        return job

    def cancel(self, job_id: str) -> Dict[str, Any]:
        job = self.store.get_job(job_id)
        if job["status"] not in ("queued", "running"):
            return job
        self._cancel.add(job_id)
        with self._lock:
            if self._current == job_id and self._process:
                self._process.terminate()
        if job["status"] == "queued":
            return self.store.update_job(job_id, status="cancelled", log="Processing cancelled")
        return job

    # -- worker -------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            try:
                job = self.store.get_job(job_id)
                if job["status"] == "queued":
                    self._current = job_id
                    self._run(job)
            except NotFound:
                continue  # the match was deleted while it waited
            except Exception:
                logger.exception("job %s crashed", job_id)
            finally:
                self._current = None

    def _run(self, job: Dict[str, Any]) -> None:
        jid, steps = job["id"], job["steps"]
        folder = self.uploads_dir / job["match_id"]
        work: Dict[str, Callable[[str, Path], str]] = {
            "ingest": self._ingest, "preview": self._preview, "calibrate": self._calibrate, "track": self._track,
        }
        self.store.update_job(jid, status="running", steps=steps)
        for step in steps:
            started = time.monotonic()
            step["status"] = "running"
            self.store.update_job(jid, steps=steps)
            try:
                if jid in self._cancel:
                    raise Cancelled
                step["detail"] = work[step["id"]](job["match_id"], folder)
                step["status"] = "done"
            except Cancelled:
                step["status"], step["detail"] = "cancelled", "Cancelled"
                self._cancel.discard(jid)
                self.store.update_job(jid, status="cancelled", steps=steps, log="Processing cancelled")
                return
            except Blocked as reason:
                step["status"], step["detail"] = "blocked", str(reason)
            except Exception as error:  # the reason goes to the person, the trace to the log
                logger.exception("job %s step %s failed", jid, step["id"])
                step["status"], step["detail"] = "failed", str(error)
                step["seconds"] = round(time.monotonic() - started, 1)
                self.store.update_job(jid, status="failed", steps=steps, error=str(error),
                                      log=f"Processing failed: {step['title'].lower()}")
                return
            finally:
                step["seconds"] = round(time.monotonic() - started, 1)
            self.store.update_job(jid, steps=steps)
        blocked = any(s["status"] == "blocked" for s in steps)
        self.store.update_job(jid, status="partial" if blocked else "done", steps=steps,
                              log="Video ready, analysis still needed" if blocked else "Match processed")

    # -- steps --------------------------------------------------------------
    @staticmethod
    def _source(folder: Path) -> Path:
        found = next(iter(sorted(folder.glob("source.*"))), None)
        if found is None:
            raise FileNotFoundError("The uploaded video is missing from disk.")
        return found

    def _ingest(self, match_id: str, folder: Path) -> str:
        from replay.data.metadata_extractor import probe_video_metadata

        meta = probe_video_metadata(self._source(folder))
        if not meta.duration_ms:
            raise ValueError("The file has no readable video duration.")
        self.store.update_upload(match_id, metadata=json.loads(meta.model_dump_json(
            include={"duration_ms", "fps", "width", "height", "frame_count", "video_codec", "source_hash", "has_audio"})))
        return f"{meta.width} x {meta.height}, {meta.fps:g} fps, {meta.duration_ms / 1000:.1f} s"

    def _preview(self, match_id: str, folder: Path) -> str:
        from replay.data.contact_sheet import generate_contact_sheet
        from replay.data.video_reader import VideoReader

        with VideoReader(self._source(folder)) as reader:
            generate_contact_sheet(reader, folder / "contact_sheet.jpg")
        return "Five sampled frames"

    def _calibrate(self, match_id: str, folder: Path) -> str:
        absent = [name for name in ("pandas", "pyarrow") if importlib.util.find_spec(name) is None]
        if absent:
            raise Blocked(f"Install {' and '.join(absent)} first: pip install -r requirements/base.txt")
        duration = (self.store.get_upload(match_id)["metadata"] or {}).get("duration_ms", 0) / 1000
        rate = min(2.0, MAX_CALIBRATION_SAMPLES / max(duration, 1))
        out = folder / "calibration"
        code, log = self._subprocess([sys.executable, "-m", "replay", "calibrate", str(self._source(folder)),
                                      "--calibration-fps", f"{rate:.4f}", "--out", str(out)])
        if code != 0:
            raise RuntimeError(f"Pitch calibration stopped: {log[-1] if log else f'exit code {code}'}")
        metrics = json.loads((out / "calibration_metrics.json").read_text(encoding="utf-8"))
        fitted, total = metrics.get("successful_frames"), metrics.get("total_sampled_frames")
        return f"Pitch lines placed on {fitted} of {total} sampled frames (baseline method, some frames interpolated, accuracy not measured)"

    def _track(self, match_id: str, folder: Path) -> str:
        if (folder / "analysis" / "scenario.json").is_file():
            return "Using the analysis placed in this match's folder"
        missing = [name for name in DETECTION_WEIGHTS if not (self.root / name).exists()]
        need = f"Model weights are not on this computer ({', '.join(missing)}). " if missing else ""
        raise Blocked(
            f"{need}Player tracking runs from the command line on the GPU setup (README, stages 3 to 11). "
            f"Put the exported scenario at {(folder / 'analysis' / 'scenario.json').as_posix()} and retry.")

    def _subprocess(self, command: List[str]) -> tuple:
        with self._lock:
            self._process = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, encoding="utf-8", errors="replace")
        try:
            output, _ = self._process.communicate()
        finally:
            code = self._process.returncode
            with self._lock:
                self._process = None
        if self._current in self._cancel:
            raise Cancelled
        return code, [line for line in output.splitlines() if line.strip()]
