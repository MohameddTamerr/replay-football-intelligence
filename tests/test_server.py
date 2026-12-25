"""Local application server: contracts, persistence, jobs and file serving."""

import http.client
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from replay.server.app import create_server, parse_range
from replay.server.jobs import JobRunner, fresh_steps
from replay.server.store import Store

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "/api/matches/sample_match"


class Client:
    def __init__(self, server):
        self.port = server.server_address[1]

    def __call__(self, method, path, body=None, headers=None, raw=False):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        conn.request(method, path, data, headers or {})
        response = conn.getresponse()
        content = response.read()
        conn.close()
        if raw:
            return response, content
        return response.status, json.loads(content) if content else None


def _start(data_dir):
    server = create_server(ROOT, data_dir, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _stop(server):
    server.shutdown()
    server.server_close()
    server.app.jobs.stop()
    server.app.store.close()


@pytest.fixture()
def server(tmp_path):
    running = _start(tmp_path)
    yield running
    _stop(running)


@pytest.fixture()
def api(server):
    return Client(server)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for index in range(25):
        frame = np.full((180, 320, 3), (40, 140, 40), np.uint8)
        cv2.line(frame, (0, 90), (320, 90 + index), (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def _wait(api, job_id, *states, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        job = api("GET", f"/api/jobs/{job_id}")[1]
        if job["status"] in states:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job stayed {job['status']}")


# -- real match data --------------------------------------------------------
def test_summary_matches_the_pipeline_artifacts(api):
    status, summary = api("GET", f"{SAMPLE}/summary")
    scenario = json.loads((ROOT / "viewer/tactical-3d/public/data/sample_match_30s.json").read_text(encoding="utf-8"))
    recomputed = json.loads((ROOT / "outputs/sample_match/mistakes/stage11_positioning_recomputed/stage11_combined_summary.json").read_text(encoding="utf-8"))
    counts = recomputed["off_ball_positioning_branch"]["three_version_audit"]["version_C_corrected_recompute"]["episode_counts"]
    assert status == 200
    assert summary["ball"]["observed"] == scenario["validation"]["observed_ball_frames"]
    assert summary["ball"]["inferred"] == scenario["validation"]["inferred_ball_frames"]
    assert sum(summary["ball"][k] for k in ("observed", "inferred", "missing")) == summary["frames"] == 750
    assert summary["positioning"]["by_status"] == counts
    assert sum(t["count"] for t in summary["positioning"]["timeline"]) == counts["MISTAKE"]


def test_events_keep_the_pipeline_answer_and_its_uncertainty(api):
    events = {e["event_id"]: e for e in api("GET", f"{SAMPLE}/events")[1]["events"]}
    flagged = [e for e in events.values() if e["flagged"]]
    assert [e["event_id"] for e in flagged] == ["act_b_0001"]
    decision = flagged[0]["decision"]
    options = {o["option_id"]: o for o in decision["options"]}
    assert decision["timestamp_ms"] == 400 and flagged[0]["timestamp_ms"] == 880
    assert options[decision["chosen_option_id"]]["rank"] == 17
    assert options[decision["best_option_id"]]["target"] == "P019"
    assert decision["actor_position"]["off_pitch"] is True
    unresolved = events["act_b_0002"]
    assert unresolved["assessment"] == "INSUFFICIENT_EVIDENCE"
    assert unresolved["decision"]["actual_endpoint"] is None and unresolved["decision"]["chosen_option_id"] is None
    assert events["act_a_0036"]["assessment"] == "NOT_ASSESSED"


def test_frames_are_compact_and_bounded(api):
    body = api("GET", f"{SAMPLE}/frames?start_ms=400&end_ms=480&boxes=1")[1]
    assert [f["t"] for f in body["frames"]] == [400, 440, 480]
    assert len(body["frames"][0]["e"][0]) == len(body["columns"])
    assert api("GET", f"{SAMPLE}/frames?start_ms=9&end_ms=1")[0] == 422
    assert api("GET", f"{SAMPLE}/frames?start_ms=x")[0] == 422


def test_player_heat_adds_up_to_the_frames_seen(api):
    for player in api("GET", f"{SAMPLE}/players")[1]["players"]:
        assert sum(map(sum, player["heat"])) == player["observed_frames"] + player["inferred_frames"]


def test_positioning_filters(api):
    body = api("GET", f"{SAMPLE}/positioning?status=MISTAKE&track_id=134")[1]
    assert body["total"] == 3 and {e["track_id"] for e in body["episodes"]} == {134}


# -- sessions ---------------------------------------------------------------
def test_session_survives_restart(tmp_path):
    first = _start(tmp_path)
    api = Client(first)
    session = api("POST", "/api/sessions", {"match_id": "sample_match"})[1]
    api("PATCH", f"/api/sessions/{session['id']}", {"version": 1, "state": {"timestamp_ms": 880, "camera": "third", "selected_track_id": 19}})
    api("POST", f"/api/sessions/{session['id']}/annotations", {"timestamp_ms": 880, "text": "Look up earlier"})
    _stop(first)
    second = _start(tmp_path)
    api = Client(second)
    again = api("GET", f"/api/sessions/{session['id']}")[1]
    notes = api("GET", f"/api/sessions/{session['id']}/annotations")[1]["annotations"]
    _stop(second)
    assert (again["state"]["timestamp_ms"], again["state"]["camera"], again["state"]["selected_track_id"]) == (880, "third", 19)
    assert again["version"] == 2 and [n["text"] for n in notes] == ["Look up earlier"]


def test_two_interfaces_cannot_overwrite_each_other(api):
    sid = api("POST", "/api/sessions", {"match_id": "sample_match", "interface": "ui-a"})[1]["id"]
    assert api("PATCH", f"/api/sessions/{sid}", {"version": 1, "interface": "ui-b", "state": {"timestamp_ms": 1000}})[0] == 200
    status, body = api("PATCH", f"/api/sessions/{sid}", {"version": 1, "state": {"camera": "first"}})
    assert status == 409 and body["current"]["version"] == 2 and body["current"]["state"]["timestamp_ms"] == 1000
    merged = api("PATCH", f"/api/sessions/{sid}", {"version": 2, "state": {"camera": "first"}})[1]
    assert merged["state"]["timestamp_ms"] == 1000 and merged["state"]["camera"] == "first"


@pytest.mark.parametrize("state", [{"timestamp_ms": -1}, {"camera": "drone"}, {"made_up": 1}, {"overlays": {"x": "maybe"}}])
def test_bad_session_state_is_rejected_and_nothing_changes(api, state):
    session = api("POST", "/api/sessions", {"match_id": "sample_match"})[1]
    assert api("PATCH", f"/api/sessions/{session['id']}", {"version": 1, "state": state})[0] == 422
    assert api("GET", f"/api/sessions/{session['id']}")[1] == session


def test_session_archive_and_delete(api):
    sid = api("POST", "/api/sessions", {"match_id": "sample_match"})[1]["id"]
    api("POST", f"/api/sessions/{sid}/annotations", {"timestamp_ms": 0, "text": "x"})
    api("PATCH", f"/api/sessions/{sid}", {"version": 1, "status": "archived"})
    assert api("GET", "/api/sessions?status=active")[1]["sessions"] == []
    assert api("GET", "/api/sessions?status=archived")[1]["sessions"][0]["note_count"] == 1
    assert api("DELETE", f"/api/sessions/{sid}")[0] == 200
    assert api("GET", f"/api/sessions/{sid}/annotations")[0] == 404
    assert api("POST", "/api/sessions", {"match_id": "missing"})[0] == 404


def test_coach_verdict_sits_next_to_the_pipeline_answer(api):
    path = f"{SAMPLE}/events/act_b_0001/review"
    assert api("GET", "/api/alerts")[1]["alerts"][0]["level"] == "review"
    assert api("PUT", path, {"verdict": "rejected", "note": "He was pressed"})[0] == 200
    event = api("GET", f"{SAMPLE}/events")[1]["events"][0]
    assert event["review_state"] == "rejected" and event["assessment"] == "MISTAKE"
    assert api("GET", "/api/alerts")[1]["alerts"] == []
    assert api("DELETE", path)[0] == 200
    assert api("GET", f"{SAMPLE}/events")[1]["events"][0]["review_state"] == "candidate"
    assert api("PUT", f"{SAMPLE}/events/nope/review", {"verdict": "rejected"})[0] == 404


def test_workspace_documents_are_versioned(api):
    assert api("GET", "/api/workspace/teams")[1]["version"] == 0
    assert api("PUT", "/api/workspace/teams", {"version": 0, "value": {"clubs": []}})[1]["version"] == 1
    assert api("PUT", "/api/workspace/teams", {"version": 0, "value": {}})[0] == 409
    assert api("GET", "/api/workspace/secrets")[0] == 404


# -- uploads and jobs -------------------------------------------------------
def test_upload_runs_the_real_steps_and_admits_what_it_cannot_do(api, clip):
    status, match = api("POST", "/api/matches?filename=game.mp4&title=U18+v+Delta&team=U18", clip)
    assert status == 201 and match["team"] == "U18"
    job = _wait(api, match["job"]["id"], "partial", "done", "failed")
    steps = {s["id"]: s for s in job["steps"]}
    assert job["status"] == "partial", job
    assert steps["ingest"]["detail"].startswith("320 x 180") and steps["calibrate"]["status"] == "done"
    assert steps["track"]["status"] == "blocked"
    stored = api("GET", f"/api/matches/{match['id']}")[1]
    assert stored["status"] == "video_only" and stored["analysis_available"] is False
    assert stored["metadata"]["duration_ms"] == 1000 and "contact_sheet" in stored["media"]
    status, body = api("GET", f"/api/matches/{match['id']}/summary")
    assert status == 404 and body["error"]["code"] == "analysis_unavailable"
    response, content = api("GET", stored["media"]["broadcast"], raw=True)
    assert content == clip


def test_broken_video_fails_with_a_reason_and_can_be_retried(api):
    match = api("POST", "/api/matches?filename=broken.mp4", b"this is not a video")[1]
    job = _wait(api, match["job"]["id"], "failed")
    assert job["error"] and job["steps"][1]["status"] == "waiting"
    assert api("GET", "/api/alerts")[1]["alerts"][0]["level"] == "error"
    assert api("POST", f"/api/jobs/{job['id']}/retry")[0] == 202
    assert _wait(api, job["id"], "failed")["attempt"] == 2


def test_analysis_placed_in_the_folder_is_picked_up(server, api, clip):
    match = api("POST", "/api/matches?filename=game.mp4", clip)[1]
    _wait(api, match["job"]["id"], "partial")
    folder = server.app.uploads_dir / match["id"] / "analysis"
    folder.mkdir()
    (folder / "scenario.json").write_bytes((ROOT / "viewer/tactical-3d/public/data/sample_match_10s.json").read_bytes())
    api("POST", f"/api/jobs/{match['job']['id']}/retry")
    assert _wait(api, match["job"]["id"], "done")["steps"][3]["status"] == "done"
    assert api("GET", f"/api/matches/{match['id']}")[1]["status"] == "ready"
    summary = api("GET", f"/api/matches/{match['id']}/summary")[1]
    assert summary["frames"] > 0 and summary["events"]["available"] is False


@pytest.mark.parametrize("query,body,expected", [("filename=notes.txt", b"x", 415), ("filename=a.mp4", b"", 400), ("", b"x", 415)])
def test_bad_uploads_leave_nothing_behind(server, api, query, body, expected):
    assert api("POST", f"/api/matches?{query}", body)[0] == expected
    assert list(server.app.uploads_dir.iterdir()) == []


def test_upload_name_cannot_escape_the_folder(server, api, clip):
    match = api("POST", "/api/matches?filename=..%2F..%2Fevil.mp4", clip)[1]
    assert match["file_name"] == "evil.mp4"
    assert (server.app.uploads_dir / match["id"] / "source.mp4").is_file()


def test_delete_match_removes_files_and_sessions(server, api, clip):
    match = api("POST", "/api/matches?filename=a.mp4", clip)[1]
    _wait(api, match["job"]["id"], "partial")
    sid = api("POST", "/api/sessions", {"match_id": match["id"]})[1]["id"]
    assert api("DELETE", f"/api/matches/{match['id']}")[0] == 200
    assert not (server.app.uploads_dir / match["id"]).exists()
    assert api("GET", f"/api/sessions/{sid}")[0] == 404
    assert api("DELETE", SAMPLE)[0] == 403


def test_job_interrupted_by_a_restart_is_reported(tmp_path):
    store = Store(tmp_path / "replay.db")
    store.add_upload("m1", "Match", None, None, "a.mp4", 1)
    steps = fresh_steps()
    steps[0]["status"] = "running"
    job = store.create_job("m1", steps)
    store.update_job(job["id"], status="running")
    runner = JobRunner(store, ROOT, tmp_path)
    runner.start()
    after = store.get_job(job["id"])
    runner.stop()
    store.close()
    assert after["status"] == "failed" and "Retry" in after["error"] and after["steps"][0]["status"] == "failed"


def test_queued_job_can_be_cancelled(tmp_path):
    store = Store(tmp_path / "replay.db")
    store.add_upload("m1", "Match", None, None, "a.mp4", 1)
    runner = JobRunner(store, ROOT, tmp_path)
    job = runner.submit("m1")
    assert runner.cancel(job["id"])["status"] == "cancelled"
    runner.start()
    time.sleep(0.2)
    assert store.get_job(job["id"])["status"] == "cancelled"
    runner.stop()
    store.close()


# -- HTTP behaviour ---------------------------------------------------------
def test_video_seeking_uses_byte_ranges(api):
    response, part = api("GET", f"{SAMPLE}/media/broadcast", headers={"Range": "bytes=10-19"}, raw=True)
    whole = (ROOT / "viewer/ui-b/media/sample_match_source.mp4").read_bytes()
    assert response.status == 206 and part == whole[10:20]
    assert response.getheader("Content-Range") == f"bytes 10-19/{len(whole)}"
    assert api("GET", f"{SAMPLE}/media/broadcast", headers={"Range": f"bytes={len(whole)}-"}, raw=True)[0].status == 416


@pytest.mark.parametrize("header,expected", [
    ("bytes=0-0", (0, 0)), ("bytes=5-", (5, 9)), ("bytes=-3", (7, 9)), ("bytes=0-99", (0, 9)),
    ("bytes=10-", None), ("bytes=5-2", None), ("bytes=-0", None), ("items=0-1", None)])
def test_parse_range(header, expected):
    assert parse_range(header, 10) == expected


def test_other_sites_cannot_reach_the_server(api):
    assert api("GET", "/api/health", headers={"Host": "evil.example"})[0] == 403
    assert api("POST", "/api/sessions", {"match_id": "sample_match"}, {"Origin": "http://evil.example"})[0] == 403
    with pytest.raises(ValueError):
        create_server(ROOT, Path("unused"), host="0.0.0.0")


@pytest.mark.parametrize("path", ["/ui-b/../../README.md", "/ui-b/%2e%2e/%2e%2e/README.md", "/shared/..%2f..%2fpyproject.toml", "/.env", "/replay/cli.py"])
def test_only_web_folders_are_served(api, path):
    assert api("GET", path)[0] == 404


def test_unknown_routes_and_bad_json(api):
    assert api("GET", "/api/nope")[0] == 404
    assert api("DELETE", "/api/health")[0] == 405
    assert api("POST", "/api/sessions", b"{oops")[0] == 400
    assert api("POST", "/api/sessions", b"[1]")[0] == 400
    assert api("POST", "/api/sessions", {"match_id": "sample_match", "extra": 1})[0] == 422


def test_audit_export_is_safe_to_open_in_a_spreadsheet(api):
    api("PUT", f"{SAMPLE}/events/act_b_0001/review", {"verdict": "confirmed", "author": "=HYPERLINK(1)"})
    api("POST", "/api/sessions", {"match_id": "sample_match", "title": "=1+1"})
    response, content = api("GET", "/api/audit.csv", raw=True)
    rows = content.decode("utf-8-sig").splitlines()
    assert response.status == 200 and len(rows) == 3
    assert not any(cell.startswith("=") for row in rows for cell in row.split(","))
