"""Build a non-destructive temporal ball reality-check review package."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_QUEUE = ROOT / "outputs/validation/cv_reliability/manual_review_queue.json"
DEFAULT_ORIGINAL = ROOT / "outputs/validation/phase3d12/experimental_corrected_scenario.json"
DEFAULT_EXPERIMENTAL_DIR = ROOT / "outputs/validation/cv_reliability"
DEFAULT_VIDEO = ROOT / "data/test/sample_match.mp4"
DEFAULT_RELIABILITY = ROOT / "outputs/sample_match/ball_reliability"

# Deliberately includes suspected failures and apparently-correct controls.
SELECTED_FRAMES = [600, 632, 661, 668, 737, 603, 675, 742, 4, 91, 25, 122, 124, 242, 100]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def map_by_frame(rows: Iterable[dict[str, Any]], *, multiple: bool = False) -> dict[int, Any]:
    result: dict[int, Any] = {}
    for row in rows:
        frame_id = int(row["frame_id"])
        if multiple:
            result.setdefault(frame_id, []).append(row)
        else:
            result[frame_id] = row
    return result


def full_state(row: dict[str, Any] | None) -> str | None:
    if not row:
        return None
    return {
        "OBSERVED_VALIDATED": "OBSERVED",
        "PREDICTED": "INFERRED",
        "TEMPORARILY_LOST": "UNKNOWN",
    }.get(row.get("final_status"), row.get("final_status"))


def case_tags(frame_id: int, categories: list[str]) -> list[str]:
    tags: list[str] = []
    if any("penalty_spot" in item for item in categories):
        tags += ["penalty_spot", "stationary_marking_test"]
    if any("reacquisition" in item for item in categories):
        tags += ["reacquisition", "candidate_switch"]
    if any("rejected_candidate" in item for item in categories):
        tags += ["alternative_candidate", "candidate_switch"]
    if any("occlusion" in item for item in categories):
        tags += ["inference", "occlusion_or_detector_miss"]
    if any("routine" in item for item in categories):
        tags += ["apparently_correct_control"]
    return sorted(set(tags))


def build_manifest(
    queue: dict[str, Any], original: dict[str, Any], experimental: dict[str, Any],
    audit: list[dict[str, Any]], validated: list[dict[str, Any]], raw: list[dict[str, Any]],
    video: Path, output: Path,
) -> dict[str, Any]:
    queue_by_frame = {int(item["source_frame_id"]): item for item in queue["items"]}
    original_by_frame = map_by_frame(original["frames"])
    experimental_by_frame = map_by_frame(experimental["frames"])
    audit_by_frame = map_by_frame(audit)
    validated_by_frame = map_by_frame(validated)
    raw_by_frame = map_by_frame(raw, multiple=True)
    cases = []
    for frame_id in SELECTED_FRAMES:
        item = queue_by_frame[frame_id]
        categories = list(item["categories"])
        is_short = frame_id in experimental_by_frame
        exp_frame = experimental_by_frame.get(frame_id)
        exp_audit = audit_by_frame.get(frame_id)
        full = validated_by_frame.get(frame_id)
        state = exp_audit.get("state") if exp_audit else full_state(full)
        original_frame = original_by_frame.get(frame_id)
        original_state = None
        if original_frame:
            original_state = (
                original_frame["ball"]["observation_state"].upper()
                if original_frame.get("ball") else "MISSING"
            )
        candidates = raw_by_frame.get(frame_id, [])
        cases.append({
            "case_id": f"ball-case-{frame_id:05d}",
            "source_frame_id": frame_id,
            "timestamp_ms": int(item["timestamp_ms"]),
            "clip_start_frame": max(0, frame_id - 12),
            "clip_end_frame": min(749, frame_id + 12),
            "clip": f"clips/ball_case_{frame_id:05d}.mp4",
            "categories": categories,
            "diagnostic_tags": case_tags(frame_id, categories),
            "pipeline_scope": "ten_second_experimental_comparison" if is_short else "full_source_reliability_audit",
            "original_state": original_state,
            "experimental_state": state,
            "experimental_prediction": exp_audit if exp_audit else full,
            "original_prediction": original_frame.get("ball") if original_frame else None,
            "raw_candidates": candidates,
            "rejected_alternatives": (
                exp_frame.get("rejected_ball_candidates", []) if exp_frame
                else [candidate for candidate in candidates if candidate.get("validation_decision") == "REJECTED"]
            ),
            "review_prompt": "Judge visible football evidence, not trajectory smoothness or model confidence.",
            "allowed_actions": ["CORRECT_BALL", "INCORRECT_BALL", "UNCERTAIN_NOT_VISIBLE"],
            "optional_correction": "source-image ball centre [x, y] in pixels",
        })
    return {
        "schema_version": "replay.ball-reality-review-manifest.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_video": str(video.resolve()),
        "source_video_sha256": sha256(video),
        "review_set_kind": "targeted_high_value_not_random_not_accuracy_sample",
        "human_labels_prepopulated": False,
        "prediction_reference_is_ground_truth": False,
        "case_count": len(cases),
        "output_directory": str(output.resolve()),
        "cases": cases,
    }


def draw_bbox(image: np.ndarray, bbox: dict[str, Any], color: tuple[int, int, int], label: str) -> None:
    sx, sy = image.shape[1] / 1920.0, image.shape[0] / 1080.0
    p1 = (int(float(bbox["x1"]) * sx), int(float(bbox["y1"]) * sy))
    p2 = (int(float(bbox["x2"]) * sx), int(float(bbox["y2"]) * sy))
    cv2.rectangle(image, p1, p2, color, 2, cv2.LINE_AA)
    cv2.putText(image, label, (p1[0], max(18, p1[1] - 7)), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)


def wrap_text(text: str, width: int = 66) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def trajectory_points(case: dict[str, Any], audit_by_frame: dict[int, dict[str, Any]], validated_by_frame: dict[int, dict[str, Any]]) -> list[tuple[int, float, float, str]]:
    points = []
    for frame_id in range(case["clip_start_frame"], case["clip_end_frame"] + 1):
        row = audit_by_frame.get(frame_id) if case["pipeline_scope"].startswith("ten_second") else validated_by_frame.get(frame_id)
        if not row:
            continue
        x = row.get("x_m", row.get("x"))
        y = row.get("y_m", row.get("y"))
        state = row.get("state") or full_state(row)
        if x is not None and y is not None:
            points.append((frame_id, float(x), float(y), str(state)))
    return points


def draw_pitch_plot(canvas: np.ndarray, rect: tuple[int, int, int, int], points: list[tuple[int, float, float, str]], centre_frame: int) -> None:
    x0, y0, w, h = rect
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (34, 83, 52), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (115, 161, 132), 1)
    cv2.line(canvas, (x0 + w // 2, y0), (x0 + w // 2, y0 + h), (115, 161, 132), 1)
    def xy(x: float, y: float) -> tuple[int, int]:
        return int(x0 + (x + 52.5) / 105 * w), int(y0 + (34 - y) / 68 * h)
    prior = None
    for frame_id, x, y, state in points:
        point = xy(x, y)
        color = (70, 220, 255) if state == "OBSERVED" else (50, 180, 255)
        if prior is not None:
            cv2.line(canvas, prior, point, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, point, 5 if frame_id == centre_frame else 2, (80, 80, 255) if frame_id == centre_frame else color, -1)
        prior = point


def render_clip(
    case: dict[str, Any], video: Path, clip_path: Path,
    original_by_frame: dict[int, dict[str, Any]], experimental_by_frame: dict[int, dict[str, Any]],
    audit_by_frame: dict[int, dict[str, Any]], validated_by_frame: dict[int, dict[str, Any]],
    raw_by_frame: dict[int, list[dict[str, Any]]], fps: float,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, case["clip_start_frame"])
    intermediate = clip_path.with_name(clip_path.stem + ".opencv.mp4")
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    centre_image = None
    trail = trajectory_points(case, audit_by_frame, validated_by_frame)
    for frame_id in range(case["clip_start_frame"], case["clip_end_frame"] + 1):
        ok, source = cap.read()
        if not ok:
            break
        left = cv2.resize(source, (640, 360))
        right = left.copy()
        original_frame = original_by_frame.get(frame_id)
        original_ball = original_frame.get("ball") if original_frame else None
        if original_ball and original_ball.get("image_bbox"):
            draw_bbox(left, original_ball["image_bbox"], (0, 215, 255), "ORIGINAL")
        elif frame_id in validated_by_frame:
            selected_id = validated_by_frame[frame_id].get("selected_candidate_id")
            selected = next((row for row in raw_by_frame.get(frame_id, []) if row["candidate_id"] == selected_id), None)
            if selected:
                draw_bbox(left, selected["image_bbox"], (0, 215, 255), "ORIGINAL/FULL")

        experimental_frame = experimental_by_frame.get(frame_id)
        if experimental_frame:
            ball = experimental_frame.get("ball")
            if ball and ball.get("image_bbox"):
                draw_bbox(right, ball["image_bbox"], (60, 245, 80), f"EXP {ball.get('reliability_state', '')}")
            for rejected in experimental_frame.get("rejected_ball_candidates", []):
                if rejected.get("image_bbox"):
                    draw_bbox(right, rejected["image_bbox"], (0, 95, 255), "REJECTED ALT")
        else:
            for candidate in raw_by_frame.get(frame_id, []):
                accepted = candidate.get("validation_decision") == "ACCEPTED"
                draw_bbox(right, candidate["image_bbox"], (60, 245, 80) if accepted else (0, 95, 255), "ACCEPTED" if accepted else "REJECTED")

        cv2.rectangle(left, (0, 0), (640, 34), (7, 15, 11), -1)
        cv2.rectangle(right, (0, 0), (640, 34), (7, 15, 11), -1)
        cv2.putText(left, "ORIGINAL PIPELINE / FOOTAGE", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(right, "EXPERIMENTAL / TEMPORAL EVIDENCE", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .52, (70, 245, 100), 1, cv2.LINE_AA)
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[:360, :640] = left
        canvas[:360, 640:] = right
        canvas[360:] = (8, 17, 13)
        cv2.putText(canvas, f"CASE {case['case_id']} | FRAME {frame_id} | {frame_id / fps:.3f}s", (20, 394), cv2.FONT_HERSHEY_SIMPLEX, .62, (220, 238, 228), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"CENTRE FRAME: {case['source_frame_id']}  STATE: {case.get('experimental_state')}", (20, 422), cv2.FONT_HERSHEY_SIMPLEX, .52, (88, 230, 145), 1, cv2.LINE_AA)
        text = "Evidence: " + ", ".join(case["diagnostic_tags"] or case["categories"])
        for index, line in enumerate(wrap_text(text)):
            cv2.putText(canvas, line, (20, 458 + index * 24), cv2.FONT_HERSHEY_SIMPLEX, .48, (178, 196, 186), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Review: CORRECT / INCORRECT / UNCERTAIN-NOT VISIBLE", (20, 650), cv2.FONT_HERSHEY_SIMPLEX, .49, (80, 190, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Trajectory smoothness is not ground truth.", (20, 680), cv2.FONT_HERSHEY_SIMPLEX, .45, (135, 155, 145), 1, cv2.LINE_AA)
        draw_pitch_plot(canvas, (700, 400, 540, 280), trail, case["source_frame_id"])
        if frame_id == case["source_frame_id"]:
            cv2.rectangle(canvas, (3, 3), (1276, 716), (70, 220, 255), 3)
            centre_image = canvas.copy()
        writer.write(canvas)
    writer.release()
    cap.release()
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(intermediate),
            "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-an", str(clip_path),
        ],
        check=True,
    )
    intermediate.unlink()
    if centre_image is None:
        raise RuntimeError(f"could not render centre frame {case['source_frame_id']}")
    return centre_image


def write_review_html(output: Path, manifest: dict[str, Any]) -> None:
    options = "".join(
        f'<option value="{case["case_id"]}">{case["case_id"]} — frame {case["source_frame_id"]} — {case["experimental_state"]}</option>'
        for case in manifest["cases"]
    )
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>RE:PLAY Ball Reality Review</title>
<style>body{{margin:0;background:#07100c;color:#e6f2eb;font:15px system-ui}}main{{max-width:1180px;margin:auto;padding:24px}}h1{{color:#b8ff3d}}video{{width:100%;background:#000;border:1px solid #294236}}.panel{{background:#0d1914;border:1px solid #294236;padding:16px;margin:14px 0;border-radius:9px}}button,select,input,textarea{{background:#14231b;color:#eef7f1;border:1px solid #3a5748;padding:10px;margin:5px}}button{{cursor:pointer}}button[data-v="CORRECT_BALL"]{{border-color:#7ee35f}}button[data-v="INCORRECT_BALL"]{{border-color:#ff6574}}button[data-v="UNCERTAIN_NOT_VISIBLE"]{{border-color:#ffbf55}}.active{{outline:3px solid #b8ff3d}}small{{color:#91a69b}}label{{display:block;margin-top:8px}}textarea{{width:95%;height:65px}}</style></head>
<body><main><h1>RE:PLAY — Ball Tracking Reality Check</h1><p>Predictions are evidence, not labels. Review the centre frame plus the surrounding temporal context.</p>
<div class="panel"><select id="case">{options}</select><video id="clip" controls></video><pre id="evidence"></pre></div>
<div class="panel"><button data-v="CORRECT_BALL">CORRECT BALL</button><button data-v="INCORRECT_BALL">INCORRECT BALL</button><button data-v="UNCERTAIN_NOT_VISIBLE">UNCERTAIN / NOT VISIBLE</button>
<label>Optional corrected source-image centre <input id="x" type="number" step="0.1" placeholder="x px"><input id="y" type="number" step="0.1" placeholder="y px"></label><label>Reviewer <input id="reviewer"></label><label>Notes<textarea id="notes"></textarea></label><button id="save">Save locally</button><button id="download">Download decisions JSON</button><small id="status"></small></div></main>
<script>const manifest={json.dumps(manifest)};const byId=Object.fromEntries(manifest.cases.map(x=>[x.case_id,x]));let decisions=JSON.parse(localStorage.getItem('replay-ball-review')||'{{}}');let selected=null;const q=id=>document.getElementById(id);function show(){{const c=byId[q('case').value];q('clip').src=c.clip;q('evidence').textContent=JSON.stringify({{frame:c.source_frame_id,scope:c.pipeline_scope,original_state:c.original_state,experimental_state:c.experimental_state,categories:c.categories,tags:c.diagnostic_tags}},null,2);const d=decisions[c.case_id]||{{}};selected=d.decision||null;q('x').value=d.corrected_ball_center_px?.[0]??'';q('y').value=d.corrected_ball_center_px?.[1]??'';q('reviewer').value=d.reviewer||'';q('notes').value=d.notes||'';document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('active',b.dataset.v===selected));}}q('case').onchange=show;document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>{{selected=b.dataset.v;showButtons();}});function showButtons(){{document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('active',b.dataset.v===selected));}}q('save').onclick=()=>{{if(!selected||!q('reviewer').value){{q('status').textContent='Choose a decision and enter reviewer.';return}}const x=q('x').value,y=q('y').value;if((x==='')!==(y==='')){{q('status').textContent='Supply both x and y, or neither.';return}}decisions[q('case').value]={{case_id:q('case').value,decision:selected,corrected_ball_center_px:x===''?null:[Number(x),Number(y)],reviewer:q('reviewer').value,reviewed_at:new Date().toISOString(),notes:q('notes').value||null}};localStorage.setItem('replay-ball-review',JSON.stringify(decisions));q('status').textContent='Saved in this browser. Download JSON to persist as a file.'}};q('download').onclick=()=>{{const payload={{schema_version:'replay.ball-human-review.v1',manifest:'review_manifest.json',decisions:Object.values(decisions)}};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{{type:'application/json'}}));a.download='human_review_decisions.json';a.click();}};show();</script></body></html>"""
    (output / "review.html").write_text(html, encoding="utf-8")


def build_audit(original: dict[str, Any], experimental: dict[str, Any], audit: list[dict[str, Any]], raw: list[dict[str, Any]]) -> dict[str, Any]:
    original_by_frame = map_by_frame(original["frames"])
    transitions = Counter()
    replaced = []
    for row in audit:
        old = original_by_frame[row["frame_id"]]
        old_state = "MISSING" if old.get("ball") is None else old["ball"]["observation_state"].upper()
        transitions[f"{old_state}->{row['state']}"] += 1
        if old_state == "MISSING":
            replaced.append(row)
    observed_replacements = [row for row in replaced if row["state"] == "OBSERVED"]
    steps = []
    for left, right in zip(observed_replacements, observed_replacements[1:]):
        if right["frame_id"] == left["frame_id"] + 1:
            steps.append(math.hypot(right["x_m"] - left["x_m"], right["y_m"] - left["y_m"]) / .04)
    near_penalty = [
        row for row in raw
        if row.get("nearest_field_marking", "").startswith("penalty_spot")
        and row.get("field_marking_distance", 999) <= 2.1
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": {"scenario_frames": len(audit), "source_frames": 750},
        "original_state_counts": dict(Counter(
            "MISSING" if frame.get("ball") is None else frame["ball"]["observation_state"].upper()
            for frame in original["frames"]
        )),
        "experimental_state_counts": dict(Counter(row["state"] for row in audit)),
        "state_transitions": dict(transitions),
        "why_availability_was_100_percent_before_unknown_policy": {
            "original_missing_frames": len(replaced),
            "became_detector_backed_observed": sum(row["state"] == "OBSERVED" for row in replaced),
            "became_inferred": sum(row["state"] == "INFERRED" for row in replaced),
            "prior_five_frame_inference_horizon_filled_every_remaining_gap": True,
            "accuracy_implication": "None; availability is not correctness.",
        },
        "original_missing_replacement_run": {
            "frame_start": min(row["frame_id"] for row in replaced),
            "frame_end": max(row["frame_id"] for row in replaced),
            "minimum_detector_confidence": min(row["confidence"] for row in observed_replacements),
            "maximum_detector_confidence": max(row["confidence"] for row in observed_replacements),
            "maximum_camera_compensated_step_speed_mps": max(steps) if steps else None,
            "interpretation": "Temporally smooth detector evidence, not independent truth.",
        },
        "unknown_policy": {
            "maximum_inferred_frames": 3,
            "unknown_frames": [row["frame_id"] for row in audit if row["state"] == "UNKNOWN"],
            "rule": "No location is exported after the experimental 120 ms inference horizon.",
        },
        "penalty_spot_audit": {
            "near_penalty_candidate_count": len(near_penalty),
            "accepted_near_penalty_candidate_count": sum(row.get("validation_decision") == "ACCEPTED" for row in near_penalty),
            "candidate_frames": sorted({row["frame_id"] for row in near_penalty}),
            "claim_boundary": "Rejection is algorithmic until a human reviewer labels the footage.",
        },
        "identity_consistency": {
            "persistent_physical_ball_identity_verified": False,
            "reason": "Per-frame candidate IDs and trajectory association do not independently establish physical-ball identity.",
        },
        "independent_accuracy_metrics": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--original-scenario", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--experimental-dir", type=Path, default=DEFAULT_EXPERIMENTAL_DIR)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--reliability-dir", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.output_dir / "review_manifest.json").exists():
        parser.error("output already contains a review manifest; choose a new run directory")
    clips = args.output_dir / "clips"
    visuals = args.output_dir / "visuals"
    clips.mkdir(parents=True, exist_ok=True)
    visuals.mkdir(parents=True, exist_ok=True)

    queue = json.loads(args.queue.read_text(encoding="utf-8"))
    original = json.loads(args.original_scenario.read_text(encoding="utf-8"))
    experimental = json.loads((args.experimental_dir / "experimental_scenario.json").read_text(encoding="utf-8"))
    audit = json.loads((args.experimental_dir / "ball_audit.json").read_text(encoding="utf-8"))
    validated = load_jsonl(args.reliability_dir / "validated_ball_track.jsonl")
    raw = load_jsonl(args.reliability_dir / "raw_ball_candidates.jsonl")
    manifest = build_manifest(queue, original, experimental, audit, validated, raw, args.video, args.output_dir)

    original_by_frame = map_by_frame(original["frames"])
    experimental_by_frame = map_by_frame(experimental["frames"])
    audit_by_frame = map_by_frame(audit)
    validated_by_frame = map_by_frame(validated)
    raw_by_frame = map_by_frame(raw, multiple=True)
    cap = cv2.VideoCapture(str(args.video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()
    centres = []
    for case in manifest["cases"]:
        centres.append(render_clip(
            case, args.video, args.output_dir / case["clip"], original_by_frame,
            experimental_by_frame, audit_by_frame, validated_by_frame, raw_by_frame, fps,
        ))
    thumbs = [cv2.resize(image, (426, 240)) for image in centres]
    rows = [np.hstack(thumbs[index:index + 3]) for index in range(0, 15, 3)]
    contact = np.vstack(rows)
    cv2.imwrite(str(visuals / "review_cases_contact_sheet.jpg"), contact, [cv2.IMWRITE_JPEG_QUALITY, 92])

    audit_payload = build_audit(original, experimental, audit, raw)
    decisions = {
        "schema_version": "replay.ball-human-review.v1",
        "manifest": str((args.output_dir / "review_manifest.json").resolve()),
        "claim_boundary": "No decisions supplied; predictions have not been promoted to labels.",
        "decisions": [],
    }
    metrics = {
        "status": "PENDING_HUMAN_REVIEW", "total_cases": len(manifest["cases"]),
        "reviewed_cases": 0, "pending_cases": len(manifest["cases"]),
        "decision_counts": {name: 0 for name in ["CORRECT_BALL", "INCORRECT_BALL", "UNCERTAIN_NOT_VISIBLE"]},
        "correct_accepted_observations": 0, "confirmed_false_positives": 0,
        "incorrect_candidate_switches": 0, "false_negatives_with_supplied_correction": 0,
        "targeted_reviewed_observation_precision": None, "overall_recall": None, "overall_accuracy": None,
        "metric_scope": "No independent decisions yet; no accuracy conclusion is supported.",
    }
    unresolved = {
        "unresolved_case_ids": [case["case_id"] for case in manifest["cases"]],
        "reason": "Independent human review has not yet been performed.",
    }
    recommendations = {
        "recommended_experimental_fixes": [
            "Keep UNKNOWN after the three-frame inference horizon; do not extend trajectories for coverage.",
            "Require human review before treating suspected penalty-spot rejections as verified false positives.",
            "Measure reacquisition correctness on labelled before/after-occlusion clips.",
            "Retain rejected alternatives and per-frame candidate lineage in every export.",
            "Do not use ground-plane ball coordinates as verified for airborne play.",
        ],
        "production_defaults_changed": False,
    }
    for name, payload in [
        ("review_manifest.json", manifest), ("human_review_decisions.json", decisions),
        ("temporal_audit.json", audit_payload), ("review_metrics.json", metrics),
        ("unresolved_cases.json", unresolved), ("recommendations.json", recommendations),
    ]:
        (args.output_dir / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_review_html(args.output_dir, manifest)
    print(json.dumps({
        "output_dir": str(args.output_dir), "review_cases": len(manifest["cases"]),
        "clips": len(list(clips.glob("*.mp4"))),
        "experimental_state_counts": audit_payload["experimental_state_counts"],
        "human_review_status": metrics["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
