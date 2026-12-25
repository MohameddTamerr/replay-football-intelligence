"""Build compact, human-reviewable Stage 5b identity packages."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replay.identity.evaluation import annotation_template

VIDEOS = ("sample_match", "known_true_replay", "broadcast_replay_test")
MAX_TRACKS = {"sample_match": 50, "known_true_replay": 50, "broadcast_replay_test": 27}


def paths_for(video: str) -> tuple[Path, Path]:
    if video == "broadcast_replay_test":
        base = ROOT / "outputs" / "validation" / "stage5b_full_20261016" / video / "stage5_recovered_v4"
        return base / "track_attributes.json", base / "jersey_evidence.jsonl"
    base = ROOT / "outputs" / video / "identity"
    return base / "track_attributes.json", base / "jersey_evidence.jsonl"


def cut_frames(video: str) -> set[int]:
    path = ROOT / "outputs" / video / "broadcast" / "camera_cuts.jsonl"
    if not path.exists():
        return set()
    result = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            if row.get("is_cut") or row.get("camera_cut"):
                result.add(int(row.get("frame_id", row.get("frame", -1))))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return {frame for frame in result if frame >= 0}


def sharpness(path: str | None) -> float:
    image = cv2.imread(path) if path else None
    if image is None:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def select_tracks(by_track: Dict[int, List[Dict[str, Any]],], limit: int) -> List[int]:
    """Keep conflicts and no-evidence cases before filling with OCR candidates."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for tid, rows in by_track.items():
        numbers = {r.get("normalized_number") for r in rows if r.get("normalized_number") is not None}
        groups["conflict" if len(numbers) > 1 else "candidate" if numbers else "no_ocr"].append(tid)
    selected: List[int] = []
    # Candidate crops are reviewable; silent tracks are only included after
    # them because upstream did not preserve a crop/frame for every silent ID.
    for group in ("conflict", "candidate", "no_ocr"):
        for tid in sorted(groups[group], key=lambda t: len(by_track[t]), reverse=True):
            if len(selected) >= limit:
                return selected
            selected.append(tid)
    return selected


def select_frames(rows: List[Dict[str, Any]], cuts: set[int], maximum: int = 3) -> List[Dict[str, Any]]:
    numbers = {r.get("normalized_number") for r in rows if r.get("normalized_number") is not None}
    disagreement = len(numbers) > 1
    def score(row: Dict[str, Any]) -> float:
        return (float(row.get("crop_quality") or 0) * 20 + min(sharpness(row.get("crop_path")) / 30, 20)
                + (5 if row.get("orientation_hint") == "back" else 0)
                + (8 if row.get("normalized_number") is not None else 0)
                + (10 if disagreement else 0) + (6 if int(row.get("frame_id", -1)) in cuts else 0))
    chosen: List[Dict[str, Any]] = []
    for row in sorted(rows, key=score, reverse=True):
        if all(abs(int(row["frame_id"]) - int(old["frame_id"])) >= 12 for old in chosen):
            chosen.append(row)
        if len(chosen) == maximum:
            break
    return chosen or sorted(rows, key=score, reverse=True)[:1]


HTML = r'''<!doctype html><meta charset="utf-8"><title>Stage 5b human review</title>
<style>body{font:14px system-ui;margin:20px;background:#111;color:#eee}.card{border:1px solid #555;margin:16px 0;padding:14px}.grid{display:flex;gap:12px;flex-wrap:wrap}.crop{max-width:180px;max-height:240px}.frame{max-width:500px;max-height:300px}label{display:block;margin:6px 0}input,select,textarea{margin-left:8px}.model{color:#f5c76b}</style>
<h1>Stage 5b human identity review</h1><p>Gold fields start unknown. Amber values are model context, never labels. Enter only what you can verify visually or through approved match provenance, then download the JSON.</p><button onclick="download()">Download annotations JSON</button><div id="root"></div>
<script>fetch('review_manifest.json').then(r=>r.json()).then(p=>{window.package=p;let root=document.querySelector('#root');p.tracks.forEach(t=>{let d=document.createElement('section');d.className='card';let ex=t.examples.map(e=>`<div><img class=crop src="${e.crop_path||''}"><br><small>frame ${e.frame_id}, ${e.timestamp_ms??'?'} ms<br><span class=model>model #${e.model_candidate_number??'none'}; OCR ${e.model_ocr_confidence??'n/a'}</span></small></div>`).join('');d.innerHTML=`<h2>Track ${t.track_id}</h2><div class=model>Model team: ${t.model_team??'unknown'} · Stage 5b: ${t.identity_state} · ${t.selection_reason}</div><div class=grid>${ex}<div><img class=frame src="${t.context_frame_path||''}"><br><small>context frame ${t.context_frame_id}</small></div></div><label>Verified team <input data=f></label><label>Visible jersey number <input data=n type=number min=1 max=99></label><label>Jersey visibility <select data=j><option value=not_visible>not visible</option><option value=readable>readable</option><option value=partial>partial</option><option value=unreadable>unreadable</option></select></label><label>Occlusion <select data=o><option>unknown</option><option>none</option><option>partial</option><option>severe</option></select></label><label>Verified player ID <input data=p></label><label>Identity certainty <select data=i><option>unverified</option><option>uncertain</option><option>verified</option></select></label><label>Annotation uncertainty <select data=u><option>unknown</option><option>certain</option><option>uncertain</option></select></label><label>Notes <textarea data=x></textarea></label>`;d.dataset.track=JSON.stringify(t);root.append(d)})});function download(){let rows=[...document.querySelectorAll('.card')].flatMap(c=>{let t=JSON.parse(c.dataset.track),q=s=>c.querySelector('[data='+s+']').value,n=q('n');return t.examples.map(e=>({video_id:package.video_id,frame_id:e.frame_id,timestamp_ms:e.timestamp_ms,track_id:t.track_id,team:null,visible_jersey_number:n?Number(n):null,verified_player_id:q('p')||null,jersey_visibility:q('j'),identity_certainty:q('i'),camera_cut_boundary:e.camera_cut_boundary,notes:q('x')||null,verified_team:q('f')||null,occlusion_status:q('o'),annotation_uncertainty:q('u'),review_crop_path:e.crop_path,model_team:t.model_team,model_candidate_number:e.model_candidate_number,model_ocr_confidence:e.model_ocr_confidence,model_crop_quality:e.model_crop_quality}))});let b=new Blob([JSON.stringify({schema_version:'stage5b_ground_truth.1',video_id:package.video_id,records:rows},null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=package.video_id+'_annotations.json';a.click()}</script>'''


def build_package(video: str, out_root: Path) -> Dict[str, Any]:
    attrs_path, evidence_path = paths_for(video)
    attrs = json.loads(attrs_path.read_text(encoding="utf-8"))
    track_map = {r["track_id"]: r for r in attrs["tracks"] if r["class_name"] in ("player", "goalkeeper")}
    by_track: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for line in evidence_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["track_id"] in track_map: by_track[row["track_id"]].append(row)
    # Stage 5 only writes OCR evidence for its sampled observations.  Candidate
    # crops retain reviewable examples for otherwise silent tracks.
    manifest_path = attrs_path.parent / "candidate_crops_manifest_v2.json"
    if manifest_path.exists():
        for row in json.loads(manifest_path.read_text(encoding="utf-8")):
            tid = row.get("track_id")
            if tid in track_map and not by_track[tid]:
                by_track[tid].append({**row, "normalized_number": None,
                                      "ocr_confidence": None, "vote_weight": 0.0})
    for tid in track_map:
        by_track.setdefault(tid, [])
    out = out_root / video; crops, frames = out / "assets" / "crops", out / "assets" / "frames"
    crops.mkdir(parents=True, exist_ok=True); frames.mkdir(parents=True, exist_ok=True)
    cuts = cut_frames(video); cap = cv2.VideoCapture(str(ROOT / "data" / "test" / f"{video}.mp4")); cached = {}; tracks = []; candidates = []
    for tid in select_tracks(by_track, MAX_TRACKS[video]):
        if not by_track[tid]:
            # No crop was retained upstream; do not manufacture an image/frame.
            continue
        chosen = select_frames(by_track[tid], cuts); numbers = {r.get("normalized_number") for r in by_track[tid] if r.get("normalized_number") is not None}
        reasons = ["high-quality-or-back-view"] + (["OCR-disagreement"] if len(numbers) > 1 else []) + (["no-OCR-evidence"] if not numbers else [])
        examples = []
        for ix, row in enumerate(chosen):
            name = f"track_{tid:04d}_frame_{int(row['frame_id']):05d}_{ix}.jpg"; target = crops / name
            raw_source = row.get("crop_path")
            source = Path(raw_source) if raw_source else None
            copied = bool(source and source.is_file())
            if copied: shutil.copy2(source, target)
            ex = {"frame_id": row["frame_id"], "timestamp_ms": row.get("timestamp_ms"), "crop_path": f"assets/crops/{name}" if copied else None,
                  "model_candidate_number": row.get("normalized_number"), "model_ocr_confidence": row.get("ocr_confidence"), "model_crop_quality": row.get("crop_quality"), "camera_cut_boundary": int(row["frame_id"]) in cuts}
            examples.append(ex); candidates.append({**row, "team": track_map[tid]["team"]["label"], "crop_path": ex["crop_path"]})
        fid = int(chosen[0]["frame_id"])
        if fid not in cached:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid); ok, image = cap.read(); name = f"frame_{fid:05d}.jpg"
            if ok: cv2.imwrite(str(frames / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cached[fid] = f"assets/frames/{name}" if ok else None
        tracks.append({"track_id": tid, "model_team": track_map[tid]["team"]["label"], "identity_state": "UNKNOWN", "selection_reason": ", ".join(reasons), "context_frame_id": fid, "context_frame_path": cached[fid], "examples": examples})
    cap.release()
    manifest = {"schema_version": "stage5b_human_review.1", "video_id": video, "track_count": len(tracks), "camera_cut_source_available": bool(cuts), "tracks": tracks}
    (out / "review_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "annotations.template.json").write_text(json.dumps(annotation_template(video, candidates), indent=2), encoding="utf-8")
    (out / "review.html").write_text(HTML, encoding="utf-8")
    return {"video_id": video, "tracks_sampled": len(tracks), "examples": sum(len(t["examples"]) for t in tracks), "camera_cut_source_available": bool(cuts)}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "validation" / "stage5b_human_review_20261016")
    out = parser.parse_args().output_root; summaries = [build_package(video, out) for video in VIDEOS]
    (out / "package_summary.json").write_text(json.dumps({"packages": summaries}, indent=2), encoding="utf-8")
    print(json.dumps({"packages": summaries}, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
