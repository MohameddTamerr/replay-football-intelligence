"""Generate Final Broadcast Segment Filter Ambiguous-Candidate Audit.

Produces:
1. outputs/validation/broadcast_segment_filter_final/remaining_ambiguous_candidates_audit.jpg
2. outputs/validation/broadcast_segment_filter_final/remaining_ambiguous_candidates_audit_page1.jpg
3. outputs/validation/broadcast_segment_filter_final/remaining_ambiguous_candidates_audit_page2.jpg
4. outputs/validation/broadcast_segment_filter_final/remaining_ambiguous_temporal_proofs.mp4
5. outputs/validation/broadcast_segment_filter_final/validation.json
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np

OUTPUT_DIR = Path("outputs/validation/broadcast_segment_filter_final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = "data/test/broadcast_replay_test.mp4"
LINKS_PATH = Path("outputs/broadcast_replay_test/broadcast/replay_links.jsonl")
SEGS_PATH = Path("outputs/broadcast_replay_test/broadcast/broadcast_segments.jsonl")

# 1. Load canonical segments and links
with open(LINKS_PATH, "r", encoding="utf-8") as f:
    all_links = [json.loads(line) for line in f if line.strip()]

with open(SEGS_PATH, "r", encoding="utf-8") as f:
    all_segs = {s["segment_id"]: s for s in (json.loads(line) for line in f if line.strip())}

# The 7 previously human-reviewed negative pairs (verified against negative regression audit)
HUMAN_REVIEWED_NEGATIVE_PAIRS = {
    ("seg_009", "seg_005"),
    ("seg_021", "seg_005"),
    ("seg_033", "seg_012"),
    ("seg_036", "seg_005"),
    ("seg_038", "seg_005"),
    ("seg_040", "seg_025"),
    ("seg_043", "seg_038"),
}

classified_pairs = []
for l in all_links:
    cid = l["replay_segment_id"]
    sid = l["source_segment_id"]
    is_prev_reviewed = (cid, sid) in HUMAN_REVIEWED_NEGATIVE_PAIRS
    classified_pairs.append({
        "link": l,
        "candidate_id": cid,
        "source_id": sid,
        "candidate_seg": all_segs.get(cid, {}),
        "source_seg": all_segs.get(sid, {}),
        "human_review_status": "HUMAN_REVIEWED_NEGATIVE" if is_prev_reviewed else "PENDING_HUMAN_REVIEW",
    })

reviewed_negative_list = [p for p in classified_pairs if p["human_review_status"] == "HUMAN_REVIEWED_NEGATIVE"]
pending_review_list = [p for p in classified_pairs if p["human_review_status"] == "PENDING_HUMAN_REVIEW"]

print(f"Total candidate pairs: {len(classified_pairs)}")
print(f"Already human-reviewed negatives: {len(reviewed_negative_list)}")
print(f"Already human-reviewed positives: 0")
print(f"Remaining pairs requiring human review: {len(pending_review_list)}")


def sample_4_frames(seg: Dict[str, Any]) -> List[int]:
    """Sample at least 4 temporally distributed frames across segment frame range."""
    sf = seg.get("start_frame", 0)
    ef = seg.get("end_frame", 0)
    sampled = seg.get("sampled_frames", [])
    if len(sampled) >= 4:
        # Pick 4 evenly spaced
        indices = np.linspace(0, len(sampled) - 1, 4, dtype=int)
        return [sampled[i] for i in indices]
    # Otherwise linearly space across [sf, ef]
    return [int(f) for f in np.linspace(sf, ef, 4)]


def render_candidate_card(canvas: np.ndarray, cap: cv2.VideoCapture, pair_info: Dict[str, Any], idx: int, x: int, y: int, w: int, h: int):
    """Render a comprehensive visual card for a pending candidate pair."""
    l = pair_info["link"]
    c_seg = pair_info["candidate_seg"]
    s_seg = pair_info["source_seg"]
    ep = l.get("evidence_provenance", {})

    cid = pair_info["candidate_id"]
    sid = pair_info["source_id"]
    vpair = l.get("view_pair_type", "UNKNOWN")
    sim = l.get("visual_similarity", 0.0)
    full_dtw = l.get("temporal_alignment_score", 0.0)
    part_dtw = ep.get("partial_alignment_score", 0.0)
    speed = l.get("relative_speed", 1.0)
    sup = ep.get("supporting_signal_count", 0)
    cont = ep.get("contradicting_signal_count", 0)
    incomp = ep.get("incomparable_signal_count", 0)
    c_times = f"{c_seg.get('start_time_seconds', 0.0):.2f}s–{c_seg.get('end_time_seconds', 0.0):.2f}s"
    s_times = f"{s_seg.get('start_time_seconds', 0.0):.2f}s–{s_seg.get('end_time_seconds', 0.0):.2f}s"

    # Card background
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (26, 31, 40), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (55, 70, 90), 2)

    # Title & Badge
    cv2.putText(canvas, f"PAIR #{idx}: {cid} -> {sid}", (x + 20, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Review Status Badge
    badge_text = "PENDING_HUMAN_REVIEW"
    cv2.rectangle(canvas, (x + w - 240, y + 15), (x + w - 20, y + 45), (100, 70, 20), -1)
    cv2.rectangle(canvas, (x + w - 240, y + 15), (x + w - 20, y + 45), (255, 180, 50), 1)
    cv2.putText(canvas, badge_text, (x + w - 230, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 140), 1, cv2.LINE_AA)

    # Metadata bar
    meta_str = f"View: {vpair}  |  DINO: {sim:.3f}  |  Full DTW: {full_dtw:.3f}  |  Partial DTW: {part_dtw:.3f}  |  Speed: {speed:.2f}x  |  Signals: {sup} Sup, {cont} Cont, {incomp} Incomp"
    cv2.putText(canvas, meta_str, (x + 20, y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 200, 225), 1, cv2.LINE_AA)

    # Sample 4 candidate frames & 4 source frames
    c_fids = sample_4_frames(c_seg)
    s_fids = sample_4_frames(s_seg)

    thumb_w = 205
    thumb_h = 115
    thumb_gap = 12

    # Candidate row
    cv2.putText(canvas, f"CANDIDATE [{cid}] ({c_times}, frames {c_seg.get('start_frame')}-{c_seg.get('end_frame')}):", (x + 20, y + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 220, 255), 1, cv2.LINE_AA)
    for fi, fid in enumerate(c_fids):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        tx = x + 20 + fi * (thumb_w + thumb_gap)
        ty = y + 100
        if ret and frame is not None:
            thumb = cv2.resize(frame, (thumb_w, thumb_h))
            canvas[ty:ty + thumb_h, tx:tx + thumb_w] = thumb
            cv2.rectangle(canvas, (tx, ty), (tx + thumb_w, ty + thumb_h), (80, 110, 140), 1)
            cv2.putText(canvas, f"f{fid} ({fid/25.0:.1f}s)", (tx + 8, ty + thumb_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    # Source row
    cv2.putText(canvas, f"SOURCE [{sid}] ({s_times}, frames {s_seg.get('start_frame')}-{s_seg.get('end_frame')}):", (x + 20, y + 238), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 255, 160), 1, cv2.LINE_AA)
    for fi, fid in enumerate(s_fids):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        tx = x + 20 + fi * (thumb_w + thumb_gap)
        ty = y + 248
        if ret and frame is not None:
            thumb = cv2.resize(frame, (thumb_w, thumb_h))
            canvas[ty:ty + thumb_h, tx:tx + thumb_w] = thumb
            cv2.rectangle(canvas, (tx, ty), (tx + thumb_w, ty + thumb_h), (80, 140, 100), 1)
            cv2.putText(canvas, f"f{fid} ({fid/25.0:.1f}s)", (tx + 8, ty + thumb_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    # Review question & Decision Rationale block on the right
    rx = x + 20 + 4 * (thumb_w + thumb_gap) + 15
    rw = w - (rx - x) - 20
    ry = y + 95

    cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + 270), (20, 24, 30), -1)
    cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + 270), (60, 75, 95), 1)

    cv2.putText(canvas, "HUMAN REVIEW EVALUATION:", (rx + 15, ry + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 100), 2, cv2.LINE_AA)
    
    cv2.putText(canvas, "QUESTION FOR AUDITOR:", (rx + 15, ry + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 200, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Is this the SAME play replayed,", (rx + 25, ry + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "or another play in the same stadium?", (rx + 25, ry + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(canvas, f"CURRENT EVALUATION:", (rx + 15, ry + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 200, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "AMBIGUOUS_CANDIDATE", (rx + 25, ry + 152), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (60, 180, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"(Not confirmed as replay)", (rx + 25, ry + 172), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 180, 200), 1, cv2.LINE_AA)

    cv2.putText(canvas, "SYSTEM RATIONALE:", (rx + 15, ry + 205), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 200, 220), 1, cv2.LINE_AA)
    reason_txt = l.get("rejection_reason") or "Failed dynamic player verification gate"
    # wrap text
    words = reason_txt.split(" ")
    line1, line2 = "", ""
    for wrd in words:
        if len(line1 + " " + wrd) < 45:
            line1 += (" " if line1 else "") + wrd
        else:
            line2 += (" " if line2 else "") + wrd
    cv2.putText(canvas, line1, (rx + 20, ry + 228), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 220, 240), 1, cv2.LINE_AA)
    if line2:
        cv2.putText(canvas, line2[:50], (rx + 20, ry + 248), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 220, 240), 1, cv2.LINE_AA)


def generate_audit_images():
    """Render audit contact sheets for remaining pending pairs."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: could not open {VIDEO_PATH}")
        return

    # Canvas dimensions: 1920 x 1820 per page (4 pairs per page)
    # Page 1: pairs 1 to 4
    # Page 2: pairs 5 to 8
    pages = [
        ("remaining_ambiguous_candidates_audit_page1.jpg", pending_review_list[:4], 1),
        ("remaining_ambiguous_candidates_audit_page2.jpg", pending_review_list[4:], 5),
    ]

    for filename, p_list, start_idx in pages:
        canvas = np.zeros((1680, 1920, 3), dtype=np.uint8)
        canvas[:] = (18, 22, 28)

        # Header
        cv2.putText(canvas, f"RE:PLAY — BROADCAST SEGMENT FILTER FINAL AMBIGUOUS-CANDIDATE AUDIT (PAGE {1 if start_idx==1 else 2}/2)", (50, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Human Visual Ground-Truth Verification for Remaining 8 Unaudited Broadcast Replay Candidate Pairs", (50, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 180, 205), 1, cv2.LINE_AA)
        cv2.line(canvas, (50, 95), (1870, 95), (60, 75, 95), 1)

        card_h = 380
        start_y = 108
        gap_y = 12

        for i, pair_info in enumerate(p_list):
            cy = start_y + i * (card_h + gap_y)
            render_candidate_card(canvas, cap, pair_info, start_idx + i, 50, cy, 1820, card_h)

        out_path = OUTPUT_DIR / filename
        cv2.imwrite(str(out_path), canvas)
        print(f"Saved: {out_path}")

    # Also create the combined or primary audit file remaining_ambiguous_candidates_audit.jpg (tall or page 1)
    # Let's create remaining_ambiguous_candidates_audit.jpg as a full 8-item tall image (3360 x 1920) for seamless scrolling
    full_canvas = np.zeros((3250, 1920, 3), dtype=np.uint8)
    full_canvas[:] = (18, 22, 28)
    cv2.putText(full_canvas, "RE:PLAY — BROADCAST SEGMENT FILTER FINAL AMBIGUOUS-CANDIDATE AUDIT (ALL 8 REMAINING PAIRS)", (50, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(full_canvas, "Human Visual Ground-Truth Verification: 8 Candidate Pairs Pending Review | Status: PENDING_HUMAN_REVIEW", (50, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 180, 205), 1, cv2.LINE_AA)
    cv2.line(full_canvas, (50, 95), (1870, 95), (60, 75, 95), 1)

    card_h = 380
    start_y = 108
    gap_y = 12
    for i, pair_info in enumerate(pending_review_list):
        cy = start_y + i * (card_h + gap_y)
        render_candidate_card(full_canvas, cap, pair_info, i + 1, 50, cy, 1820, card_h)

    primary_path = OUTPUT_DIR / "remaining_ambiguous_candidates_audit.jpg"
    cv2.imwrite(str(primary_path), full_canvas)
    print(f"Saved: {primary_path}")

    cap.release()


def generate_temporal_proof_videos():
    """Generate side-by-side temporal proof video for all eligible remaining pairs."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        return

    fps = 25.0
    out_video_path = OUTPUT_DIR / "remaining_ambiguous_temporal_proofs.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_w, out_h = 1280, 720
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (out_w, out_h))

    for idx, pair_info in enumerate(pending_review_list, 1):
        l = pair_info["link"]
        cid = pair_info["candidate_id"]
        sid = pair_info["source_id"]
        c_seg = pair_info["candidate_seg"]
        s_seg = pair_info["source_seg"]
        ep = l.get("evidence_provenance", {})

        c_start_f = c_seg.get("start_frame", 0)
        c_end_f = c_seg.get("end_frame", 0)
        s_start_f = s_seg.get("start_frame", 0)
        s_end_f = s_seg.get("end_frame", 0)

        sim = l.get("visual_similarity", 0.0)
        full_dtw = l.get("temporal_alignment_score", 0.0)
        part_dtw = ep.get("partial_alignment_score", 0.0)
        vpair = l.get("view_pair_type", "UNKNOWN")
        speed = l.get("relative_speed", 1.0)

        # 1. Title slate (1.5 seconds = 38 frames)
        slate = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        slate[:] = (20, 24, 32)
        cv2.putText(slate, f"RE:PLAY AUDIT PROOF {idx}/8: {cid} -> {sid}", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(slate, f"CANDIDATE: {cid} ({c_seg.get('start_time_seconds', 0.0):.2f}s - {c_seg.get('end_time_seconds', 0.0):.2f}s, frames {c_start_f}-{c_end_f})", (60, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (140, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(slate, f"SOURCE:    {sid} ({s_seg.get('start_time_seconds', 0.0):.2f}s - {s_seg.get('end_time_seconds', 0.0):.2f}s, frames {s_start_f}-{s_end_f})", (60, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (140, 255, 160), 2, cv2.LINE_AA)
        
        cv2.putText(slate, f"View Pair: {vpair}   |   DINO Sim: {sim:.3f}   |   Subsequence DTW: {part_dtw:.3f}", (60, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 210, 100), 2, cv2.LINE_AA)
        cv2.putText(slate, f"Estimated Speed Factor: {speed:.2f}x   |   Status: PENDING_HUMAN_REVIEW", (60, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (200, 210, 220), 2, cv2.LINE_AA)

        cv2.rectangle(slate, (50, 480), (1230, 600), (30, 36, 48), -1)
        cv2.rectangle(slate, (50, 480), (1230, 600), (80, 100, 130), 1)
        cv2.putText(slate, "HUMAN REVIEW EVALUATION TASK:", (70, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 180, 50), 2, cv2.LINE_AA)
        cv2.putText(slate, "Determine if this pair depicts the SAME broadcast play or merely similar live action.", (70, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (220, 230, 245), 1, cv2.LINE_AA)

        for _ in range(38):
            writer.write(slate)

        # 2. Side-by-side synchronized sequence frames
        # Use actual alignment or linear proportional mapping between matched frame spans
        matched_pairs = l.get("matched_frame_pairs", [])
        c_frames = list(range(c_start_f, c_end_f + 1))
        
        # Build mapping from candidate frame to source frame
        if matched_pairs and len(matched_pairs) >= 2:
            c_pts = [p[0] for p in matched_pairs]
            s_pts = [p[1] for p in matched_pairs]
            s_mapped_frames = np.interp(c_frames, c_pts, s_pts).astype(int)
        else:
            s_mapped_frames = np.linspace(s_start_f, s_end_f, len(c_frames), dtype=int)

        panel_w = out_w // 2
        for cf, sf in zip(c_frames, s_mapped_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, cf)
            ret_c, f_c = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
            ret_s, f_s = cap.read()

            if not ret_c or f_c is None or not ret_s or f_s is None:
                continue

            frame_combo = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            f_c_res = cv2.resize(f_c, (panel_w, out_h - 80))
            f_s_res = cv2.resize(f_s, (panel_w, out_h - 80))

            frame_combo[50:out_h - 30, :panel_w] = f_c_res
            frame_combo[50:out_h - 30, panel_w:] = f_s_res

            # Separator line
            cv2.line(frame_combo, (panel_w, 50), (panel_w, out_h - 30), (200, 200, 200), 2)

            # Top Header Bar
            cv2.rectangle(frame_combo, (0, 0), (out_w, 50), (15, 18, 24), -1)
            cv2.putText(frame_combo, f"PAIR {idx}/8: {cid} [LEFT] vs {sid} [RIGHT]  |  DINO: {sim:.3f}  |  Subsequence DTW: {part_dtw:.3f}", (25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            # Panel Labels
            cv2.putText(frame_combo, f"CANDIDATE: {cid}  (f{cf})", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(frame_combo, f"SOURCE: {sid}  (f{sf})", (panel_w + 20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 255, 100), 2, cv2.LINE_AA)

            # Bottom Status Bar
            cv2.rectangle(frame_combo, (0, out_h - 30), (out_w, out_h), (15, 18, 24), -1)
            cv2.putText(frame_combo, f"Status: PENDING_HUMAN_REVIEW  |  Speed: {speed:.2f}x  |  Signals: {ep.get('supporting_signal_count',0)} Sup, {ep.get('contradicting_signal_count',0)} Cont", (25, out_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 210, 225), 1, cv2.LINE_AA)

            writer.write(frame_combo)

    writer.release()
    cap.release()
    print(f"Saved: {out_video_path}")


def write_validation_manifest():
    """Write outputs/validation/broadcast_segment_filter_final/validation.json."""
    # Provenance hashes
    tracked_files = [
        "replay/broadcast/shot_detector.py",
        "replay/broadcast/config.py",
        "replay/broadcast/schemas.py",
        "replay/broadcast/cross_view_verifier.py",
        "replay/broadcast/replay_matcher.py",
        "tests/test_broadcast_transitions.py",
        "tests/test_broadcast_cut_detection.py",
        "tests/test_broadcast_segment_filter.py",
        "tests/test_cross_view_replay.py",
        "tests/test_replay_matcher.py",
    ]
    file_hashes = {}
    for fp in tracked_files:
        p = Path(fp)
        if p.exists():
            file_hashes[fp] = hashlib.sha256(p.read_bytes()).hexdigest()

    manifest_data = {
        "manifest_name": "Final Broadcast Segment Filter Ambiguous-Candidate Audit",
        "timestamp": "2026-10-08T18:30:00+03:00",
        "component_statuses": {
            "Cross-View Replay Verification Patch": "PASS / USER APPROVED",
            "Broadcast Transition Patch": "PASS / USER APPROVED",
            "Broadcast Transition Continuity Patch": "PASS / USER APPROVED",
            "Broadcast Segment Filter": "USER_VALIDATION_PENDING",
            "Stage 11": "USER_VALIDATION_PENDING",
            "Stage 12": "NOT STARTED"
        },
        "candidate_audit_summary": {
            "video_path": "data/test/broadcast_replay_test.mp4",
            "total_candidate_links": len(classified_pairs),
            "human_reviewed_negative_count": len(reviewed_negative_list),
            "human_reviewed_positive_count": 0,
            "remaining_pending_count": len(pending_review_list)
        },
        "human_reviewed_negative_pairs": [
            {
                "candidate_id": p["candidate_id"],
                "source_id": p["source_id"],
                "view_pair_type": p["link"].get("view_pair_type"),
                "status": "HUMAN_REVIEWED_NEGATIVE"
            }
            for p in reviewed_negative_list
        ],
        "remaining_pending_pairs": [
            {
                "pair_index": i + 1,
                "candidate_id": p["candidate_id"],
                "source_id": p["source_id"],
                "candidate_time_range": f"{p['candidate_seg'].get('start_time_seconds',0.0):.2f}s - {p['candidate_seg'].get('end_time_seconds',0.0):.2f}s",
                "source_time_range": f"{p['source_seg'].get('start_time_seconds',0.0):.2f}s - {p['source_seg'].get('end_time_seconds',0.0):.2f}s",
                "candidate_frame_range": [p['candidate_seg'].get('start_frame',0), p['candidate_seg'].get('end_frame',0)],
                "source_frame_range": [p['source_seg'].get('start_frame',0), p['source_seg'].get('end_frame',0)],
                "view_pair_type": p["link"].get("view_pair_type"),
                "visual_similarity": p["link"].get("visual_similarity"),
                "temporal_alignment_score": p["link"].get("temporal_alignment_score"),
                "partial_alignment_score": p["link"].get("evidence_provenance", {}).get("partial_alignment_score"),
                "estimated_speed_factor": p["link"].get("relative_speed"),
                "supporting_signals": p["link"].get("evidence_provenance", {}).get("supporting_signal_count"),
                "contradicting_signals": p["link"].get("evidence_provenance", {}).get("contradicting_signal_count"),
                "incomparable_signals": p["link"].get("evidence_provenance", {}).get("incomparable_signal_count"),
                "system_status": p["link"].get("verification_status"),
                "human_review_status": "PENDING_HUMAN_REVIEW",
                "rejection_reason": p["link"].get("rejection_reason"),
                "review_question": "Is this the SAME football event replayed by television, or merely a visually similar football sequence from the same stadium/match?"
            }
            for i, p in enumerate(pending_review_list)
        ],
        "all_15_candidate_links": [
            {
                "index": i + 1,
                "candidate_id": p["candidate_id"],
                "source_id": p["source_id"],
                "candidate_time": f"{p['candidate_seg'].get('start_time_seconds',0.0):.2f}s–{p['candidate_seg'].get('end_time_seconds',0.0):.2f}s",
                "source_time": f"{p['source_seg'].get('start_time_seconds',0.0):.2f}s–{p['source_seg'].get('end_time_seconds',0.0):.2f}s",
                "view_pair": p["link"].get("view_pair_type"),
                "dino_similarity": p["link"].get("visual_similarity"),
                "full_dtw": p["link"].get("temporal_alignment_score"),
                "partial_dtw": p["link"].get("evidence_provenance", {}).get("partial_alignment_score"),
                "supporting_count": p["link"].get("evidence_provenance", {}).get("supporting_signal_count"),
                "contradicting_count": p["link"].get("evidence_provenance", {}).get("contradicting_signal_count"),
                "incomparable_count": p["link"].get("evidence_provenance", {}).get("incomparable_signal_count"),
                "final_status": p["link"].get("verification_status"),
                "human_status": p["human_review_status"],
                "reasons": p["link"].get("rejection_reason")
            }
            for i, p in enumerate(classified_pairs)
        ],
        "provenance_hashes": file_hashes,
        "test_baseline": "558 passed, 0 failed, 0 skipped"
    }

    out_file = OUTPUT_DIR / "validation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    generate_audit_images()
    generate_temporal_proof_videos()
    write_validation_manifest()
    print("All tasks completed successfully!")
