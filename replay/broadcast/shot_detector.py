"""Camera cut and broadcast shot transition detection using OpenCV and PySceneDetect.

Detects hard cuts, soft cuts, dissolves, fades, and broadcast replay stingers
across variable resolution, FPS, and duration.
Every detected transition establishes a broadcast segment boundary with explicit
recalibration and tracker reset semantics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.schemas import BroadcastSegment, BroadcastSegmentType, CameraCut, CameraScale

logger = logging.getLogger("broadcast.shot_detector")

_LAST_VETOED_TRANSITIONS: List[Dict[str, Any]] = []


def get_last_vetoed_transitions() -> List[Dict[str, Any]]:
    """Return the list of soft-transition candidates rejected by the continuity veto in the most recent run."""
    return list(_LAST_VETOED_TRANSITIONS)



def _detect_transitions_opencv_multi(
    video_path: str,
    config: BroadcastConfig,
) -> Tuple[List[CameraCut], int, float, Tuple[int, int]]:
    """Multi-detector OpenCV engine for broadcast camera transitions.

    Combines:
    1. ContentDetector (normalized HSV frame-to-frame delta)
    2. AdaptiveDetector (local rolling window median comparison)
    3. ThresholdDetector (luminance drop / fade-to-black and recovery)
    4. DissolveDetector (multi-frame windowed 3D histogram distance & variance)
    5. GraphicTransitionDetector (pitch green dip-and-recover replay stingers)

    Protected by false-cut guards for fast pans, zooms, motion, and lighting shifts.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    # Convert semantic parameters using actual FPS
    if config.min_scene_len_frames != 15:
        min_scene_frames = config.min_scene_len_frames
    else:
        min_scene_frames = max(8, int(round(fps * config.min_scene_len_seconds)))

    merge_frames = max(4, int(round(fps * config.merge_tolerance_seconds)))
    adapt_window = max(4, int(round(fps * config.adaptive_window_seconds)))
    dissolve_step = max(2, int(round(fps * config.dissolve_window_seconds)))

    proc_w, proc_h = 160, 90

    # Extract downscaled features
    frames_hsv: List[np.ndarray] = []
    frames_hist3d: List[np.ndarray] = []
    frames_green: List[float] = []
    frames_val: List[float] = []
    frames_gray: List[np.ndarray] = []

    lower_g = np.array([35, 35, 35], dtype=np.uint8)
    upper_g = np.array([85, 255, 255], dtype=np.uint8)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        small = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # 3D RGB histogram (8x8x8 = 512 bins) normalized with L1 norm
        hist3d = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist3d, hist3d, 1.0, 0.0, cv2.NORM_L1)

        # Pitch green ratio
        g_mask = cv2.inRange(hsv.astype(np.uint8), lower_g, upper_g)
        g_ratio = float(np.count_nonzero(g_mask) / (proc_w * proc_h))

        frames_hsv.append(hsv)
        frames_hist3d.append(hist3d)
        frames_green.append(g_ratio)
        frames_val.append(float(np.mean(hsv[:, :, 2])))
        frames_gray.append(gray)

    cap.release()
    N = len(frames_hsv)
    actual_total_frames = max(total_frames, N)

    if N <= 1:
        return [], actual_total_frames, fps, (w, h)

    # 1. Compute frame-to-frame HSV deltas and 3D histogram distances
    deltas = np.zeros(N, dtype=np.float32)
    hist_dists = np.zeros(N, dtype=np.float32)

    for i in range(1, N):
        hsv_c = frames_hsv[i]
        hsv_p = frames_hsv[i - 1]
        h_diff = np.abs(hsv_c[:, :, 0] - hsv_p[:, :, 0])
        h_diff = np.minimum(h_diff, 180.0 - h_diff) / 90.0 * 100.0
        s_diff = np.abs(hsv_c[:, :, 1] - hsv_p[:, :, 1]) / 255.0 * 100.0
        v_diff = np.abs(hsv_c[:, :, 2] - hsv_p[:, :, 2]) / 255.0 * 100.0
        deltas[i] = (np.mean(h_diff) + np.mean(s_diff) + np.mean(v_diff)) / 3.0
        hist_dists[i] = cv2.compareHist(frames_hist3d[i], frames_hist3d[i - 1], cv2.HISTCMP_BHATTACHARYYA)

    # Windowed features for dissolve detection
    step_deltas = np.zeros(N, dtype=np.float32)
    step_hists = np.zeros(N, dtype=np.float32)

    for i in range(dissolve_step, N):
        hsv_c = frames_hsv[i]
        hsv_p = frames_hsv[i - dissolve_step]
        h_diff = np.abs(hsv_c[:, :, 0] - hsv_p[:, :, 0])
        h_diff = np.minimum(h_diff, 180.0 - h_diff) / 90.0 * 100.0
        s_diff = np.abs(hsv_c[:, :, 1] - hsv_p[:, :, 1]) / 255.0 * 100.0
        v_diff = np.abs(hsv_c[:, :, 2] - hsv_p[:, :, 2]) / 255.0 * 100.0
        step_deltas[i] = (np.mean(h_diff) + np.mean(s_diff) + np.mean(v_diff)) / 3.0
        step_hists[i] = cv2.compareHist(frames_hist3d[i], frames_hist3d[i - dissolve_step], cv2.HISTCMP_BHATTACHARYYA)

    raw_candidates: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Detector 1: Content Detector (Hard cuts)
    # -------------------------------------------------------------------------
    for i in range(1, N):
        if deltas[i] >= config.cut_threshold:
            raw_candidates.append({
                "frame": i,
                "transition_type": "HARD_CUT",
                "score": float(deltas[i]),
                "detector": "content_detector",
                "confidence": min(1.0, float(deltas[i]) / 40.0),
                "content_score": float(deltas[i]),
                "histogram_evidence": float(hist_dists[i]),
                "adaptive_score": None,
            })

    # -------------------------------------------------------------------------
    # Detector 2: Adaptive Detector (Relative local spike)
    # -------------------------------------------------------------------------
    for i in range(adapt_window, N - adapt_window):
        win = deltas[i - adapt_window : i + adapt_window + 1]
        med = float(np.median(win))
        if deltas[i] >= 16.0 and deltas[i] >= 2.5 * max(1.0, med):
            # False-cut guard: Fast camera pan across pitch grass
            if frames_green[i] > 0.35 and frames_green[i - 1] > 0.35 and hist_dists[i] < 0.15:
                continue
            raw_candidates.append({
                "frame": i,
                "transition_type": "HARD_CUT",
                "score": float(deltas[i]),
                "detector": "adaptive_detector",
                "confidence": min(1.0, float(deltas[i]) / 30.0),
                "content_score": float(deltas[i]),
                "histogram_evidence": float(hist_dists[i]),
                "adaptive_score": float(deltas[i] / max(1.0, med)),
            })

    # -------------------------------------------------------------------------
    # Detector 3: Threshold Detector (Fades and dips to black)
    # -------------------------------------------------------------------------
    in_dip = False
    dip_start = 0
    for i in range(1, N):
        if frames_val[i] < 45.0 and not in_dip:
            in_dip = True
            dip_start = i
        elif frames_val[i] >= 50.0 and in_dip:
            in_dip = False
            dip_end = i
            dip_dur = dip_end - dip_start
            if 2 <= dip_dur <= int(round(fps * 1.5)):
                # Transition at recovery of new scene
                raw_candidates.append({
                    "frame": dip_end,
                    "transition_type": "FADE",
                    "score": float(frames_val[dip_end] - frames_val[dip_start]),
                    "detector": "threshold_fade_detector",
                    "confidence": 0.85,
                    "content_score": float(deltas[dip_end]),
                    "histogram_evidence": float(hist_dists[dip_end]),
                    "adaptive_score": None,
                })
                # If the dip is long enough (> 0.25s), also mark onset
                if dip_dur >= int(round(fps * 0.25)):
                    raw_candidates.append({
                        "frame": dip_start,
                        "transition_type": "FADE",
                        "score": 30.0,
                        "detector": "threshold_fade_detector",
                        "confidence": 0.80,
                        "content_score": float(deltas[dip_start]),
                        "histogram_evidence": float(hist_dists[dip_start]),
                        "adaptive_score": None,
                    })

    # -------------------------------------------------------------------------
    # Detector 4: Dissolve Detector (Multi-frame cross-dissolves)
    # -------------------------------------------------------------------------
    for i in range(dissolve_step, N - dissolve_step):
        # Local peak in multi-frame 3D histogram distance
        is_peak = (step_hists[i] >= np.max(step_hists[max(0, i - 2) : min(N, i + 3)]))
        if is_peak and step_hists[i] >= 0.38 and np.max(deltas[i - dissolve_step + 1 : i + 1]) < 24.0:
            # False-cut guard 1: check structural continuity under lighting / exposure shift
            gc = frames_gray[i].astype(np.float32)
            gp = frames_gray[i - dissolve_step].astype(np.float32)
            gc_std = float(np.std(gc))
            gp_std = float(np.std(gp))
            if gc_std > 1e-3 and gp_std > 1e-3:
                ncc = float(np.mean(((gc - np.mean(gc)) / gc_std) * ((gp - np.mean(gp)) / gp_std)))
                if ncc > 0.75:
                    # Structural continuity remains intact (pure exposure/lighting shift)
                    continue

            # False-cut guard 2: check continuous spatial shift during pan across pitch
            if frames_green[i] > 0.35 and frames_green[i - dissolve_step] > 0.35 and step_hists[i] < 0.40:
                continue

            raw_candidates.append({
                "frame": i,
                "transition_type": "DISSOLVE",
                "score": float(step_hists[i] * 50.0),
                "detector": "dissolve_detector",
                "confidence": min(1.0, float(step_hists[i]) / 0.55),
                "content_score": float(step_deltas[i]),
                "histogram_evidence": float(step_hists[i]),
                "adaptive_score": None,
            })

    # -------------------------------------------------------------------------
    # Detector 5: Replay Stinger / Transition Graphic Detector
    # -------------------------------------------------------------------------
    for i in range(10, N - 10):
        if frames_green[i - 5] > 0.35 and frames_green[i] < 0.10:
            # Look ahead for recovery back to pitch green within 0.2s - 1.2s
            max_stinger_lookahead = min(N, i + int(round(fps * 1.2)))
            for j in range(i + 3, max_stinger_lookahead):
                if frames_green[j] > 0.35:
                    raw_candidates.append({
                        "frame": j,
                        "transition_type": "GRAPHIC_TRANSITION",
                        "score": 35.0,
                        "detector": "stinger_detector",
                        "confidence": 0.85,
                        "content_score": float(deltas[j]),
                        "histogram_evidence": float(hist_dists[j]),
                        "adaptive_score": None,
                    })
                    break

    # -------------------------------------------------------------------------
    # Detector Fusion & Conservative Non-Maximum Suppression
    # -------------------------------------------------------------------------
    raw_candidates.sort(key=lambda x: x["frame"])

    type_priority = {
        "GRAPHIC_TRANSITION": 5,
        "FADE": 4,
        "DISSOLVE": 3,
        "HARD_CUT": 2,
        "UNKNOWN_TRANSITION": 1,
    }

    merged_candidates: List[Dict[str, Any]] = []

    for c in raw_candidates:
        if not merged_candidates:
            merged_candidates.append({
                "frame": c["frame"],
                "transition_type": c["transition_type"],
                "score": c["score"],
                "confidence": c["confidence"],
                "detectors": [c["detector"]],
                "content_score": c["content_score"],
                "adaptive_score": c["adaptive_score"],
                "histogram_evidence": c["histogram_evidence"],
            })
        else:
            prev_m = merged_candidates[-1]
            dist = c["frame"] - prev_m["frame"]

            if dist <= merge_frames:
                # Merge into single candidate
                if c["detector"] not in prev_m["detectors"]:
                    prev_m["detectors"].append(c["detector"])

                # Update transition type if higher priority
                if type_priority.get(c["transition_type"], 0) > type_priority.get(prev_m["transition_type"], 0):
                    prev_m["transition_type"] = c["transition_type"]
                    prev_m["frame"] = c["frame"]

                # Update confidence and scores
                prev_m["confidence"] = max(prev_m["confidence"], c["confidence"])
                prev_m["score"] = max(prev_m["score"], c["score"])
                if c["content_score"] is not None:
                    prev_m["content_score"] = max(prev_m.get("content_score", 0.0), c["content_score"])
                if c["adaptive_score"] is not None:
                    prev_m["adaptive_score"] = c["adaptive_score"]
                if c["histogram_evidence"] is not None:
                    prev_m["histogram_evidence"] = max(prev_m.get("histogram_evidence", 0.0), c["histogram_evidence"])
            elif dist >= min_scene_frames:
                merged_candidates.append({
                    "frame": c["frame"],
                    "transition_type": c["transition_type"],
                    "score": c["score"],
                    "confidence": c["confidence"],
                    "detectors": [c["detector"]],
                    "content_score": c["content_score"],
                    "adaptive_score": c["adaptive_score"],
                    "histogram_evidence": c["histogram_evidence"],
                })

    # -------------------------------------------------------------------------
    # Detector Post-Processing: Continuity Veto for Soft Transitions
    # -------------------------------------------------------------------------
    global _LAST_VETOED_TRANSITIONS
    approved_candidates: List[Dict[str, Any]] = []
    vetoed_candidates: List[Dict[str, Any]] = []

    veto_enabled = getattr(config, "continuity_veto_enabled", True)
    veto_window = max(6, int(round(fps * getattr(config, "continuity_span_seconds", 0.35))))
    hist_thresh = float(getattr(config, "continuity_hist_veto_threshold", 0.20))
    ncc_thresh = float(getattr(config, "continuity_ncc_veto_threshold", 0.55))
    perm_v_thresh = float(getattr(config, "continuity_perm_v_threshold", 5.0))

    for m in merged_candidates:
        if not veto_enabled:
            approved_candidates.append(m)
            continue

        f = m["frame"]
        ttype = m["transition_type"]
        dets = m["detectors"]

        # 1. Hard Cut Safety: Obvious hard cuts supported by strong content delta are NEVER vetoed
        is_hard_cut = (ttype == "HARD_CUT")
        has_strong_cut = ("content_detector" in dets and (m.get("content_score") or 0.0) >= config.cut_threshold)
        if is_hard_cut and has_strong_cut:
            approved_candidates.append(m)
            continue

        # 2. Stinger Safety: Graphic transitions / stingers are preserved
        if ttype == "GRAPHIC_TRANSITION" or "stinger_detector" in dets:
            approved_candidates.append(m)
            continue

        # 3. Soft Transition Contract: Evaluate continuity evidence across window
        is_soft = ttype in ["DISSOLVE", "FADE", "UNKNOWN_TRANSITION"] or (
            len(dets) == 1 and dets[0] in ["dissolve_detector", "threshold_fade_detector"]
        )

        if not is_soft or (f - veto_window < 0) or (f + veto_window >= N):
            approved_candidates.append(m)
            continue

        # Pre- and post-window scene comparison
        h_pre = frames_hist3d[f - veto_window]
        h_post = frames_hist3d[f + veto_window]
        span_hist = float(cv2.compareHist(h_pre, h_post, cv2.HISTCMP_BHATTACHARYYA))

        g_pre = frames_gray[f - veto_window]
        g_post = frames_gray[f + veto_window]
        shift, phase_resp = cv2.phaseCorrelate(np.float32(g_pre), np.float32(g_post))
        gc_std = float(np.std(g_post))
        gp_std = float(np.std(g_pre))
        if gc_std > 1e-3 and gp_std > 1e-3:
            ncc = float(np.mean(((g_post - np.mean(g_post)) / gc_std) * ((g_pre - np.mean(g_pre)) / gp_std)))
        else:
            ncc = 0.0

        v_pre = frames_val[f - veto_window]
        v_mid = frames_val[f]
        v_post = frames_val[f + veto_window]
        perm_v = abs(v_post - v_pre)
        dip_depth = abs(v_mid - v_pre)

        green_pre = frames_green[f - veto_window]
        green_post = frames_green[f + veto_window]
        pitch_continuous = (green_pre > 0.35 and green_post > 0.35)

        # Scene continuity conditions:
        # A true transition moves the broadcast to a new scene/shot with a distinct color histogram.
        # If pre- and post-window histogram distance is tiny (< 0.20), structural continuity is high (ncc > 0.55),
        # permanent luminance shift is negligible (< 5.0), and both views show continuous pitch,
        # then the soft transition hypothesis is strongly contradicted by continuous-scene evidence.
        hist_continuous = (span_hist < hist_thresh)
        struct_continuous = (ncc > ncc_thresh or phase_resp > 0.35)
        lighting_recovered = (perm_v < perm_v_thresh)
        weak_dissolve = ((m.get("content_score") or 0.0) < 20.0 and "content_detector" not in dets)

        strong_continuity = hist_continuous and struct_continuous and lighting_recovered and pitch_continuous

        if strong_continuity and weak_dissolve:
            veto_record = {
                "candidate_frame": f,
                "candidate_timestamp": round(f / fps, 3),
                "original_detectors": dets,
                "transition_type": ttype,
                "continuity_evidence": {
                    "span_hist": round(span_hist, 4),
                    "ncc": round(ncc, 4),
                    "phase_resp": round(phase_resp, 4),
                    "perm_v": round(perm_v, 2),
                    "dip_depth": round(dip_depth, 2),
                    "green_pre": round(green_pre, 3),
                    "green_post": round(green_post, 3),
                },
                "dissolve_fade_evidence": {
                    "content_score": m.get("content_score"),
                    "histogram_evidence": m.get("histogram_evidence"),
                    "adaptive_score": m.get("adaptive_score"),
                },
                "veto_reason": (
                    "CONTINUOUS_SHOT: Pre- and post-window scene geometry and color histogram remain "
                    "continuous across candidate boundary (span_hist < 0.20, ncc > 0.55, perm_v < 5.0), "
                    "indicating transient lighting/motion fluctuation within the same continuous shot "
                    "rather than a true scene transition."
                ),
            }
            vetoed_candidates.append(veto_record)
            logger.info(
                "Continuity veto rejected soft candidate at frame %d (t=%.2fs): %s",
                f, f / fps, veto_record["veto_reason"],
            )
        else:
            approved_candidates.append(m)

    _LAST_VETOED_TRANSITIONS = vetoed_candidates

    # Assemble canonical CameraCut objects
    cuts: List[CameraCut] = []
    for idx, m in enumerate(approved_candidates):
        f_idx = m["frame"]
        cut_id = f"cut_{idx + 1:04d}"
        t_sec = round(f_idx / fps, 3)
        ttype = m["transition_type"]
        if ttype not in ["HARD_CUT", "FADE", "DISSOLVE", "GRAPHIC_TRANSITION", "UNKNOWN_TRANSITION"]:
            ttype = "UNKNOWN_TRANSITION"

        cuts.append(
            CameraCut(
                cut_id=cut_id,
                frame_id=f_idx,
                timestamp_seconds=t_sec,
                cut_type=ttype,
                score=round(float(m["score"]), 2),
                details={
                    "detectors": m["detectors"],
                    "content_score": round(float(m["content_score"] or 0.0), 2),
                    "adaptive_score": round(float(m["adaptive_score"]), 2) if m["adaptive_score"] is not None else None,
                    "histogram_evidence": round(float(m["histogram_evidence"] or 0.0), 3),
                    "transition_type": ttype,
                    "confidence": round(float(m["confidence"]), 2),
                },
            )
        )

    logger.info("Multi-detector discovered %d broadcast cuts across %d frames (fps=%.2f)", len(cuts), N, fps)
    return cuts, actual_total_frames, fps, (w, h)


def detect_camera_cuts(
    video_path: Union[str, Path],
    config: Optional[BroadcastConfig] = None,
) -> Tuple[List[CameraCut], List[BroadcastSegment], int, float, Tuple[int, int]]:
    """Detect camera cuts and partition video into broadcast segments.

    Returns:
        (cuts, segments, total_frames, fps, (width, height))
    """
    cfg = config or BroadcastConfig()
    v_str = str(video_path)

    cuts, total_frames, fps, (w, h) = _detect_transitions_opencv_multi(v_str, cfg)
    used_detector = "opencv_multi_detector_fusion"

    # Partition total_frames into BroadcastSegments bounded by cuts
    segments: List[BroadcastSegment] = []

    if total_frames <= 0:
        return cuts, segments, 0, fps, (w, h)

    # Cut frame indices within valid clip range [1, total_frames - 1]
    cut_frames = sorted([c.frame_id for c in cuts if 0 < c.frame_id < total_frames])

    boundary_points = [0] + cut_frames + [total_frames]

    for i in range(len(boundary_points) - 1):
        s_frame = boundary_points[i]
        e_frame = boundary_points[i + 1] - 1
        if e_frame < s_frame:
            continue

        seg_id = f"seg_{i:03d}"
        s_time = round(s_frame / fps, 3)
        e_time = round((e_frame + 1) / fps, 3)
        dur = round(max(0.0, (e_frame - s_frame + 1) / fps), 3)

        cut_before = (s_frame > 0)
        cut_after = (e_frame < total_frames - 1)

        segments.append(
            BroadcastSegment(
                segment_id=seg_id,
                start_frame=s_frame,
                end_frame=e_frame,
                start_time_seconds=s_time,
                end_time_seconds=e_time,
                duration_seconds=dur,
                segment_type=BroadcastSegmentType.UNKNOWN,
                classification_confidence=0.0,
                classification_reasons=[],
                analysis_eligible=False,
                camera_cut_before=cut_before,
                camera_cut_after=cut_after,
                requires_recalibration=cut_before,
                local_tracking_boundary=cut_before,
                camera_scale=CameraScale.UNKNOWN,
                provenance={
                    "detector": used_detector,
                    "cut_threshold": cfg.cut_threshold,
                    "fps": fps,
                    "vetoed_transitions": get_last_vetoed_transitions(),
                },
            )
        )

    return cuts, segments, total_frames, fps, (w, h)
