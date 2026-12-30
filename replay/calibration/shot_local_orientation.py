"""Resolve conflicting pitch fits using image registration within each shot."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from replay.gamestate.coordinate_system import validate_homography_matrix

from replay.calibration.explicit_timeline import TIMELINE
REGISTRATION_WIDTH = 640
SAMPLE_STRIDE = 3
CONSENSUS_METERS = 8.0
MIN_CONSENSUS = 3
HALF_PITCH_WIDTH_METERS = 34.0


def project(matrix, points):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return homogeneous[:, :2] / homogeneous[:, 2:]


def register_pair(previous, current):
    """Estimate previous-to-current pixel motion with forward/backward checks."""
    points = cv2.goodFeaturesToTrack(previous, maxCorners=320, qualityLevel=0.01, minDistance=7)
    if points is None or len(points) < 18:
        return None
    params = {"winSize": (25, 25), "maxLevel": 3}
    forward, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **params)
    if forward is None or status is None:
        return None
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **params)
    if backward is None or back_status is None:
        return None
    old, new = points.reshape(-1, 2), forward.reshape(-1, 2)
    accepted = status.ravel().astype(bool) & back_status.ravel().astype(bool)
    accepted &= np.linalg.norm(old - backward.reshape(-1, 2), axis=1) < 1.25
    old, new = old[accepted], new[accepted]
    if len(old) < 18:
        return None
    matrix, mask = cv2.findHomography(old, new, cv2.RANSAC, 2.0)
    if matrix is None or mask is None:
        return None
    inliers = mask.ravel().astype(bool)
    h, w = previous.shape
    if inliers.sum() < 15 or inliers.mean() < 0.55:
        return None
    if np.any(np.ptp(old[inliers], axis=0) < (w * 0.20, h * 0.18)):
        return None
    probes = np.array([[x, y] for x in (0, w) for y in (0, h)])
    moved = project(matrix, probes)
    if not np.isfinite(moved).all() or np.max(np.linalg.norm(moved - probes, axis=1)) > w * 0.30:
        return None
    if np.linalg.det(matrix[:2, :2]) <= 0:
        return None
    return matrix


def motion_timeline(video: Path, frame_count: int, cuts: set[int], sample_frames: set[int]):
    """Build shot-bounded image-motion chains. Failed registration starts a new chain."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    scaled_width = min(width, REGISTRATION_WIDTH)
    scaled_height = round(height * scaled_width / width)
    scale = np.diag([scaled_width / width, scaled_height / height, 1.0])
    inverse_scale = np.linalg.inv(scale)
    requested = set(range(0, frame_count, SAMPLE_STRIDE)) | cuts | sample_frames | {0, frame_count - 1}
    previous = None
    chain = -1
    shot = 0
    motion = {}
    registration_breaks = []
    current_transform = np.eye(3)
    try:
        for frame in range(frame_count):
            if not capture.grab():
                raise ValueError(f"Video ended at {frame}, expected {frame_count} frames")
            if frame not in requested:
                continue
            success, image = capture.retrieve()
            if not success:
                raise ValueError(f"Cannot decode source frame {frame}")
            gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (scaled_width, scaled_height),
                              interpolation=cv2.INTER_AREA)
            if frame in cuts:
                shot += 1
            delta = register_pair(previous, gray) if previous is not None and frame not in cuts else None
            if delta is None:
                if previous is not None and frame not in cuts:
                    registration_breaks.append(frame)
                chain += 1
                current_transform = np.eye(3)
            else:
                current_transform = delta @ current_transform
                current_transform /= current_transform[2, 2]
            motion[frame] = (shot, chain, inverse_scale @ current_transform @ scale)
            previous = gray
    finally:
        capture.release()
    return motion, (width, height), registration_breaks


def pose_distance(first, second, probes):
    """Compare projected points on image support shared by two pitch poses."""
    a, b = project(first, probes), project(second, probes)
    overlap = (np.abs(a) <= (65.0, 45.0)).all(axis=1) & (np.abs(b) <= (65.0, 45.0)).all(axis=1)
    if np.count_nonzero(overlap) < 4:
        return float("inf")
    return float(np.median(np.linalg.norm(a[overlap] - b[overlap], axis=1)))


def consistent_anchors(anchors, probes):
    """Accept the dominant supported cluster and abstain on incompatible near ties."""
    distances_by_anchor = np.zeros((len(anchors), len(anchors)))
    for i, (_, first, first_motion) in enumerate(anchors):
        for j in range(i):
            _, second, second_motion = anchors[j]
            second_here = second @ second_motion @ np.linalg.inv(first_motion)
            first_here = first @ first_motion @ np.linalg.inv(second_motion)
            distances = (pose_distance(first, second_here, probes), pose_distance(second, first_here, probes))
            distances_by_anchor[i, j] = distances_by_anchor[j, i] = max(distances)
    compatible = distances_by_anchor <= CONSENSUS_METERS
    counts = compatible.sum(axis=1)
    if not len(counts) or counts.max() < MIN_CONSENSUS:
        return {}
    best = int(np.argmax(counts))
    # A near tie between locally compatible poses need not be an end ambiguity.
    # Abstain only for a rival with substantial support and a large geometric
    # discrepancy (including disjoint or nonfinite shared projection support).
    orientations_in_conflict = distances_by_anchor[best] > HALF_PITCH_WIDTH_METERS
    if np.any(orientations_in_conflict & (counts >= counts[best] * 0.80)):
        return {}
    core = [i for i, supported in enumerate(compatible[best]) if supported]
    retained = set(core)
    for i, (frame, matrix, motion) in enumerate(anchors):
        if i in retained:
            continue
        # Preserve locally supported measurements within a half pitch width of
        # the dominant bank. The strict consensus is for orientation conflicts,
        # not for flattening legitimate camera or geometry changes.
        has_local_support = any(compatible[i, j] for j in (i - 1, i + 1)
                                if 0 <= j < len(anchors) and abs(anchors[j][0] - frame) <= 24)
        if not has_local_support:
            continue
        nearest = min(core, key=lambda j: abs(anchors[j][0] - frame))
        _, core_matrix, core_motion = anchors[nearest]
        if pose_distance(matrix, core_matrix @ core_motion @ np.linalg.inv(motion), probes) <= HALF_PITCH_WIDTH_METERS:
            retained.add(i)
    return {frame: (matrix, motion) for i, (frame, matrix, motion) in enumerate(anchors) if i in retained}


def resolve_timeline(video, samples, frame_count, fps, cut_frames):
    """Return dense camera-to-pitch matrices with explicit abstentions and source frames."""
    if not frame_count or fps <= 0 or any(not 0 < cut < frame_count for cut in cut_frames):
        raise ValueError("Invalid frame timeline or cut index")
    sample_by_frame = {row["frame_id"]: row for row in samples}
    sample_ids = set(sample_by_frame)
    if len(sample_ids) != len(samples) or any(frame < 0 or frame >= frame_count for frame in sample_ids):
        raise ValueError("Sparse sample indices must be unique and inside the video")
    motion, (width, height), breaks = motion_timeline(video, frame_count, set(cut_frames), sample_ids)
    probes = np.asarray([(width * x, height * y) for x in (.15, .33, .50, .67, .85)
                         for y in (.38, .50, .64, .78, .90)])
    by_chain = defaultdict(list)
    for row in samples:
        if row.get("success") and not row.get("is_interpolated") and row.get("homography_image_to_pitch"):
            frame = row["frame_id"]
            _, chain, transform = motion[frame]
            matrix = np.asarray(row["homography_image_to_pitch"], dtype=np.float64)
            if validate_homography_matrix(matrix)[0]:
                by_chain[chain].append((frame, matrix, transform))
    accepted = {chain: consistent_anchors(anchors, probes) for chain, anchors in by_chain.items()}
    nodes = sorted(motion)
    output = []
    node_index = 0
    for frame in range(frame_count):
        while node_index + 1 < len(nodes) and nodes[node_index + 1] <= frame:
            node_index += 1
        left = nodes[node_index]
        right = nodes[min(node_index + 1, len(nodes) - 1)]
        shot, chain, transform = motion[left]
        row = {"calibration_timeline": TIMELINE, "frame_id": frame, "timestamp_ms": round(1000 * frame / fps),
               "shot_id": shot, "registration_chain": chain, "mode": "UNAVAILABLE",
               "backend": "learned_yolo_pitch_baseline", "success": False, "confidence": 0.0,
               "homography_i2p_json": None, "homography_p2i_json": None,
               "failure_reason": "No consistent shot-local calibration"}
        output.append(row)
        choices = accepted.get(chain, {})
        # Never bridge an unresolved registration interval or a camera cut.
        if not choices or (frame != left and motion[right][1] != chain):
            continue
        if frame != left:
            alpha = (frame - left) / (right - left)
            transform = (1 - alpha) * transform + alpha * motion[right][2]
        anchor = min(choices, key=lambda key: (abs(key - frame), key))
        # Do not carry an anchor indefinitely through weak or stale evidence.
        if abs(anchor - frame) > 10 * fps:
            continue
        anchor_matrix, anchor_motion = choices[anchor]
        confidence = float(sample_by_frame[anchor].get("confidence") or 0.0)
        try:
            matrix = anchor_matrix if anchor == frame else anchor_matrix @ anchor_motion @ np.linalg.inv(transform)
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            continue
        if not validate_homography_matrix(matrix)[0]:
            continue
        row.update({"success": True, "mode": "DIRECT" if anchor == frame else "HELD",
                    "method": "observed_consensus_anchor" if anchor == frame else "motion_compensated_anchor",
                    "source_anchor_frame": anchor, "confidence": confidence if anchor == frame else 0.8 * confidence,
                    "homography_i2p_json": json.dumps(matrix.tolist()),
                    "homography_p2i_json": json.dumps(inverse.tolist()), "failure_reason": None})
    return output, {"camera_cuts": sorted(cut_frames), "registration_breaks": breaks,
                    "direct_candidates": sum(len(anchors) for anchors in by_chain.values()),
                    "accepted_anchors": sorted(frame for group in accepted.values() for frame in group)}
