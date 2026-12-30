"""Opt-in direct calibration verifier using independent image marking evidence."""
from collections import defaultdict
import json

import cv2
import numpy as np

from replay.calibration.explicit_timeline import TIMELINE
from replay.calibration.pitch_model import PitchModel
from replay.calibration.shot_local_orientation import motion_timeline, project, pose_distance


def template():
    """Sample the canonical painted boundaries, boxes, halfway line and arcs."""
    samples = []
    for name, line in PitchModel().get_all_pitch_polylines().items():
        if name.startswith("goal_") and "area" not in name and "line" not in name:
            continue
        delta = np.diff(line, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        points = [a + np.linspace(0, 1, max(2, int(distance / .3)), endpoint=False)[:, None] * d
                  for a, d, distance in zip(line, delta, lengths)]
        if points:
            point = np.vstack(points)
            samples.append((name, point, len(line) == 2))
    return samples


MARKINGS = template()
JUNCTIONS = np.array(list(PitchModel().get_landmarks().values()), dtype=float)


class PaintEvidence:
    """Extract white line support and long oriented segments directly from pixels."""

    def __init__(self, image):
        height, width = image.shape[:2]
        self.width = min(640, width)
        self.height = round(height * self.width / width)
        self.scale = np.diag([self.width / width, self.height / height, 1.])
        small = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        turf = cv2.inRange(hsv, (30, 34, 32), (95, 255, 255))
        turf = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        self.turf = cv2.dilate(turf, np.ones((9, 9), np.uint8)).astype(bool)
        white = cv2.inRange(hsv, (0, 0, 140), (180, 88, 255))
        self.paint = np.where(self.turf, white, 0).astype(np.uint8)
        self.dist = cv2.distanceTransform(255 - self.paint, cv2.DIST_L2, 3)
        raw = cv2.HoughLinesP(self.paint, 1, np.pi / 180, 16, minLineLength=22, maxLineGap=7)
        self.segments = np.empty((0, 2, 2)) if raw is None else raw.reshape(-1, 2, 2).astype(float)

    def measure(self, matrix):
        """Score visible paint and require two observed, nonparallel line supports."""
        if not len(self.segments):
            return None
        try:
            p2i = self.scale @ np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return None
        seen = []
        straight = []
        segment_delta = self.segments[:, 1] - self.segments[:, 0]
        segment_lengths = np.linalg.norm(segment_delta, axis=1)
        unit = segment_delta / segment_lengths[:, None]
        support_names = []
        for name, points, is_straight in MARKINGS:
            xy = project(p2i, points)
            finite = np.isfinite(xy).all(axis=1)
            visible = finite & (xy[:, 0] >= 2) & (xy[:, 0] < self.width - 2)
            visible &= (xy[:, 1] >= 2) & (xy[:, 1] < self.height - 2)
            coords = xy[visible]
            if len(coords) < 6:
                continue
            u, v = np.rint(coords).astype(int).T
            near_turf = self.turf[v, u]
            coords, u, v = coords[near_turf], u[near_turf], v[near_turf]
            if len(coords) < 6:
                continue
            delta = coords[-1] - coords[0]
            length = np.linalg.norm(delta)
            if length < 16:
                continue
            close = self.dist[v, u] <= 3.
            seen.append((min(length, 160.), float(np.mean(close))))
            if np.mean(close) >= .48:
                support_names.append(name)
            if not is_straight or np.mean(close) < .48:
                continue
            direction = delta / length
            diff = self.segments - coords[0]
            perpendicular = np.abs(diff[..., 0] * direction[1] - diff[..., 1] * direction[0])
            along = diff @ direction
            overlap = np.minimum(along.max(axis=1), length) - np.maximum(along.min(axis=1), 0)
            matched = (perpendicular.max(axis=1) <= 4) & (overlap >= 15) & (np.abs(unit @ direction) >= .96)
            if np.any(matched):
                straight.append(direction)
        intersection_support = any(abs(a[0]*b[1]-a[1]*b[0]) >= .24
                                   for i,a in enumerate(straight) for b in straight[:i])
        if not seen or not intersection_support:
            return None
        score = sum(weight * hit for weight, hit in seen) / sum(weight for weight, _ in seen)
        # A junction must be close to two actually observed nonparallel segments,
        # including their endpoints. A crossing of infinite lines is insufficient.
        starts = self.segments[:, 0]
        junction_count = 0
        for point in project(p2i, JUNCTIONS):
            if not np.isfinite(point).all() or not (0 <= point[0] < self.width and 0 <= point[1] < self.height):
                continue
            offset = point - starts
            along = np.einsum("ij,ij->i", offset, unit)
            distance = np.linalg.norm(offset - along[:, None] * unit, axis=1)
            supports = unit[(distance <= 4) & (along >= -5) & (along <= segment_lengths + 5)]
            if any(abs(a[0]*b[1]-a[1]*b[0]) >= .24 for i,a in enumerate(supports) for b in supports[:i]):
                junction_count += 1
        if junction_count:
            support_names.append("observed_junction")
            score += min(.07, junction_count*.02)
        score = min(1., score)
        if score < .47:
            return None
        return score, support_names


def choose(evidence, hypotheses, probes):
    """Evaluate observed candidates. A near-tied divergent pose remains unknown."""
    scored = []
    for source, matrix in hypotheses:
        stats = evidence.measure(matrix)
        if stats is not None:
            value, names = stats
            scored.append((value, source, matrix, names))
    if not scored:
        return None, "insufficient_independent_paint"
    scored.sort(key=lambda row: -row[0])
    best = scored[0]
    for competitor in scored[1:]:
        if best[0] - competitor[0] > .12:
            break
        if pose_distance(best[2], competitor[2], probes) > 25:
            return None, "competing_geometries"
    return best, None


def candidates_at(target, sparse, motion, fps):
    """Use real direct fits as hypotheses after registration within one chain."""
    _, chain, target_motion = motion[target]
    inverse = np.linalg.inv(target_motion)
    for source, matrix in sparse.items():
        if abs(source - target) > 2 * fps or motion[source][1] != chain:
            continue
        yield source, matrix @ motion[source][2] @ inverse


def resolve(video, samples, frame_count, fps, cuts, prior=None):
    wanted = {row["frame_id"] for row in samples}
    sparse = {row["frame_id"]: np.asarray(row["homography_image_to_pitch"], dtype=float)
              for row in samples if row.get("success") and not row.get("is_interpolated")
              and row.get("homography_image_to_pitch")}
    motion, (w, h), breaks = motion_timeline(video, frame_count, set(cuts), wanted)
    probes = np.asarray([(w*x, h*y) for x in (.15,.33,.50,.67,.85) for y in (.38,.50,.64,.78,.90)])
    capture = cv2.VideoCapture(str(video))
    validated, checks = {}, []
    try:
        for frame in range(frame_count):
            if not capture.grab():
                raise ValueError(f"Cannot read frame {frame}")
            if frame not in wanted:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame}")
            hypotheses = list(candidates_at(frame, sparse, motion, fps))
            previous = prior[frame] if prior is not None else None
            if previous is not None and previous["homography_i2p"] is not None:
                # The previous shot-local estimate is a proposal only. It must
                # clear the same image evidence and ambiguity tests as all others.
                hypotheses.append((previous["source_anchor_frame"], previous["homography_i2p"]))
            chosen, reason = choose(PaintEvidence(image), hypotheses, probes)
            item = {"frame_id": frame, "abstention": reason}
            if chosen is not None:
                score, source, matrix, names = chosen
                validated[frame] = matrix, score
                item.update({"geometry_score": score, "hypothesis_frame": source, "supported_markings": names})
            checks.append(item)
    finally:
        capture.release()
    banks = defaultdict(list)
    for frame in validated:
        banks[motion[frame][1]].append(frame)
    rows = []
    nodes = sorted(motion)
    pos = 0
    for frame in range(frame_count):
        while pos + 1 < len(nodes) and nodes[pos + 1] <= frame:
            pos += 1
        left, right = nodes[pos], nodes[min(pos+1, len(nodes)-1)]
        shot, chain, transform = motion[left]
        row = {"calibration_timeline": TIMELINE, "frame_id": frame, "timestamp_ms": round(1000*frame/fps),
               "shot_id": shot, "registration_chain": chain, "mode": "UNAVAILABLE", "success": False,
               "backend": "learned_yolo_pitch_baseline", "confidence": 0.,
               "homography_i2p_json": None, "homography_p2i_json": None,
               "failure_reason": "No verified same-shot calibration"}
        rows.append(row)
        # A failed direct verification remains unknown at that sample, including ambiguity.
        if (frame in wanted and frame not in validated) or not banks[chain]:
            continue
        if frame != left:
            if motion[right][1] != chain:
                continue
            alpha = (frame-left)/(right-left)
            transform = (1-alpha)*transform + alpha*motion[right][2]
        anchor = min(banks[chain], key=lambda key: (abs(key-frame), key))
        if abs(anchor-frame) > fps*.48 or any(
                boundary not in validated for boundary in wanted if min(anchor,frame)<boundary<max(anchor,frame)):
            continue
        matrix, score = validated[anchor]
        try:
            if frame != anchor:
                matrix = matrix @ motion[anchor][2] @ np.linalg.inv(transform)
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            continue
        if not (np.isfinite(matrix).all() and np.isfinite(inverse).all()):
            continue
        row.update({"success": True, "mode": "DIRECT" if frame == anchor else "HELD",
                    "method": "verified_image_geometry", "source_anchor_frame": anchor,
                    "confidence": score if frame == anchor else score*.8, "failure_reason": None,
                    "homography_i2p_json": json.dumps(matrix.tolist()), "homography_p2i_json": json.dumps(inverse.tolist())})
    return rows, {"cuts": sorted(cuts), "registration_breaks": breaks, "direct_checks": checks}
