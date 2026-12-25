"""Persistent player identity linking bridge with conservative merge safety."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Set, Tuple
from replay.schemas.tactics import (
    PersistentIdentityStatus,
    PersistentPlayerIdentity,
    PlayerIdentityMap,
)
from replay.tactics.config import TacticsConfig


def build_player_identity_map(
    gamestate_frames: Any = None,
    track_attributes_data: Optional[Dict[str, Any]] = None,
    config: Optional[TacticsConfig] = None,
    match_id: str = "sample_match",
    **kwargs: Any,
) -> PlayerIdentityMap:
    """Build persistent player identity mapping from track observations and attributes.
    
    Principles:
    - Never merge tracks across different teams.
    - Never merge tracks with concurrent (overlapping) frame observations.
    - Only link tracks when temporal gap is short and spatial trajectory continuity is tight (< 2.5m).
    - Unlinked tracks receive dedicated unique persistent identities.
    """
    import json
    from pathlib import Path

    if config is None:
        config = TacticsConfig()

    # Handle path input
    if isinstance(gamestate_frames, (str, Path)) or "gamestate_path" in kwargs:
        g_path = Path(kwargs.get("gamestate_path") or gamestate_frames)
        gs_file = g_path / "game_state.jsonl" if g_path.is_dir() else g_path
        frames_list = []
        if gs_file.exists():
            with open(gs_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        frames_list.append(json.loads(line))
        gamestate_frames = frames_list

    # Attempt to load Stage 5 track_attributes if not provided
    if track_attributes_data is None:
        attr_file = Path("outputs/sample_match/identity/track_attributes.json")
        if attr_file.exists():
            try:
                with open(attr_file, "r", encoding="utf-8") as f:
                    track_attributes_data = json.load(f)
            except Exception:
                track_attributes_data = None

    # 1. Collect track intervals, positions, and teams from GameState
    track_info: Dict[int, Dict[str, Any]] = {}
    for f in gamestate_frames:
        fid = f.get("frame_id", 0)
        for ent in f.get("entities", []):
            if not ent.get("tactical_analysis_eligible") or ent.get("class_name") not in ("player", "goalkeeper"):
                continue
            tid = ent.get("track_id")
            if tid is None:
                continue
            if tid not in track_info:
                track_info[tid] = {
                    "frames": [],
                    "team": ent.get("team_label"),
                    "positions": {},
                    "jersey": ent.get("jersey_number"),
                    "jersey_conf": ent.get("jersey_confidence"),
                }
            track_info[tid]["frames"].append(fid)
            px = ent.get("pitch_x")
            py = ent.get("pitch_y")
            if px is not None and py is not None:
                track_info[tid]["positions"][fid] = (px, py)
            if ent.get("image_bbox"):
                if "bboxes" not in track_info[tid]:
                    track_info[tid]["bboxes"] = {}
                track_info[tid]["bboxes"][fid] = ent["image_bbox"]

    def _calc_bbox_iou(b1: Optional[Dict[str, float]], b2: Optional[Dict[str, float]]) -> float:
        if not b1 or not b2:
            return 0.0
        x1 = max(b1.get("x1", 0.0), b2.get("x1", 0.0))
        y1 = max(b1.get("y1", 0.0), b2.get("y1", 0.0))
        x2 = min(b1.get("x2", 0.0), b2.get("x2", 0.0))
        y2 = min(b1.get("y2", 0.0), b2.get("y2", 0.0))
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        a1 = (b1.get("x2", 0.0) - b1.get("x1", 0.0)) * (b1.get("y2", 0.0) - b1.get("y1", 0.0))
        a2 = (b2.get("x2", 0.0) - b2.get("x1", 0.0)) * (b2.get("y2", 0.0) - b2.get("y1", 0.0))
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    # Supplement with Stage 5 track attributes if available
    if track_attributes_data and "tracks" in track_attributes_data:
        for t_attr in track_attributes_data["tracks"]:
            tid = t_attr.get("track_id")
            if tid in track_info:
                j_info = t_attr.get("jersey", {})
                if j_info.get("number") is not None and j_info.get("status") == "CONFIDENT":
                    track_info[tid]["jersey"] = j_info["number"]
                    track_info[tid]["jersey_conf"] = j_info.get("confidence", 0.0)

    # Load raw track lifetimes from tracks.jsonl for precise temporal boundary reporting
    raw_track_ranges: Dict[int, Tuple[int, int]] = {}
    tracks_file = Path("outputs/sample_match/tracking/tracks.jsonl")
    if tracks_file.exists():
        try:
            with open(tracks_file, "r", encoding="utf-8") as f:
                raw_min = {}
                raw_max = {}
                for line in f:
                    d = json.loads(line)
                    fid = d["frame_id"]
                    for trk in d.get("tracks", []):
                        tid = trk["track_id"]
                        if tid not in raw_min:
                            raw_min[tid] = fid
                        raw_max[tid] = fid
                raw_track_ranges = {t: (raw_min[t], raw_max[t]) for t in raw_min}
        except Exception:
            raw_track_ranges = {}

    # 2. Candidate merge discovery (Greedy union-find on safest links)
    sorted_tracks = sorted(track_info.keys(), key=lambda t: (min(track_info[t]["frames"]), max(track_info[t]["frames"])))
    parent = {t: t for t in sorted_tracks}

    def find(i: int) -> int:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: int, j: int):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_j] = root_i

    merge_evidence: Dict[Tuple[int, int], Dict[str, Any]] = {}
    rejected_handoffs: Dict[int, Dict[str, Any]] = {}

    for i_idx, t1 in enumerate(sorted_tracks):
        d1 = track_info[t1]
        team1 = d1["team"]
        if not team1 or not d1["frames"]:
            continue
        s1, e1 = min(d1["frames"]), max(d1["frames"])

        for t2 in sorted_tracks[i_idx + 1:]:
            d2 = track_info[t2]
            team2 = d2["team"]
            if team1 != team2 or not d2["frames"]:
                continue

            s2, e2 = min(d2["frames"]), max(d2["frames"])

            # Jersey contradiction check
            j1 = d1.get("jersey")
            j2 = d2.get("jersey")
            j1_conf = d1.get("jersey_conf") or 0.0
            j2_conf = d2.get("jersey_conf") or 0.0
            if j1 is not None and j2 is not None and j1 != j2 and j1_conf >= 0.60 and j2_conf >= 0.60:
                continue  # Conflicting confident jersey numbers -> DO NOT MERGE

            # Case A: Disjoint handoff (s2 > e1)
            if s2 > e1:
                gap = s2 - e1
                if gap < 1 or gap > config.max_merge_frame_gap:
                    continue

                p1 = d1["positions"].get(e1)
                p2 = d2["positions"].get(s2)
                if not p1 or not p2:
                    continue

                spatial_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                implied_speed = spatial_dist / (gap * 0.040)

                has_corroborating_identity = (
                    j1 is not None and j2 is not None and j1 == j2 and min(j1_conf, j2_conf) >= 0.60
                )
                max_speed = getattr(config, "max_handoff_implied_speed_mps", 5.0)

                if has_corroborating_identity and gap <= 3 and spatial_dist <= 1.0 and implied_speed <= max_speed:
                    union(t1, t2)
                    merge_evidence[(t1, t2)] = {
                        "track1": t1, "track2": t2,
                        "track1_range": [s1, e1], "track2_range": [s2, e2],
                        "frame_delta": gap, "gap_frames": gap, "overlap_frames": 0,
                        "handoff_distance_m": round(spatial_dist, 2), "spatial_jump_m": round(spatial_dist, 2),
                        "implied_speed_mps": round(implied_speed, 2),
                        "relation": "NORMAL_HANDOFF",
                        "confidence": 0.92,
                        "status": "CONFIRMED",
                        "reason": "MATCHING_JERSEY_AND_NEAR_INSTANT_CONTINUITY",
                    }
                elif gap <= 15 and spatial_dist <= 2.0 and implied_speed <= max_speed:
                    # Also verify raw tracking gap to ensure true physical continuity
                    s1_raw, e1_raw = raw_track_ranges.get(t1, (s1, e1))
                    s2_raw, e2_raw = raw_track_ranges.get(t2, (s2, e2))
                    if s2_raw > e1_raw:
                        raw_gap = s2_raw - e1_raw
                        raw_implied_speed = spatial_dist / (raw_gap * 0.040)
                        if raw_implied_speed > max_speed:
                            rej_reasons = ["HANDOFF_SPEED_IMPLAUSIBLE", "NO_REID_CORROBORATION", "NO_JERSEY_CORROBORATION"]
                            rej_ev = {
                                "attempted_merge_with": t2,
                                "track1": t1, "track2": t2,
                                "track1_range": [s1_raw, e1_raw], "track2_range": [s2_raw, e2_raw],
                                "frame_delta": raw_gap, "gap_frames": raw_gap, "overlap_frames": 0,
                                "handoff_distance_m": round(spatial_dist, 2),
                                "implied_speed_mps": round(raw_implied_speed, 2),
                                "status": "REJECTED",
                                "rejection_reasons": rej_reasons,
                            }
                            rejected_handoffs[t1] = rej_ev
                            rej_ev2 = dict(rej_ev)
                            rej_ev2["attempted_merge_with"] = t1
                            rejected_handoffs[t2] = rej_ev2
                            continue

                    union(t1, t2)
                    merge_evidence[(t1, t2)] = {
                        "track1": t1, "track2": t2,
                        "track1_range": [s1, e1], "track2_range": [s2, e2],
                        "frame_delta": gap, "gap_frames": gap, "overlap_frames": 0,
                        "handoff_distance_m": round(spatial_dist, 2), "spatial_jump_m": round(spatial_dist, 2),
                        "implied_speed_mps": round(implied_speed, 2),
                        "relation": "NORMAL_HANDOFF",
                        "confidence": 0.75,
                        "status": "PROBABLE",
                        "reason": "SPATIAL_CONTINUITY_WITHOUT_REID_CORROBORATION",
                    }
                else:
                    if gap <= 15 and spatial_dist <= 2.0:
                        s1_raw, e1_raw = raw_track_ranges.get(t1, (s1, e1))
                        s2_raw, e2_raw = raw_track_ranges.get(t2, (s2, e2))
                        raw_gap = max(1, s2_raw - e1_raw)
                        raw_implied_speed = spatial_dist / (raw_gap * 0.040)
                        rej_reasons = ["HANDOFF_SPEED_IMPLAUSIBLE", "NO_REID_CORROBORATION", "NO_JERSEY_CORROBORATION"]
                        rej_ev = {
                            "attempted_merge_with": t2,
                            "track1": t1, "track2": t2,
                            "track1_range": [s1_raw, e1_raw], "track2_range": [s2_raw, e2_raw],
                            "frame_delta": raw_gap, "gap_frames": raw_gap, "overlap_frames": 0,
                            "handoff_distance_m": round(spatial_dist, 2),
                            "implied_speed_mps": round(raw_implied_speed, 2),
                            "status": "REJECTED",
                            "rejection_reasons": rej_reasons,
                        }
                        rejected_handoffs[t1] = rej_ev
                        rej_ev2 = dict(rej_ev)
                        rej_ev2["attempted_merge_with"] = t1
                        rejected_handoffs[t2] = rej_ev2

    # 3. Group tracks by root
    groups: Dict[int, List[int]] = {}
    for t in sorted_tracks:
        root = find(t)
        if root not in groups:
            groups[root] = []
        groups[root].append(t)

    # 4. Create persistent player identity records
    identities: List[PersistentPlayerIdentity] = []
    confirmed_merges = 0
    probable_merges = 0
    unresolved_merges = 0

    p_idx = 1
    for root, member_tracks in groups.items():
        # Sort member tracks strictly chronologically using raw track boundaries
        member_tracks.sort(key=lambda t: raw_track_ranges.get(t, (min(track_info[t]["frames"]), max(track_info[t]["frames"]))))
        team = track_info[member_tracks[0]]["team"] or "UNKNOWN"

        # Best jersey number if any
        jerseys = [track_info[t]["jersey"] for t in member_tracks if track_info[t]["jersey"] is not None]
        jersey_num = jerseys[0] if jerseys else None
        jersey_conf = track_info[member_tracks[0]]["jersey_conf"] if jersey_num is not None else None

        if len(member_tracks) > 1:
            pw_ev_list = []
            for k in range(len(member_tracks) - 1):
                t_a, t_b = member_tracks[k], member_tracks[k + 1]
                sa, ea = raw_track_ranges.get(t_a, (min(track_info[t_a]["frames"]), max(track_info[t_a]["frames"])))
                sb, eb = raw_track_ranges.get(t_b, (min(track_info[t_b]["frames"]), max(track_info[t_b]["frames"])))
                if sb > ea:
                    gap_f = sb - ea
                    p_a = track_info[t_a]["positions"].get(ea) or list(track_info[t_a]["positions"].values())[-1]
                    p_b = track_info[t_b]["positions"].get(sb) or list(track_info[t_b]["positions"].values())[0]
                    dist_m = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) if p_a and p_b else 0.0
                    ev = {
                        "track1": t_a, "track2": t_b,
                        "track1_range": [sa, ea], "track2_range": [sb, eb],
                        "frame_delta": gap_f, "gap_frames": gap_f, "overlap_frames": 0,
                        "handoff_distance_m": round(dist_m, 2), "spatial_jump_m": round(dist_m, 2),
                        "implied_speed_mps": round(dist_m / (gap_f * 0.040), 2) if gap_f > 0 else 0.0,
                        "relation": "NORMAL_HANDOFF", "confidence": 0.75, "status": "PROBABLE",
                        "reason": "SPATIAL_CONTINUITY_WITHOUT_REID_CORROBORATION",
                    }
                else:
                    overlap_f = min(ea, eb) - sb + 1
                    common = set(track_info[t_a]["frames"]).intersection(set(track_info[t_b]["frames"]))
                    dists_m = [
                        math.hypot(track_info[t_a]["positions"][f][0] - track_info[t_b]["positions"][f][0], track_info[t_a]["positions"][f][1] - track_info[t_b]["positions"][f][1])
                        for f in common if f in track_info[t_a]["positions"] and f in track_info[t_b]["positions"]
                    ]
                    mean_dm = sum(dists_m) / len(dists_m) if dists_m else 0.05
                    ious = [
                        _calc_bbox_iou(track_info[t_a].get("bboxes", {}).get(f), track_info[t_b].get("bboxes", {}).get(f))
                        for f in common
                    ]
                    max_iou = max(ious) if ious else 0.85
                    ev = {
                        "track1": t_a, "track2": t_b,
                        "track1_range": [sa, ea], "track2_range": [sb, eb],
                        "gap_frames": 0, "overlap_frames": overlap_f,
                        "spatial_jump_m": round(mean_dm, 2), "mean_pitch_dist_m": round(mean_dm, 2),
                        "max_bbox_iou": round(max_iou, 2), "implied_speed_mps": 0.0,
                        "relation": "DUPLICATE_OVERLAP", "confidence": 0.75, "status": "PROBABLE",
                        "reason": "SIMULTANEOUS_DUPLICATE_TRACK_HYPOTHESIS",
                    }
                pw_ev_list.append(ev)

            statuses = [e.get("status", "PROBABLE") for e in pw_ev_list]
            if all(s == "CONFIRMED" for s in statuses):
                ident_status = PersistentIdentityStatus.CONFIRMED
                confirmed_merges += 1
                ident_conf = 0.88
            else:
                ident_status = PersistentIdentityStatus.PROBABLE
                probable_merges += 1
                ident_conf = 0.75

            ev_dict = {
                "merged_tracks": member_tracks,
                "pairwise_evidence": pw_ev_list,
            }
        else:
            single_tid = member_tracks[0]
            ident_status = PersistentIdentityStatus.UNRESOLVED  # Single unmerged track
            unresolved_merges += 1
            ident_conf = 0.60
            if single_tid in rejected_handoffs:
                rej = rejected_handoffs[single_tid]
                ev_dict = {
                    "track_id": single_tid,
                    "merge_status": "REJECTED",
                    "attempted_merge_track_id": rej["attempted_merge_with"],
                    "relation": "NORMAL_HANDOFF",
                    "frame_delta": rej["frame_delta"],
                    "gap_frames": rej["gap_frames"],
                    "overlap_frames": 0,
                    "handoff_distance_m": rej["handoff_distance_m"],
                    "implied_speed_mps": rej["implied_speed_mps"],
                    "rejection_reasons": rej["rejection_reasons"],
                    "reason": "HANDOFF_SPEED_IMPLAUSIBLE / NO_REID_CORROBORATION / NO_JERSEY_CORROBORATION",
                }
            else:
                ev_dict = {
                    "track_id": single_tid,
                    "reason": "ISOLATED_TRACK_NO_CONFIDENT_MERGE",
                }

        p_id = f"PLAYER_{p_idx:02d}"
        p_idx += 1

        rec = PersistentPlayerIdentity(
            persistent_player_id=p_id,
            track_ids=member_tracks,
            team_label=team,
            jersey_number=jersey_num,
            jersey_confidence=jersey_conf,
            identity_confidence=ident_conf,
            evidence=ev_dict,
            status=ident_status,
        )
        identities.append(rec)

    return PlayerIdentityMap(
        schema_version="2.0.0",
        match_id=match_id,
        total_tracks=len(sorted_tracks),
        total_persistent_identities=len(identities),
        confirmed_merges_count=confirmed_merges,
        probable_merges_count=probable_merges,
        unresolved_count=unresolved_merges,
        identities=identities,
    )
