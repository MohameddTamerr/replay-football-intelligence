"""Persistent Player Identity Manager for RE:PLAY.

Separates temporary Track IDs (Txxx) from persistent Player IDs (Pxxx),
maintaining identity continuity across occlusions, track fragmentation,
and camera pans while enforcing strict mutual-exclusion and team isolation.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np


class PlayerIdentityManager:
    """Manages persistent player identities with global mutual-exclusion and Re-ID continuity.

    Invariants:
    1. Simultaneous tracks can NEVER share a confirmed Player ID (mutual exclusion).
    2. Tracks belonging to different teams can NEVER share a Player ID (team isolation).
    3. Conflicting confident jersey numbers can NEVER be merged.
    4. Unlinked or uncertain tracks receive dedicated unique persistent Player IDs.
    """

    def __init__(
        self,
        max_merge_frame_gap: int = 150,      # Max gap to link tracklets (~6.0s at 25 fps)
        max_handoff_dist_m: float = 3.5,     # Pitch distance constraint if pitch coords available
        max_spatial_jump_px: float = 120.0,  # Image space displacement constraint
        min_reid_similarity: float = 0.60,   # Cosine similarity threshold for appearance merge
        max_kit_distance: float = 0.35,      # Bhattacharyya kit distance threshold
    ):
        self.max_merge_frame_gap = max_merge_frame_gap
        self.max_handoff_dist_m = max_handoff_dist_m
        self.max_spatial_jump_px = max_spatial_jump_px
        self.min_reid_similarity = min_reid_similarity
        self.max_kit_distance = max_kit_distance

    def resolve_identities(
        self,
        tracklets: List[Dict[str, Any]],
        track_observations_by_id: Optional[Dict[int, List[Dict[str, Any]]]] = None,
        team_assignments: Optional[Dict[int, Any]] = None,
        jersey_assignments: Optional[Dict[int, Any]] = None,
        embeddings_by_track: Optional[Dict[int, np.ndarray]] = None,
        kit_descriptors_by_track: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Compute persistent player identities for all tracklets.

        Returns:
            Dict containing:
                "track_to_player": Dict[int, str] mapping track_id -> "P001"
                "player_to_tracks": Dict[str, List[int]] mapping "P001" -> [track_id1, ...]
                "merges": List[Dict] describing confirmed tracklet linkages
                "identities": Dict[str, Dict] player summary metadata
        """
        if not tracklets:
            return {
                "track_to_player": {},
                "player_to_tracks": {},
                "merges": [],
                "identities": {},
            }

        # Build tracklet lookup and frame ranges
        track_ranges: Dict[int, Tuple[int, int]] = {}
        for t in tracklets:
            tid = int(t["track_id"])
            sf = int(t.get("start_frame", 0))
            ef = int(t.get("end_frame", sf))
            track_ranges[tid] = (sf, ef)

        # Helper to extract team label
        def get_team(tid: int) -> str:
            if team_assignments and tid in team_assignments:
                t_obj = team_assignments[tid]
                return getattr(t_obj, "label", str(t_obj.get("label", "UNKNOWN") if isinstance(t_obj, dict) else "UNKNOWN"))
            return "UNKNOWN"

        # Helper to extract jersey info
        def get_jersey(tid: int) -> Tuple[Optional[int], str, float]:
            if jersey_assignments and tid in jersey_assignments:
                j_obj = jersey_assignments[tid]
                num = getattr(j_obj, "number", j_obj.get("number") if isinstance(j_obj, dict) else None)
                stat = getattr(j_obj, "status", j_obj.get("status", "UNKNOWN") if isinstance(j_obj, dict) else "UNKNOWN")
                conf = getattr(j_obj, "confidence", j_obj.get("confidence", 0.0) if isinstance(j_obj, dict) else 0.0)
                return num, stat, conf
            return None, "UNKNOWN", 0.0

        # Helper to extract class
        def get_class(tid: int) -> str:
            for t in tracklets:
                if t["track_id"] == tid:
                    return t.get("class_name", "player")
            return "player"

        # Disjoint-set union
        all_tids = sorted([int(t["track_id"]) for t in tracklets])
        parent = {tid: tid for tid in all_tids}

        def find(i: int) -> int:
            if parent[i] == i:
                return i
            parent[i] = find(parent[i])
            return parent[i]

        def union(i: int, j: int):
            ri = find(i)
            rj = find(j)
            if ri != rj:
                parent[rj] = ri

        # Sort tracks chronologically
        sorted_tids = sorted(all_tids, key=lambda tid: (track_ranges[tid][0], track_ranges[tid][1]))
        merges: List[Dict[str, Any]] = []

        # Find safe links between disjoint track segments
        for i_idx, t1 in enumerate(sorted_tids):
            cname1 = get_class(t1)
            if cname1 in ("ball", "referee"):
                continue  # Ball and referee have dedicated identity handling

            team1 = get_team(t1)
            s1, e1 = track_ranges[t1]
            j1_num, j1_stat, j1_conf = get_jersey(t1)

            for t2 in sorted_tids[i_idx + 1:]:
                cname2 = get_class(t2)
                if cname1 != cname2:
                    continue  # Outfield players and goalkeepers do not merge

                team2 = get_team(t2)
                # Team isolation invariant: NEVER merge different teams
                if team1 in ("TEAM_A", "TEAM_B") and team2 in ("TEAM_A", "TEAM_B") and team1 != team2:
                    continue

                s2, e2 = track_ranges[t2]

                # Mutual-exclusion invariant: NEVER merge concurrent overlapping tracks
                if max(s1, s2) <= min(e1, e2):
                    continue

                gap = s2 - e1
                if gap < 1 or gap > self.max_merge_frame_gap:
                    continue

                j2_num, j2_stat, j2_conf = get_jersey(t2)

                # Conflicting confident jersey numbers: NEVER merge
                if (
                    j1_num is not None
                    and j2_num is not None
                    and j1_num != j2_num
                    and j1_stat == "CONFIDENT"
                    and j2_stat == "CONFIDENT"
                ):
                    continue

                # Evidence signals
                jersey_match = (
                    j1_num is not None
                    and j2_num is not None
                    and j1_num == j2_num
                    and (j1_stat == "CONFIDENT" or j2_stat == "CONFIDENT")
                )

                # Re-ID appearance similarity
                reid_sim: Optional[float] = None
                if embeddings_by_track and t1 in embeddings_by_track and t2 in embeddings_by_track:
                    e1_vec = embeddings_by_track[t1]
                    e2_vec = embeddings_by_track[t2]
                    if e1_vec is not None and e2_vec is not None:
                        reid_sim = float(np.dot(e1_vec, e2_vec))

                # Kit color similarity
                kit_dist: Optional[float] = None
                if kit_descriptors_by_track and t1 in kit_descriptors_by_track and t2 in kit_descriptors_by_track:
                    k1 = kit_descriptors_by_track[t1]
                    k2 = kit_descriptors_by_track[t2]
                    if k1 is not None and k2 is not None:
                        sum_k = np.sum(np.sqrt(np.clip(k1 * k2, 0.0, None)))
                        kit_dist = float(math.sqrt(max(0.0, 1.0 - sum_k)))

                # Spatial continuity if observations are available
                spatial_feasible = True
                handoff_dist: Optional[float] = None
                if track_observations_by_id and t1 in track_observations_by_id and t2 in track_observations_by_id:
                    obs1 = track_observations_by_id[t1]
                    obs2 = track_observations_by_id[t2]
                    if obs1 and obs2:
                        last_b = obs1[-1].get("bbox", {})
                        first_b = obs2[0].get("bbox", {})
                        c1x = (last_b.get("x1", 0) + last_b.get("x2", 0)) / 2.0
                        c1y = (last_b.get("y1", 0) + last_b.get("y2", 0)) / 2.0
                        c2x = (first_b.get("x1", 0) + first_b.get("x2", 0)) / 2.0
                        c2y = (first_b.get("y1", 0) + first_b.get("y2", 0)) / 2.0
                        handoff_dist = math.hypot(c2x - c1x, c2y - c1y)

                        # Max allowable jump scales with gap
                        max_jump = self.max_spatial_jump_px * math.sqrt(gap)
                        if handoff_dist > max_jump:
                            spatial_feasible = False

                if not spatial_feasible:
                    continue

                # Decision logic
                can_merge = False
                merge_confidence = 0.5
                merge_reason = ""

                if jersey_match and (gap <= 75 or reid_sim is None or reid_sim >= 0.50):
                    can_merge = True
                    merge_confidence = 0.95
                    merge_reason = "CONFIRMED_JERSEY_MATCH"
                elif gap <= 15 and (kit_dist is None or kit_dist <= self.max_kit_distance):
                    if reid_sim is not None and reid_sim >= self.min_reid_similarity:
                        can_merge = True
                        merge_confidence = 0.85
                        merge_reason = "SHORT_GAP_REID_AND_KIT_MATCH"
                    elif reid_sim is None and (handoff_dist is None or handoff_dist <= 80.0):
                        can_merge = True
                        merge_confidence = 0.75
                        merge_reason = "SHORT_GAP_SPATIAL_CONTINUITY"
                elif (
                    gap <= self.max_merge_frame_gap
                    and reid_sim is not None
                    and reid_sim >= 0.75
                    and (kit_dist is None or kit_dist <= 0.25)
                ):
                    can_merge = True
                    merge_confidence = 0.80
                    merge_reason = "HIGH_SIMILARITY_REID_RECOVERY"

                if can_merge:
                    # Enforce that merging doesn't introduce any temporal overlaps with existing group members
                    root1 = find(t1)
                    root2 = find(t2)
                    if root1 != root2:
                        group1 = [t for t in all_tids if find(t) == root1]
                        group2 = [t for t in all_tids if find(t) == root2]
                        # Check for temporal collisions between groups
                        has_overlap = False
                        for g1 in group1:
                            r1 = track_ranges[g1]
                            for g2 in group2:
                                r2 = track_ranges[g2]
                                if max(r1[0], r2[0]) <= min(r1[1], r2[1]):
                                    has_overlap = True
                                    break
                            if has_overlap:
                                break

                        if not has_overlap:
                            union(t1, t2)
                            merges.append({
                                "track_a": t1,
                                "track_b": t2,
                                "gap_frames": gap,
                                "confidence": merge_confidence,
                                "reason": merge_reason,
                                "reid_similarity": round(reid_sim, 4) if reid_sim is not None else None,
                                "kit_distance": round(kit_dist, 4) if kit_dist is not None else None,
                            })

        # Group tracks by canonical root
        groups: Dict[int, List[int]] = {}
        for tid in all_tids:
            root = find(tid)
            groups.setdefault(root, []).append(tid)

        # Allocate canonical persistent Player IDs (Pxxx)
        track_to_player: Dict[int, str] = {}
        player_to_tracks: Dict[str, List[int]] = {}
        identities: Dict[str, Dict[str, Any]] = {}

        player_counter = 1
        for root in sorted(groups.keys()):
            group_tracks = sorted(groups[root], key=lambda t: track_ranges[t][0])
            cname = get_class(group_tracks[0])
            team = get_team(group_tracks[0])

            # Determine canonical player tag
            if cname == "ball":
                pid = "BALL"
            elif cname == "referee":
                pid = f"REF_{group_tracks[0]:02d}"
            else:
                # Format: P001, P002, etc. (anchored to first track ID for consistency)
                first_tid = group_tracks[0]
                pid = f"P{first_tid:03d}"

            player_to_tracks[pid] = group_tracks
            for tid in group_tracks:
                track_to_player[tid] = pid

            # Find best jersey number for this player
            jerseys = [get_jersey(t) for t in group_tracks if get_jersey(t)[0] is not None]
            best_num = jerseys[0][0] if jerseys else None
            best_status = jerseys[0][1] if jerseys else "UNKNOWN"

            identities[pid] = {
                "player_id": pid,
                "track_ids": group_tracks,
                "class_name": cname,
                "team": team,
                "jersey_number": best_num,
                "jersey_status": best_status,
                "start_frame": track_ranges[group_tracks[0]][0],
                "end_frame": track_ranges[group_tracks[-1]][1],
                "track_count": len(group_tracks),
            }

        return {
            "track_to_player": track_to_player,
            "player_to_tracks": player_to_tracks,
            "merges": merges,
            "identities": identities,
        }
