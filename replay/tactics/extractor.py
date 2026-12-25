"""Stage 9 Tactical Feature Extractor (Per-frame and Event-level)."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from replay.schemas.tactics import (
    AttackDirection,
    AttackDirectionInfo,
    CoverageQuality,
    EventTacticalSnapshot,
    GlobalTacticalFeatures,
    PlayerTacticalFeatures,
    TacticalFrame,
    TacticalUncertaintyReason,
)
from replay.tactics.config import TacticsConfig
from replay.tactics.geometry import (
    classify_pitch_zone,
    compute_bounded_voronoi,
    compute_carry_sectors,
    compute_forward_space,
    polygon_area,
)
from replay.tactics.pressure import compute_pressure_features
from replay.tactics.passing import evaluate_passing_lanes
from replay.tactics.shape import compute_team_shape_features
from replay.tactics.direction import infer_match_attack_directions
from replay.tactics.attribution import attribute_action_actors


class TacticalFeatureExtractor:
    """Extracts interpretable football features from Stage 6/7/8 frozen inputs."""

    def __init__(self, config: Optional[TacticsConfig] = None):
        self.config = config or TacticsConfig()

    def extract(
        self,
        gamestate_path: Any,
        actions_path: Any,
        possession_path: Any,
        match_id: str = "sample_match",
    ) -> Tuple[List[TacticalFrame], List[EventTacticalSnapshot], List[Any]]:
        """Load frozen inputs from disk and extract complete tactical dataset."""
        import json
        from pathlib import Path

        g_path = Path(gamestate_path)
        a_path = Path(actions_path)
        p_path = Path(possession_path)

        gs_file = g_path / "game_state.jsonl" if g_path.is_dir() else g_path
        pos_file = p_path / "possession_states.jsonl" if p_path.is_dir() else p_path
        traj_file = p_path / "ball_trajectory.jsonl" if p_path.is_dir() else (p_path.parent / "ball_trajectory.jsonl")
        act_file = a_path / "operational_action_spots.jsonl" if a_path.is_dir() else a_path

        def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
            records = []
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            records.append(json.loads(line))
            return records

        gamestate_frames = _load_jsonl(gs_file)
        possession_states = _load_jsonl(pos_file)
        trajectory_points = _load_jsonl(traj_file)
        operational_actions = _load_jsonl(act_file)

        frames, snapshots, attributions, _ = self.extract_tactical_dataset(
            gamestate_frames=gamestate_frames,
            possession_states=possession_states,
            trajectory_points=trajectory_points,
            operational_actions=operational_actions,
            match_id=match_id,
        )
        return frames, snapshots, attributions

    def extract_tactical_dataset(
        self,
        gamestate_frames: List[Dict[str, Any]],
        possession_states: List[Dict[str, Any]],
        trajectory_points: List[Dict[str, Any]],
        operational_actions: List[Dict[str, Any]],
        match_id: str = "sample_match",
    ) -> Tuple[List[TacticalFrame], List[EventTacticalSnapshot], List[Any], AttackDirectionInfo]:
        """Extract complete canonical tactical dataset across all frames."""
        # 1. Infer attack directions conservatively
        attack_info = infer_match_attack_directions(
            gamestate_frames, operational_actions, possession_states
        )

        # 2. Attribute actors for operational actions
        attributions = attribute_action_actors(
            operational_actions, possession_states, gamestate_frames, self.config,
            trajectory_points=trajectory_points,
        )

        # 3. Track player history for velocity & direction smoothing
        player_pos_history: Dict[int, List[Tuple[int, float, float]]] = {}

        tactical_frames: List[TacticalFrame] = []
        n_frames = len(gamestate_frames)

        for fid in range(n_frames):
            gs_frame = gamestate_frames[fid]
            pos_state = possession_states[fid] if fid < len(possession_states) else {}
            traj_pt = trajectory_points[fid] if fid < len(trajectory_points) else {}

            tf = self._extract_single_frame(
                fid=fid,
                gs_frame=gs_frame,
                pos_state=pos_state,
                traj_pt=traj_pt,
                attack_info=attack_info,
                player_pos_history=player_pos_history,
                match_id=match_id,
            )
            tactical_frames.append(tf)

        # 4. Extract Event Tactical Snapshots (-1.0s, -0.5s, 0.0s, +0.5s)
        snapshots = self._extract_event_snapshots(
            operational_actions, attributions, tactical_frames
        )

        return tactical_frames, snapshots, attributions, attack_info

    def _extract_single_frame(
        self,
        fid: int,
        gs_frame: Dict[str, Any],
        pos_state: Dict[str, Any],
        traj_pt: Dict[str, Any],
        attack_info: AttackDirectionInfo,
        player_pos_history: Dict[int, List[Tuple[int, float, float]]],
        match_id: str,
    ) -> TacticalFrame:
        """Extract tactical features for one frame."""
        ts_ms = gs_frame.get("timestamp_ms", fid * 40)
        uncertainties: List[str] = []

        # 1. Filter tactical human players (outfield players and goalkeepers)
        tactical_entities = []
        for ent in gs_frame.get("entities", []):
            if ent.get("tactical_analysis_eligible") and ent.get("class_name") in ("player", "goalkeeper"):
                px = ent.get("pitch_x")
                py = ent.get("pitch_y")
                if px is not None and py is not None:
                    tactical_entities.append(ent)

        # Update position history and derive velocity
        player_velocities: Dict[int, Tuple[float, float]] = {}
        player_speeds: Dict[int, float] = {}
        player_headings: Dict[int, float] = {}

        for ent in tactical_entities:
            tid = ent["track_id"]
            px, py = ent["pitch_x"], ent["pitch_y"]
            if tid not in player_pos_history:
                player_pos_history[tid] = []
            hist = player_pos_history[tid]
            hist.append((fid, px, py))
            if len(hist) > 5:
                hist.pop(0)

            # Estimate instantaneous velocity over 2-3 frames if available
            if len(hist) >= 2:
                prev_f, prev_x, prev_y = hist[-2]
                dt = (fid - prev_f) * 0.040
                if dt > 1e-4:
                    vx = (px - prev_x) / dt
                    vy = (py - prev_y) / dt
                    spd = math.hypot(vx, vy)
                    if spd <= 12.0:  # Physical plausibility filter
                        player_velocities[tid] = (vx, vy)
                        player_speeds[tid] = spd
                        if spd >= 0.5:
                            player_headings[tid] = math.degrees(math.atan2(vy, vx)) % 360.0

            # Fallback to metadata speed if velocity couldn't be computed
            if tid not in player_speeds and ent.get("metadata", {}).get("speed_mps") is not None:
                player_speeds[tid] = ent["metadata"]["speed_mps"]

        # 2. Ball state
        bx = traj_pt.get("x_filtered")
        by = traj_pt.get("y_filtered")
        ball_speed = traj_pt.get("speed_mps")
        ball_obs = traj_pt.get("is_observed", False)
        ball_pred = traj_pt.get("is_predicted", False)
        ball_quality = traj_pt.get("trajectory_quality", "UNAVAILABLE")

        if ball_pred:
            uncertainties.append(TacticalUncertaintyReason.BALL_PREDICTED.value)
        if "FILTER_RESET" in (traj_pt.get("flags") or []):
            uncertainties.append(TacticalUncertaintyReason.BALL_PROJECTION_DISCONTINUITY.value)

        ball_state_dict = {
            "x": bx,
            "y": by,
            "speed_mps": ball_speed,
            "is_observed": ball_obs,
            "is_predicted": ball_pred,
            "trajectory_quality": ball_quality,
        }

        # 3. Derive Physical Entity Set via Deduplication Policy
        # Collapse simultaneous tracks of the same team only with strong duplicate evidence:
        # pitch distance <= 0.8m and bbox IoU >= 0.30, or pitch distance <= 0.20m.
        suppressed_track_ids = set()
        duplicate_map = {}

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

        for t_lbl in ["TEAM_A", "TEAM_B"]:
            t_candidates = [e for e in tactical_entities if e.get("team_label") == t_lbl]
            for i in range(len(t_candidates)):
                t1 = t_candidates[i]["track_id"]
                if t1 in suppressed_track_ids:
                    continue
                for j in range(i + 1, len(t_candidates)):
                    t2 = t_candidates[j]["track_id"]
                    if t2 in suppressed_track_ids:
                        continue
                    p1, p2 = t_candidates[i], t_candidates[j]
                    d_pts = math.hypot(p1["pitch_x"] - p2["pitch_x"], p1["pitch_y"] - p2["pitch_y"])
                    iou = _calc_bbox_iou(p1.get("image_bbox"), p2.get("image_bbox"))
                    if (d_pts <= 0.8 and iou >= 0.30) or d_pts <= 0.20:
                        conf1 = p1.get("tracking_confidence", 1.0)
                        conf2 = p2.get("tracking_confidence", 1.0)
                        t_sup = t2 if conf1 >= conf2 else t1
                        t_keep = t1 if t_sup == t2 else t2
                        suppressed_track_ids.add(t_sup)
                        duplicate_map[t_sup] = t_keep

        physical_entities = [e for e in tactical_entities if e["track_id"] not in suppressed_track_ids]
        raw_team_a = [e for e in tactical_entities if e.get("team_label") == "TEAM_A"]
        raw_team_b = [e for e in tactical_entities if e.get("team_label") == "TEAM_B"]
        team_a_players = [e for e in physical_entities if e.get("team_label") == "TEAM_A"]
        team_b_players = [e for e in physical_entities if e.get("team_label") == "TEAM_B"]

        raw_count_a = len(raw_team_a)
        raw_count_b = len(raw_team_b)
        n_team_a = len(team_a_players)
        n_team_b = len(team_b_players)
        n_physical = len(physical_entities)

        roster_implausible = (n_team_a > 11 or n_team_b > 11 or (raw_count_a > 11 and n_team_a == raw_count_a) or (raw_count_b > 11 and n_team_b == raw_count_b))
        if roster_implausible:
            uncertainties.append(TacticalUncertaintyReason.ROSTER_COUNT_IMPLAUSIBLE.value)

        # 4. Spatial Voronoi Partitioning on Physical Entities
        voronoi_cells = {}
        if n_physical >= 2:
            pts_array = np.array([[e["pitch_x"], e["pitch_y"]] for e in physical_entities], dtype=float)
            voronoi_cells = compute_bounded_voronoi(
                pts_array,
                x_min=-self.config.pitch_half_length_m,
                x_max=self.config.pitch_half_length_m,
                y_min=-self.config.pitch_half_width_m,
                y_max=self.config.pitch_half_width_m,
            )

        # Multi-signal coverage quality evaluation (visible count, calibration mode, team balance, roster sanity)
        calib_mode = gs_frame.get("calibration_mode", "HOMOGRAPHY_SOLVED")
        is_calib_held = (calib_mode == "HELD")

        if n_physical < 10 or n_team_a < 4 or n_team_b < 4 or roster_implausible:
            overall_coverage = CoverageQuality.LOW
            if not roster_implausible:
                uncertainties.append(TacticalUncertaintyReason.LOW_VISIBLE_PLAYER_COVERAGE.value)
        elif is_calib_held or n_physical < 16 or n_team_a < 7 or n_team_b < 7:
            overall_coverage = CoverageQuality.MEDIUM
        else:
            overall_coverage = CoverageQuality.HIGH

        # 5. Extract Per-Player Tactical Features for Physical Entities
        per_player_features: Dict[int, PlayerTacticalFeatures] = {}

        for p_idx, ent in enumerate(physical_entities):
            tid = ent["track_id"]
            px, py = ent["pitch_x"], ent["pitch_y"]
            team = ent.get("team_label")
            opp_team = "TEAM_B" if team == "TEAM_A" else ("TEAM_A" if team == "TEAM_B" else None)

            # Determine team attack direction
            if team == "TEAM_A":
                atk_dir = attack_info.team_a_direction
            elif team == "TEAM_B":
                atk_dir = attack_info.team_b_direction
            else:
                atk_dir = AttackDirection.UNKNOWN

            # Distance to ball
            d_ball = math.hypot(px - bx, py - by) if (bx is not None and by is not None) else None

            # Teammate & Opponent distances
            teammates = [e for e in tactical_entities if e["track_id"] != tid and e.get("team_label") == team]
            opponents = [e for e in tactical_entities if e.get("team_label") == opp_team]

            tm_dists = [math.hypot(e["pitch_x"] - px, e["pitch_y"] - py) for e in teammates]
            opp_dists = [math.hypot(e["pitch_x"] - px, e["pitch_y"] - py) for e in opponents]

            nearest_tm_dist = min(tm_dists) if tm_dists else None
            nearest_opp_dist = min(opp_dists) if opp_dists else None

            opp_2m = sum(1 for d in opp_dists if d <= 2.0)
            opp_3m = sum(1 for d in opp_dists if d <= 3.0)
            opp_5m = sum(1 for d in opp_dists if d <= 5.0)

            tm_3m = sum(1 for d in tm_dists if d <= 3.0)
            tm_5m = sum(1 for d in tm_dists if d <= 5.0)
            tm_10m = sum(1 for d in tm_dists if d <= 10.0)

            local_advantage = tm_5m - opp_5m

            # Directional space
            fwd_opp_dists = []
            bwd_opp_dists = []
            lat_opp_dists = []

            for opp in opponents:
                ox, oy = opp["pitch_x"], opp["pitch_y"]
                dx = ox - px
                dy = oy - py
                dist = math.hypot(dx, dy)
                if atk_dir == AttackDirection.POSITIVE_X:
                    if dx > 0:
                        fwd_opp_dists.append(dist)
                    else:
                        bwd_opp_dists.append(dist)
                elif atk_dir == AttackDirection.NEGATIVE_X:
                    if dx < 0:
                        fwd_opp_dists.append(dist)
                    else:
                        bwd_opp_dists.append(dist)
                if abs(dx) < 2.0:
                    lat_opp_dists.append(abs(dy))

            fwd_space = min(fwd_opp_dists) if fwd_opp_dists else 15.0
            bwd_space = min(bwd_opp_dists) if bwd_opp_dists else 15.0
            lat_space = min(lat_opp_dists) if lat_opp_dists else 15.0

            # Pitch boundary distances
            touchline_dist = min(
                abs(py - self.config.pitch_half_width_m),
                abs(py + self.config.pitch_half_width_m),
                abs(px - self.config.pitch_half_length_m),
                abs(px + self.config.pitch_half_length_m),
            )

            # Goal distance & angle
            if atk_dir == AttackDirection.POSITIVE_X:
                target_goal_x = self.config.pitch_half_length_m
            elif atk_dir == AttackDirection.NEGATIVE_X:
                target_goal_x = -self.config.pitch_half_length_m
            else:
                target_goal_x = None

            if target_goal_x is not None:
                goal_dist = math.hypot(px - target_goal_x, py - 0.0)
                # Angle subtended by goal posts (7.32m width centered at y=0)
                top_post_y = 3.66
                bot_post_y = -3.66
                ang_top = math.atan2(top_post_y - py, target_goal_x - px)
                ang_bot = math.atan2(bot_post_y - py, target_goal_x - px)
                goal_angle = math.degrees(abs(ang_top - ang_bot))
            else:
                goal_dist = None
                goal_angle = None

            centrality = math.hypot(px, py)
            pitch_zone = classify_pitch_zone(px, py, atk_dir)

            # Normalized attacking coordinates
            if atk_dir == AttackDirection.POSITIVE_X:
                x_norm = px
            elif atk_dir == AttackDirection.NEGATIVE_X:
                x_norm = -px
            else:
                x_norm = None

            # Voronoi space area
            cell = voronoi_cells.get(p_idx)
            cell_area = polygon_area(cell) if cell is not None else None
            fwd_area = compute_forward_space(cell, px, atk_dir) if cell is not None else None

            feat = PlayerTacticalFeatures(
                track_id=tid,
                team_label=team,
                x=round(px, 2),
                y=round(py, 2),
                speed_mps=round(player_speeds[tid], 2) if tid in player_speeds else None,
                movement_direction_deg=round(player_headings[tid], 1) if tid in player_headings else None,
                distance_to_ball=round(d_ball, 2) if d_ball is not None else None,
                nearest_teammate_distance=round(nearest_tm_dist, 2) if nearest_tm_dist is not None else None,
                nearest_opponent_distance=round(nearest_opp_dist, 2) if nearest_opp_dist is not None else None,
                opponents_within_2m=opp_2m,
                opponents_within_3m=opp_3m,
                opponents_within_5m=opp_5m,
                teammates_within_3m=tm_3m,
                teammates_within_5m=tm_5m,
                teammates_within_10m=tm_10m,
                local_team_advantage=local_advantage,
                forward_space_m=round(fwd_space, 2) if fwd_space is not None else None,
                backward_space_m=round(bwd_space, 2) if bwd_space is not None else None,
                lateral_space_m=round(lat_space, 2) if lat_space is not None else None,
                touchline_distance_m=round(touchline_dist, 2),
                goal_distance_m=round(goal_dist, 2) if goal_dist is not None else None,
                goal_angle_deg=round(goal_angle, 1) if goal_angle is not None else None,
                centrality=round(centrality, 2),
                pitch_zone=pitch_zone,
                x_attacking_normalized=round(x_norm, 2) if x_norm is not None else None,
                local_space_area_m2=round(cell_area, 2) if cell_area is not None else None,
                forward_space_area_m2=round(fwd_area, 2) if fwd_area is not None else None,
            )
            per_player_features[tid] = feat

        # 6. Compute per-player pressure features for every tactical player
        for tid, feat in per_player_features.items():
            opp_team = "TEAM_B" if feat.team_label == "TEAM_A" else "TEAM_A"
            opp_list = [
                {
                    "pos": (per_player_features[opp_id].x, per_player_features[opp_id].y),
                    "vel": player_velocities.get(opp_id),
                    "track_id": opp_id,
                    "team_label": opp_team,
                }
                for opp_id in per_player_features
                if per_player_features[opp_id].team_label == opp_team
            ]
            feat.pressure = compute_pressure_features(
                player_pos=(feat.x, feat.y),
                player_vel=player_velocities.get(tid),
                opponents=opp_list,
                config=self.config,
                is_ball_observed=ball_obs,
                ball_predicted_age=traj_pt.get("prediction_age_frames", 0),
                coverage_quality=overall_coverage.value,
                ball_discontinuity="FILTER_RESET" in (traj_pt.get("flags") or []),
            )

        # 7. Team Shape Features
        ball_coord = (bx, by) if (bx is not None and by is not None) else None
        shape_a = compute_team_shape_features(
            "TEAM_A", team_a_players, ball_coord, attack_info.team_a_direction, self.config,
            is_calib_held=is_calib_held, raw_track_count=raw_count_a, duplicate_suppressed_count=raw_count_a - n_team_a
        )
        shape_b = compute_team_shape_features(
            "TEAM_B", team_b_players, ball_coord, attack_info.team_b_direction, self.config,
            is_calib_held=is_calib_held, raw_track_count=raw_count_b, duplicate_suppressed_count=raw_count_b - n_team_b
        )

        # 8. Controller Pressure and Passing Lanes
        poss_player_id = pos_state.get("player_track_id")
        poss_team = pos_state.get("team_label")
        poss_state_type = pos_state.get("state_type", "UNKNOWN")

        controller_pressure = None
        candidate_lanes = []

        eff_poss_player_id = duplicate_map.get(poss_player_id, poss_player_id) if poss_player_id is not None else None

        if eff_poss_player_id is not None and eff_poss_player_id in per_player_features:
            c_feat = per_player_features[eff_poss_player_id]
            c_pos = (c_feat.x, c_feat.y)
            c_team = c_feat.team_label or poss_team or "TEAM_A"
            opp_team = "TEAM_B" if c_team == "TEAM_A" else "TEAM_A"
            c_atk_dir = attack_info.team_a_direction if c_team == "TEAM_A" else attack_info.team_b_direction

            # Controller pressure references the per-player pressure computed above
            controller_pressure = c_feat.pressure

            # Teammates and opponents list for passing evaluation
            tm_list = [
                {
                    "pos": (per_player_features[tm_id].x, per_player_features[tm_id].y),
                    "track_id": tm_id,
                    "team_label": c_team,
                }
                for tm_id, feat in per_player_features.items()
                if feat.team_label == c_team and tm_id != eff_poss_player_id
            ]
            opp_list = [
                {
                    "pos": (per_player_features[opp_id].x, per_player_features[opp_id].y),
                    "vel": player_velocities.get(opp_id),
                    "track_id": opp_id,
                    "team_label": opp_team,
                }
                for opp_id, feat in per_player_features.items()
                if feat.team_label == opp_team
            ]

            # Evaluate passing options
            candidate_lanes = evaluate_passing_lanes(
                controller_pos=c_pos,
                controller_track_id=eff_poss_player_id,
                controller_team=c_team,
                teammates=tm_list,
                opponents=opp_list,
                attack_direction=c_atk_dir,
                config=self.config,
                coverage_quality=overall_coverage.value,
                ball_predicted=ball_pred,
            )

        # 8. Global Features
        a_cent = [shape_a.centroid_x, shape_a.centroid_y] if shape_a else None
        b_cent = [shape_b.centroid_x, shape_b.centroid_y] if shape_b else None
        centroid_dist = math.hypot(a_cent[0] - b_cent[0], a_cent[1] - b_cent[1]) if (a_cent and b_cent) else None

        # Numerical balance near ball (within 5m)
        ball_bal = 0
        if bx is not None and by is not None:
            a_near = sum(1 for e in team_a_players if math.hypot(e["pitch_x"] - bx, e["pitch_y"] - by) <= 5.0)
            b_near = sum(1 for e in team_b_players if math.hypot(e["pitch_x"] - bx, e["pitch_y"] - by) <= 5.0)
            ball_bal = a_near - b_near

        ball_zone = classify_pitch_zone(bx, by, AttackDirection.POSITIVE_X) if (bx is not None and by is not None) else "UNKNOWN"

        global_features = GlobalTacticalFeatures(
            possessing_team=poss_team,
            visible_TEAM_A_count=len(team_a_players),
            visible_TEAM_B_count=len(team_b_players),
            team_a_centroid=a_cent,
            team_b_centroid=b_cent,
            distance_between_team_centroids=round(centroid_dist, 2) if centroid_dist is not None else None,
            ball_zone=ball_zone,
            possession_zone=ball_zone if poss_team else None,
            numerical_balance_near_ball=ball_bal,
            coverage_quality=overall_coverage,
        )

        return TacticalFrame(
            schema_version="2.0.0",
            frame_id=fid,
            timestamp_ms=ts_ms,
            ball_state=ball_state_dict,
            ball_x=round(bx, 2) if bx is not None else None,
            ball_y=round(by, 2) if by is not None else None,
            ball_quality=ball_quality,
            possession_state=poss_state_type,
            possessing_team=poss_team,
            possessing_player_track_id=eff_poss_player_id,
            attack_directions=attack_info,
            team_a_shape=shape_a,
            team_b_shape=shape_b,
            per_player_features=per_player_features,
            controller_pressure=controller_pressure,
            candidate_passing_lanes=candidate_lanes,
            global_features=global_features,
            uncertainty=uncertainties,
            metadata={"match_id": match_id},
        )

    def _extract_event_snapshots(
        self,
        operational_actions: List[Dict[str, Any]],
        attributions: List[Any],
        tactical_frames: List[TacticalFrame],
    ) -> List[EventTacticalSnapshot]:
        """Construct multi-timestamp tactical snapshots around each operational action event."""
        attr_by_event = {a.event_id: a for a in attributions}
        snapshots: List[EventTacticalSnapshot] = []
        n_total_frames = len(tactical_frames)
        fps = 25.0
        if n_total_frames > 1:
            first_delta_ms = tactical_frames[1].timestamp_ms - tactical_frames[0].timestamp_ms
            if first_delta_ms > 0:
                fps = 1000.0 / first_delta_ms

        for act in operational_actions:
            eid = act.get("event_id", "")
            fid = act.get("frame_id", 0)
            ts_ms = act.get("timestamp_ms", 0)
            aclass = act.get("action_class", "")
            op_stat = act.get("operational_status", "REVIEW")
            attr = attr_by_event.get(eid)
            if not attr:
                continue

            sub_snapshots = []
            for offset_s in self.config.snapshot_offsets_s:
                offset_frames = int(round(offset_s * fps))
                target_f = max(0, min(n_total_frames - 1, fid + offset_frames))
                tf = tactical_frames[target_f]

                # Extract concise summary for snapshot
                snap_entry = {
                    "offset_s": offset_s,
                    "frame_id": target_f,
                    "timestamp_ms": tf.timestamp_ms,
                    "ball_state": tf.ball_state,
                    "possession_state": tf.possession_state,
                    "possessing_team": tf.possessing_team,
                    "possessing_player_track_id": tf.possessing_player_track_id,
                    "pressure_score": tf.controller_pressure.pressure_score if tf.controller_pressure else None,
                    "candidate_lanes_count": len(tf.candidate_passing_lanes),
                    "team_a_centroid": tf.global_features.team_a_centroid,
                    "team_b_centroid": tf.global_features.team_b_centroid,
                    "coverage_quality": tf.global_features.coverage_quality.value,
                }
                sub_snapshots.append(snap_entry)

            snap = EventTacticalSnapshot(
                event_id=eid,
                action_class=aclass,
                event_frame=fid,
                event_timestamp_ms=ts_ms,
                operational_status=op_stat,
                stage7_team_label=attr.stage7_team_label,
                stage7_team_mapping_status=attr.stage7_team_mapping_status,
                local_context_team=attr.local_context_team,
                actor_attribution=attr,
                snapshot_offsets_s=self.config.snapshot_offsets_s,
                snapshots=sub_snapshots,
            )
            snapshots.append(snap)

        return snapshots
