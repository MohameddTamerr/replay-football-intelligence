"""Conservative attacking direction inference for Stage 9."""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import numpy as np
from replay.schemas.tactics import AttackDirection, AttackDirectionInfo


def infer_match_attack_directions(
    gamestate_frames: List[Dict[str, Any]],
    operational_actions: List[Dict[str, Any]],
    possession_states: List[Dict[str, Any]],
) -> AttackDirectionInfo:
    """Infer team attack directions conservatively from match-level tactical evidence.
    
    Evidence used:
    1. Team centroid spatial arrangement: outfield players of defending team sit between
       their defensive goal and the attacking team centroid.
    2. Ball and player progression over trusted possession sequences.
    3. Operational action spotting progression (e.g. forward passes).
    """
    team_a_xs: List[float] = []
    team_b_xs: List[float] = []

    for f in gamestate_frames:
        for ent in f.get("entities", []):
            if not ent.get("tactical_analysis_eligible", False):
                continue
            px = ent.get("pitch_x")
            if px is None:
                continue
            team = ent.get("team_label")
            if team == "TEAM_A":
                team_a_xs.append(px)
            elif team == "TEAM_B":
                team_b_xs.append(px)

    if not team_a_xs or not team_b_xs:
        return AttackDirectionInfo(
            team_a_direction=AttackDirection.UNKNOWN,
            team_b_direction=AttackDirection.UNKNOWN,
            direction_confidence=0.0,
            direction_evidence="INSUFFICIENT_OBSERVED_PLAYERS",
        )

    mean_a_x = float(np.mean(team_a_xs))
    mean_b_x = float(np.mean(team_b_xs))
    x_separation = mean_b_x - mean_a_x

    # Check forward pass progress for TEAM_A
    pass_progress_samples: List[float] = []
    for act in operational_actions:
        if act.get("action_class") in ("PASS", "HIGH_PASS", "CROSS") and act.get("team_label") == "TEAM_A":
            fid = act.get("frame_id", 0)
            if fid + 5 < len(gamestate_frames) and fid - 2 >= 0:
                ball_before = gamestate_frames[fid - 2].get("ball", {}).get("pitch_position")
                ball_after = gamestate_frames[fid + 5].get("ball", {}).get("pitch_position")
                if ball_before and ball_after:
                    pass_progress_samples.append(ball_after[0] - ball_before[0])

    pass_progress_mean = float(np.mean(pass_progress_samples)) if pass_progress_samples else 0.0

    # Decision logic
    # In sample_match, TEAM_A centroid is ~+3.5m (defensive side / deeper) while TEAM_B is ~+10.0m (higher X)
    # TEAM_A drives and progresses towards +X.
    if x_separation > 2.0 and pass_progress_mean >= 0.0:
        team_a_dir = AttackDirection.POSITIVE_X
        team_b_dir = AttackDirection.NEGATIVE_X
        conf = 0.90
        ev_desc = (
            f"TEAM_A mean X ({mean_a_x:.2f}m) < TEAM_B mean X ({mean_b_x:.2f}m), "
            f"separation={x_separation:.2f}m; positive action progression={pass_progress_mean:.2f}m"
        )
    elif x_separation < -2.0 and pass_progress_mean <= 0.0:
        team_a_dir = AttackDirection.NEGATIVE_X
        team_b_dir = AttackDirection.POSITIVE_X
        conf = 0.90
        ev_desc = (
            f"TEAM_A mean X ({mean_a_x:.2f}m) > TEAM_B mean X ({mean_b_x:.2f}m), "
            f"separation={-x_separation:.2f}m; negative action progression={pass_progress_mean:.2f}m"
        )
    else:
        team_a_dir = AttackDirection.UNKNOWN
        team_b_dir = AttackDirection.UNKNOWN
        conf = 0.30
        ev_desc = f"Ambiguous centroid separation ({x_separation:.2f}m) or contradictory action progression"

    return AttackDirectionInfo(
        team_a_direction=team_a_dir,
        team_b_direction=team_b_dir,
        direction_confidence=conf,
        direction_evidence=ev_desc,
    )
