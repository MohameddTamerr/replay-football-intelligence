"""Configuration for RE:PLAY Talent ID live practice assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from replay.talent_id.schemas import PlayingPosition


Role = Literal["GK", "CB", "LB", "RB", "CDM", "CM", "CAM", "LW", "RW", "ST"]


@dataclass
class DetectorConfig:
    """Object detector settings for the batch match pipeline."""

    weights: str = "yolo11m.pt"
    conf: float = 0.50
    nms: float = 0.45
    device: str = "cuda"
    # RE:PLAY uses class 0 = person and 32 = ball (COCO).
    player_class: int = 0
    ball_class: int = 32


@dataclass
class TrackerConfig:
    """Multi-object tracker settings for the batch match pipeline."""

    reid_model: str = "osnet_x1_0_market1501.pt"
    max_age: int = 30
    min_hits: int = 3
    iou_thresh: float = 0.30


@dataclass
class PoseConfig:
    """Pose estimation settings for the batch match pipeline."""

    model: str = "rtmpose-m_8xb256-420e_coco-256x192"
    det_score_thresh: float = 0.50
    kpt_score_thresh: float = 0.30
    device: str = "cuda"


@dataclass
class PipelineConfig:
    """Configuration for batch match processing and metric aggregation."""

    video_path: str = ""
    match_id: str = "match_001"
    team_a: str = "Team A"
    team_b: str = "Team B"
    output_dir: Path = Path("outputs")

    # Process every Nth frame (5 is approximately 6 fps from a 30 fps source).
    sample_rate: int = 5
    window_sec: float = 10.0
    min_visible_ratio: float = 0.40

    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0

    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)

    use_pose: bool = True
    validate_mode: bool = False


class TalentIDConfig(BaseModel):
    """Runtime config for live Talent ID pipeline."""

    session_id: str = "practice_live"
    output_dir: str = "outputs/practice_live/talent_id"

    # How often to emit live cards (frames between snapshots).
    emit_every_n_frames: int = 15
    min_frames_for_score: int = 30
    min_seconds_for_role_change: float = 60.0

    # Physical thresholds (metric pitch space).
    sprint_speed_mps: float = 7.0
    high_accel_mps2: float = 2.5
    cod_heading_change_deg: float = 45.0
    possession_touch_radius_m: float = 1.5

    # Optional roster: track_id or jersey -> assigned position / name.
    roster: Dict[str, Dict[str, str]] = Field(
        default_factory=dict,
        description="Map player_id/track_id/jersey to {position, display_name, team_label}",
    )
    default_position: PlayingPosition = PlayingPosition.UNKNOWN

    # Upstream artifact paths (batch replay / dry-run from existing stages).
    gamestate_path: str = "outputs/sample_match/gamestate/game_state.jsonl"
    tactical_frames_path: str = "outputs/sample_match/tactics/tactical_frames.jsonl"
    possession_path: str = "outputs/sample_match/possession/possession_states.jsonl"
    decision_opportunities_path: str = "outputs/sample_match/decisions/decision_opportunities.jsonl"
    positioning_opportunities_path: str = (
        "outputs/sample_match/decisions/positioning_opportunities.jsonl"
    )
    mistakes_path: str = "outputs/sample_match/mistakes/decision_mistakes.jsonl"
    positioning_mistakes_path: str = (
        "outputs/sample_match/mistakes/positioning_mistake_episodes.jsonl"
    )

    # Live source (camera index or video path). None = artifact dry-run.
    source: Optional[str] = None
    camera_index: Optional[int] = None
    max_frames: Optional[int] = None

    # Pose backend: stub until RTMPose worker is wired.
    pose_backend: str = "stub"
    enable_pose: bool = True

    # Final scorer: rule_weighted now; xgboost when a trained model exists.
    scorer_backend: str = "rule_weighted"
    xgboost_model_path: Optional[str] = None

    write_jsonl_snapshots: bool = True
    write_latest_cards: bool = True


# Feature → Talent dimension membership for scoring / SHAP-style explanation.
DIMENSION_FEATURE_MAP: Dict[str, List[str]] = {
    "technical": [
        "pass_accuracy",
        "pass_speed",
        "first_touch_error",
        "ball_control_score",
        "dribble_success",
        "weak_foot_usage",
        "shot_accuracy",
    ],
    "tactical": [
        "passing_lane_usage",
        "support_positioning",
        "off_ball_movement",
        "space_creation",
        "defensive_positioning",
    ],
    "physical": [
        "max_speed",
        "acceleration",
        "deceleration",
        "sprint_count",
        "change_of_direction",
    ],
    "decision_making": [
        "decision_quality",
        "pressure_success",
        "reaction_time",
    ],
    "movement_mechanics": [
        "body_orientation",
        "balance_score",
        "movement_efficiency",
        "change_of_direction",
    ],
    "defensive_awareness": [
        "defensive_positioning",
        "pressure_success",
        "reaction_time",
    ],
}


# Position-specific weights over dimensions (sum does not need to be 1; normalized at score time).
POSITION_DIMENSION_WEIGHTS: Dict[PlayingPosition, Dict[str, float]] = {
    PlayingPosition.GK: {
        "technical": 0.15,
        "tactical": 0.20,
        "physical": 0.10,
        "decision_making": 0.25,
        "movement_mechanics": 0.10,
        "defensive_awareness": 0.20,
    },
    PlayingPosition.CB: {
        "technical": 0.12,
        "tactical": 0.18,
        "physical": 0.12,
        "decision_making": 0.18,
        "movement_mechanics": 0.10,
        "defensive_awareness": 0.30,
    },
    PlayingPosition.FB: {
        "technical": 0.15,
        "tactical": 0.15,
        "physical": 0.25,
        "decision_making": 0.15,
        "movement_mechanics": 0.12,
        "defensive_awareness": 0.18,
    },
    PlayingPosition.WB: {
        "technical": 0.16,
        "tactical": 0.14,
        "physical": 0.28,
        "decision_making": 0.14,
        "movement_mechanics": 0.12,
        "defensive_awareness": 0.16,
    },
    PlayingPosition.DM: {
        "technical": 0.18,
        "tactical": 0.22,
        "physical": 0.12,
        "decision_making": 0.20,
        "movement_mechanics": 0.08,
        "defensive_awareness": 0.20,
    },
    PlayingPosition.CM: {
        "technical": 0.20,
        "tactical": 0.22,
        "physical": 0.15,
        "decision_making": 0.22,
        "movement_mechanics": 0.08,
        "defensive_awareness": 0.13,
    },
    PlayingPosition.AM: {
        "technical": 0.22,
        "tactical": 0.20,
        "physical": 0.12,
        "decision_making": 0.25,
        "movement_mechanics": 0.11,
        "defensive_awareness": 0.10,
    },
    PlayingPosition.WM: {
        "technical": 0.20,
        "tactical": 0.15,
        "physical": 0.22,
        "decision_making": 0.18,
        "movement_mechanics": 0.15,
        "defensive_awareness": 0.10,
    },
    PlayingPosition.RW: {
        "technical": 0.22,
        "tactical": 0.14,
        "physical": 0.24,
        "decision_making": 0.18,
        "movement_mechanics": 0.14,
        "defensive_awareness": 0.08,
    },
    PlayingPosition.LW: {
        "technical": 0.22,
        "tactical": 0.14,
        "physical": 0.24,
        "decision_making": 0.18,
        "movement_mechanics": 0.14,
        "defensive_awareness": 0.08,
    },
    PlayingPosition.ST: {
        "technical": 0.24,
        "tactical": 0.14,
        "physical": 0.20,
        "decision_making": 0.20,
        "movement_mechanics": 0.12,
        "defensive_awareness": 0.10,
    },
    PlayingPosition.UNKNOWN: {
        "technical": 1 / 6,
        "tactical": 1 / 6,
        "physical": 1 / 6,
        "decision_making": 1 / 6,
        "movement_mechanics": 1 / 6,
        "defensive_awareness": 1 / 6,
    },
}


# Human-readable labels for strengths / weak spots.
FEATURE_LABELS: Dict[str, str] = {
    "max_speed": "Top speed",
    "acceleration": "Acceleration",
    "deceleration": "Deceleration control",
    "sprint_count": "Sprint frequency",
    "change_of_direction": "Change of direction",
    "pass_accuracy": "Pass accuracy",
    "pass_speed": "Pass speed",
    "first_touch_error": "First touch",
    "ball_control_score": "Ball control",
    "dribble_success": "Dribbling / 1v1",
    "weak_foot_usage": "Weak-foot usage",
    "shot_accuracy": "Finishing",
    "pressure_success": "Play under pressure",
    "decision_quality": "Decision making",
    "passing_lane_usage": "Passing lane selection",
    "support_positioning": "Support positioning",
    "off_ball_movement": "Off-ball movement",
    "space_creation": "Space creation",
    "defensive_positioning": "Defensive positioning",
    "reaction_time": "Reaction time",
    "body_orientation": "Body orientation",
    "balance_score": "Balance",
    "movement_efficiency": "Movement efficiency",
}
