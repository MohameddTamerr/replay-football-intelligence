"""Canonical Stage Catalog for RE:PLAY Platform.

Defines human-readable names, descriptions, numbers, and aliases for all 17 roadmap stages.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class StageMeta:
    """Metadata definition for a RE:PLAY pipeline stage."""
    number: int
    name: str
    code_name: str
    description: str
    aliases: tuple[str, ...]

    @property
    def display_title(self) -> str:
        """Formatted canonical title: 'Stage X: <Name>'."""
        return f"Stage {self.number}: {self.name}"

    @property
    def cli_tag(self) -> str:
        """Primary CLI argument tag: 'stage-<number>'."""
        return f"stage-{self.number}"


# Authoritative catalog of all 17 roadmap stages
STAGES: Dict[int, StageMeta] = {
    0: StageMeta(
        number=0,
        name="Foundation & Data Contracts",
        code_name="foundation",
        description="Canonical schemas, configuration system, memory guards, and artifact contracts.",
        aliases=("0", "stage0", "stage-0", "foundation", "contracts"),
    ),
    1: StageMeta(
        number=1,
        name="Video Ingestion & Metadata API",
        code_name="video_ingestion",
        description="Lossless video decoding, frame-accurate seeking, and metadata probing.",
        aliases=("1", "stage1", "stage-1", "video", "ingestion", "metadata"),
    ),
    2: StageMeta(
        number=2,
        name="Camera Calibration & Pitch Homography",
        code_name="camera_calibration",
        description="Pitch markings detection, RANSAC homography, and canonical 105x68m metric mapping.",
        aliases=("2", "stage2", "stage-2", "calib", "calibration", "homography"),
    ),
    3: StageMeta(
        number=3,
        name="Object Detection (Players & Ball)",
        code_name="object_detection",
        description="Football-specific bounding box detection for players, goalkeepers, referees, and ball.",
        aliases=("3", "stage3", "stage-3", "detection", "detector", "yolo"),
    ),
    4: StageMeta(
        number=4,
        name="Multi-Object Tracking & Visual Continuity",
        code_name="tracking",
        description="Spatio-temporal multi-object tracking, CMC camera motion compensation, and ReID continuity.",
        aliases=("4", "stage4", "stage-4", "tracking", "tracker", "mot", "reid"),
    ),
    5: StageMeta(
        number=5,
        name="Team Affiliation & Jersey Number Recognition",
        code_name="jersey_recognition",
        description="Team kit color clustering, back-torso number ROI localization, and OCR jersey recognition.",
        aliases=("5", "stage5", "stage-5", "identity", "team", "jersey", "ocr"),
    ),
    6: StageMeta(
        number=6,
        name="Physical GameState Reconstruction",
        code_name="gamestate",
        description="2D metric pitch coordinate fusion, physical player velocity estimation, and spatial boundaries.",
        aliases=("6", "stage6", "stage-6", "gamestate", "reconstruction", "pitch_coords"),
    ),
    7: StageMeta(
        number=7,
        name="Team Tactical Action Spotting",
        code_name="action_spotting",
        description="Deep temporal action spotting for passes, shots, crosses, tackles, and tactical events.",
        aliases=("7", "stage7", "stage-7", "actions", "spotting", "events"),
    ),
    8: StageMeta(
        number=8,
        name="Ball Possession & Trajectory Physics",
        code_name="ball_physics",
        description="Continuous 3D ball trajectory modeling, possession attribution, and turnover detection.",
        aliases=("8", "stage8", "stage-8", "ball", "possession", "turnovers"),
    ),
    9: StageMeta(
        number=9,
        name="Tactical Feature Extraction & Pitch Control",
        code_name="pitch_control",
        description="Voronoi pitch partitioning, Spearritt pitch control surfaces, and Expected Threat (xT).",
        aliases=("9", "stage9", "stage-9", "tactics", "pitch_control", "xt", "pressure"),
    ),
    10: StageMeta(
        number=10,
        name="Player Decision Analysis & Mistake Forensics",
        code_name="mistake_detection",
        description="Automated high-leverage decision evaluation, suboptimal action detection, and mistake tagging.",
        aliases=("10", "stage10", "stage-10", "decisions", "mistakes", "forensics"),
    ),
    11: StageMeta(
        number=11,
        name="Counterfactual Tactical Simulation",
        code_name="counterfactual_simulation",
        description="Alternative tactical choice simulation, what-if spatial simulations, and delta-xT scoring.",
        aliases=("11", "stage11", "stage-11", "counterfactual", "simulation", "whatif"),
    ),
    12: StageMeta(
        number=12,
        name="Counterfactual Alternative Generation",
        code_name="alternative_generation",
        description="Generative spatial path synthesis for unchosen high-leverage passing options.",
        aliases=("12", "stage12", "stage-12", "alternatives", "path_synthesis"),
    ),
    13: StageMeta(
        number=13,
        name="Automatic Mistake Clip Extraction",
        code_name="mistake_clips",
        description="Automated broadcast clipping around flagged tactical breakdowns for video review.",
        aliases=("13", "stage13", "stage-13", "clips", "review_clips"),
    ),
    14: StageMeta(
        number=14,
        name="2D Interactive Tactical Replay",
        code_name="2d_replay",
        description="Interactive top-down 2D radar pitch animation and tactical telemetry dashboard.",
        aliases=("14", "stage14", "stage-14", "2d", "radar", "dashboard"),
    ),
    15: StageMeta(
        number=15,
        name="3D Digital Twin Simulation",
        code_name="3d_simulation",
        description="3D spatial scene reconstruction with realistic player avatars and animated ball physics.",
        aliases=("15", "stage15", "stage-15", "3d", "digital_twin"),
    ),
    16: StageMeta(
        number=16,
        name="VR Tactical Decision Training",
        code_name="vr_training",
        description="First-person virtual reality cognitive training recreating match situations for players.",
        aliases=("16", "stage16", "stage-16", "vr", "cognitive_training"),
    ),
}


def get_stage_by_query(query: str | int) -> Optional[StageMeta]:
    """Find a stage by number, code name, or any registered alias."""
    if isinstance(query, int):
        return STAGES.get(query)

    q = str(query).strip().lower()
    # Direct number match
    if q.isdigit():
        num = int(q)
        return STAGES.get(num)

    # Search through aliases
    for stage in STAGES.values():
        if q in stage.aliases or q == stage.cli_tag or q == stage.code_name:
            return stage

    return None


def format_stage_list() -> str:
    """Format an informative tabular list of all available stages with their names."""
    lines = [
        "=" * 72,
        "RE:PLAY Pipeline Stage Catalog (Stages 0 to 16)",
        "=" * 72,
        f"{'Stage':<10} {'Stage Name':<42} {'Alias / Tag':<18}",
        "-" * 72,
    ]
    for num, meta in sorted(STAGES.items()):
        lines.append(f"[{num:>2}]       {meta.name:<42} {meta.cli_tag:<18}")
    lines.append("=" * 72)
    return "\n".join(lines)
