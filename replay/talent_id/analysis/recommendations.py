"""
replay_talent_id/analysis/recommendations.py
Converts weak-spot patterns into prioritised, actionable drill recommendations.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional
from .weak_spot_detector import PatternResult, WeakSpotReport


@dataclass
class Recommendation:
    priority: int          # 1 = highest
    dimension: str
    feature: str
    title: str
    drill_type: str
    focus_area: str
    intensity: str         # "light" | "moderate" | "high"
    progression: str
    evidence: str          # what triggered this — shows coach the data trail
    sessions_per_week: int
    duration_min: int


# ── Drill library ─────────────────────────────────────────────────────────
# key = feature name, value = drill spec (title, drill_type, focus, intensity,
#                                         progression, sessions_per_week, duration_min)

_DRILLS: Dict[str, Dict] = {
    "pass_accuracy": dict(
        title="Short-Range Passing Accuracy Circuits",
        drill_type="Rondo / passing grid",
        focus_area="Pass weight, timing, and accuracy under light pressure",
        intensity="moderate",
        progression="4v2 rondo → 5v2 with time pressure → 6v3 with positional rule",
        sessions_per_week=3, duration_min=20,
    ),
    "first_touch_error": dict(
        title="First Touch and Control Under Pressure",
        drill_type="Partner / machine feed",
        focus_area="Body orientation on receive, cushion touch, directional control",
        intensity="moderate",
        progression="Static receive → receive while moving → receive under press",
        sessions_per_week=4, duration_min=15,
    ),
    "ball_control_score": dict(
        title="Close Control in Tight Space",
        drill_type="Small-sided game (4v4 on small pitch)",
        focus_area="Shielding, body feints, quick-touch sequences",
        intensity="high",
        progression="Reduce pitch size weekly to increase pressure demands",
        sessions_per_week=3, duration_min=25,
    ),
    "dribble_success": dict(
        title="1v1 Dribbling — Beat the Defender",
        drill_type="1v1 attacking corridors",
        focus_area="Acceleration burst, body feint, change-of-direction dribble",
        intensity="high",
        progression="Mannequin → passive defender → active defender → game pressure",
        sessions_per_week=3, duration_min=20,
    ),
    "shot_accuracy": dict(
        title="Finishing and Shot Placement",
        drill_type="Finishing circuits (service → shoot)",
        focus_area="Shot technique, placement zones, both feet",
        intensity="moderate",
        progression="Unopposed → receive pass + shoot → 1v1 + finish",
        sessions_per_week=3, duration_min=20,
    ),
    "decision_quality": dict(
        title="Decision-Making Under Time Pressure",
        drill_type="Pressure training (reduced time rules)",
        focus_area="Pre-scan habit, option recognition speed, quick release",
        intensity="high",
        progression="2-second ball rule → 1-second rule → live press with trigger cue",
        sessions_per_week=3, duration_min=25,
    ),
    "pressure_success": dict(
        title="Composure and Ball Retention Under Press",
        drill_type="Press-resistance rondo / tight-space SSG",
        focus_area="Body shielding, turning out of pressure, quick release",
        intensity="high",
        progression="6v2 timed rondo → 4v4 press trigger → full match scenario",
        sessions_per_week=3, duration_min=25,
    ),
    "reaction_time": dict(
        title="Reaction and Anticipation Training",
        drill_type="Agility + visual reaction drills",
        focus_area="First-step speed, visual stimulus response, anticipation",
        intensity="high",
        progression="Light-gate reaction → partner signal → random stimulus",
        sessions_per_week=3, duration_min=15,
    ),
    "passing_lane_usage": dict(
        title="Scanning and Exploiting Passing Lanes",
        drill_type="Positional play + passing patterns",
        focus_area="Pre-scan habit, reading lanes, third-man combinations",
        intensity="moderate",
        progression="Shadow play → passive press → active press",
        sessions_per_week=3, duration_min=20,
    ),
    "support_positioning": dict(
        title="Support Angles and Positioning Off the Ball",
        drill_type="Positional shadow play",
        focus_area="Correct angles, distances, timing of support runs",
        intensity="moderate",
        progression="Walk-through shape → jogging → full speed with opposition",
        sessions_per_week=2, duration_min=20,
    ),
    "off_ball_movement": dict(
        title="Intelligent Movement Without the Ball",
        drill_type="Movement / run-pattern training",
        focus_area="Diagonal runs, third-man runs, timing off trigger cues",
        intensity="moderate",
        progression="Patterned runs → cue-triggered runs → full game context",
        sessions_per_week=2, duration_min=20,
    ),
    "space_creation": dict(
        title="Creating and Exploiting Space",
        drill_type="SSG with space-reward scoring rules",
        focus_area="Pulling defenders wide, combination play, overlap runs",
        intensity="high",
        progression="Structured movement → SSG with bonus for space created",
        sessions_per_week=2, duration_min=25,
    ),
    "max_speed": dict(
        title="Sprint Speed Development",
        drill_type="Sprint mechanics + linear speed training",
        focus_area="Drive phase, top-speed mechanics, relaxation at pace",
        intensity="high",
        progression="Technique drills → over-speed (slight downhill) → match-speed sprints",
        sessions_per_week=2, duration_min=20,
    ),
    "acceleration": dict(
        title="Explosive Acceleration Training",
        drill_type="Short sprint drills (5–15 m)",
        focus_area="First-step explosiveness, low drive angle, arm drive",
        intensity="high",
        progression="Resistance band sprints → plyometrics → flying starts",
        sessions_per_week=2, duration_min=20,
    ),
    "sprint_count": dict(
        title="High-Intensity Work Rate and Sprint Volume",
        drill_type="Interval fitness + SSG",
        focus_area="Repeated sprint ability, aerobic base, sprint recovery",
        intensity="high",
        progression="30:30 intervals → 10 × 30 m × 3 sets → repeated-sprint test",
        sessions_per_week=2, duration_min=30,
    ),
    "change_of_direction": dict(
        title="Agility and Multi-Directional Speed",
        drill_type="Agility ladder + COD drills",
        focus_area="Deceleration mechanics, plant-and-go, reactive COD",
        intensity="high",
        progression="Ladder drills → T-test → 5-10-5 shuttle → reactive COD",
        sessions_per_week=3, duration_min=20,
    ),
    "defensive_positioning": dict(
        title="Defensive Shape and Positioning",
        drill_type="Defensive shadow play + 1v1 defending",
        focus_area="Line discipline, pressing triggers, recovery run shape",
        intensity="moderate",
        progression="Walk-through shape → shadow defense → 1v1 → phase play",
        sessions_per_week=2, duration_min=20,
    ),
    "body_orientation": dict(
        title="Open Body Posture and Scanning Habits",
        drill_type="Technical receiving + scanning drills",
        focus_area="Half-turned stance on receive, shoulder scan, open first touch",
        intensity="light",
        progression="Stationary scan habit → walk → jog → match speed",
        sessions_per_week=3, duration_min=15,
    ),
    "balance_score": dict(
        title="Balance and Stability Under Challenge",
        drill_type="Balance / proprioception training",
        focus_area="Single-leg stability, core strength, balance under contact",
        intensity="moderate",
        progression="Balance board → ball work on unstable surface → live challenge",
        sessions_per_week=3, duration_min=15,
    ),
    "movement_efficiency": dict(
        title="Running Mechanics and Movement Efficiency",
        drill_type="Movement mechanics + coordination circuits",
        focus_area="Arm action, stride pattern, energy economy during sprint",
        intensity="moderate",
        progression="Slow-motion form work → strides → race-pace mechanics",
        sessions_per_week=2, duration_min=15,
    ),
    "weak_foot_usage": dict(
        title="Weak Foot Development",
        drill_type="Weak-foot-only practice",
        focus_area="Passing, receiving, and shooting with weak foot only",
        intensity="light",
        progression="Static passing → moving receive + pass → 1v1 with weak-foot restriction",
        sessions_per_week=4, duration_min=15,
    ),
    "deceleration": dict(
        title="Braking Mechanics and Controlled Deceleration",
        drill_type="Deceleration + direction change drills",
        focus_area="Controlled braking, low centre of gravity on stop",
        intensity="moderate",
        progression="Cone-stop drills → sprint-to-brake → sprint-brake-accelerate",
        sessions_per_week=2, duration_min=15,
    ),
}


class RecommendationEngine:

    def generate(
        self,
        report: WeakSpotReport,
        max_recs: int = 4,
    ) -> List[Recommendation]:
        """
        Convert the top weak spots from a WeakSpotReport into
        prioritised, drill-level recommendations.
        """
        top = report.top_weak_spots(n=max_recs)
        recs: List[Recommendation] = []

        for priority, spot in enumerate(top, start=1):
            spec = _DRILLS.get(spot.feature)
            if spec is None:
                continue
            evidence = (
                f"Found in {spot.evidence_count}/{report.windows_valid} windows | "
                f"consistency {spot.consistency:.0%} | "
                f"severity {spot.severity:.0%}"
            )
            recs.append(Recommendation(
                priority=priority,
                dimension=spot.dimension,
                feature=spot.feature,
                title=spec["title"],
                drill_type=spec["drill_type"],
                focus_area=spec["focus_area"],
                intensity=spec["intensity"],
                progression=spec["progression"],
                evidence=evidence,
                sessions_per_week=spec["sessions_per_week"],
                duration_min=spec["duration_min"],
            ))

        return recs