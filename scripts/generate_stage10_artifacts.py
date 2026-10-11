"""Generate all Stage 10 Player Decision Analysis outputs, audits, and videos."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from replay.decision.config import DecisionConfig
from replay.decision.runner import run_stage10_decision_pipeline
from replay.decision.visualizer import DecisionVisualizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_stage10")


def main():
    logger.info("=== Running Stage 10 Decision Pipeline (Run 1) ===")
    res1 = run_stage10_decision_pipeline()
    sum1 = res1["summary"]

    logger.info("=== Running Stage 10 Decision Pipeline (Run 2: Determinism Check) ===")
    res2 = run_stage10_decision_pipeline()
    sum2 = res2["summary"]

    # 1. Determinism assertion
    opps1 = res1["decision_opportunities"]
    opps2 = res2["decision_opportunities"]
    assert len(opps1) == len(opps2), f"Decision count mismatch: {len(opps1)} vs {len(opps2)}"

    for o1, o2 in zip(opps1, opps2):
        assert o1.decision_id == o2.decision_id, "Decision ID mismatch"
        assert o1.decision_frame == o2.decision_frame, f"Decision frame mismatch for {o1.decision_id}"
        assert o1.execution_frame == o2.execution_frame, f"Execution frame mismatch for {o1.decision_id}"
        assert o1.actual_option_id == o2.actual_option_id, f"Actual option mismatch for {o1.decision_id}"
        if o1.actual_option_value is not None:
            assert o2.actual_option_value is not None
            assert abs(o1.actual_option_value - o2.actual_option_value) < 1e-6, f"Actual value mismatch for {o1.decision_id}"
        else:
            assert o2.actual_option_value is None

        if o1.highest_available_option_value is not None:
            assert o2.highest_available_option_value is not None
            assert abs(o1.highest_available_option_value - o2.highest_available_option_value) < 1e-6, f"Highest value mismatch for {o1.decision_id}"
        else:
            assert o2.highest_available_option_value is None

        if o1.value_gap is not None:
            assert o2.value_gap is not None
            assert abs(o1.value_gap - o2.value_gap) < 1e-6, f"Value gap mismatch for {o1.decision_id}"
        else:
            assert o2.value_gap is None
        assert o1.actual_option_rank == o2.actual_option_rank, f"Rank mismatch for {o1.decision_id}"
        assert len(o1.candidate_options) == len(o2.candidate_options), f"Candidate options count mismatch for {o1.decision_id}"

    pos1 = res1["positioning_opportunities"]
    pos2 = res2["positioning_opportunities"]
    assert len(pos1) == len(pos2), f"Positioning opps count mismatch: {len(pos1)} vs {len(pos2)}"
    for p1, p2 in zip(pos1, pos2):
        assert p1.opportunity_id == p2.opportunity_id, "Positioning opp ID mismatch"
        assert abs(p1.x - p2.x) < 1e-6 and abs(p1.y - p2.y) < 1e-6, "Position coordinates mismatch"
        assert len(p1.candidate_movement_options) == len(p2.candidate_movement_options), "Movement candidate count mismatch"

    logger.info("Determinism verified: 100% identical outputs across consecutive pipeline runs!")

    # 2. Generate Visual Audit Artifacts (6 JPGs)
    viz = DecisionVisualizer(video_path="data/test/sample_match.mp4")
    val_dir = Path("outputs/validation/stage_10")
    val_dir.mkdir(parents=True, exist_ok=True)

    logger.info("1/6 Rendering decision_opportunity_audit.jpg...")
    viz.create_decision_opportunity_audit(opps1, str(val_dir / "decision_opportunity_audit.jpg"))

    logger.info("2/6 Rendering pass_option_completeness_audit.jpg...")
    viz.create_pass_option_completeness_audit(opps1, str(val_dir / "pass_option_completeness_audit.jpg"))

    logger.info("3/6 Rendering actual_action_resolution_audit.jpg...")
    viz.create_actual_action_resolution_audit(opps1, str(val_dir / "actual_action_resolution_audit.jpg"))

    logger.info("4/6 Rendering option_value_audit.jpg...")
    viz.create_option_value_audit(opps1, str(val_dir / "option_value_audit.jpg"))

    logger.info("5/6 Rendering ball_reliability_decision_gate_audit.jpg...")
    viz.create_ball_reliability_decision_gate_audit(opps1, str(val_dir / "ball_reliability_decision_gate_audit.jpg"))

    logger.info("6/6 Rendering positioning_opportunity_audit.jpg...")
    viz.create_positioning_opportunity_audit(pos1, str(val_dir / "positioning_opportunity_audit.jpg"))

    # 3. Generate Videos (2 MP4s)
    logger.info("Rendering decision context videos (750 frames, 25 FPS)...")
    viz.generate_videos(
        opps1,
        overlay_output_path=str(val_dir / "decision_context_overlay.mp4"),
        topdown_output_path=str(val_dir / "topdown_decision_context.mp4"),
    )

    logger.info("All Stage 10 visual artifacts and videos successfully generated!")


if __name__ == "__main__":
    main()
