"""Generate all Pre-Stage-10 Ball Track Reliability outputs and visual validation artifacts."""

import logging
import sys
from pathlib import Path
from replay.ball_reliability.config import BallReliabilityConfig
from replay.ball_reliability.runner import run_ball_reliability_pipeline
from replay.ball_reliability.visualizer import BallReliabilityVisualizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_artifacts")


def main():
    logger.info("Running ball reliability pipeline run 1...")
    res1 = run_ball_reliability_pipeline()
    sum1 = res1["summary"]

    logger.info("Running ball reliability pipeline run 2 (determinism check)...")
    res2 = run_ball_reliability_pipeline()
    sum2 = res2["summary"]

    # Verify 750/750 frame statuses identical
    recs1 = res1["validated_records"]
    recs2 = res2["validated_records"]
    assert len(recs1) == len(recs2) == 750, "Frame count mismatch"
    diff_status = [f for f in range(750) if recs1[f].final_status != recs2[f].final_status]
    assert len(diff_status) == 0, f"Determinism failure in final_status: {diff_status}"
    diff_cands = [f for f in range(750) if recs1[f].selected_candidate_id != recs2[f].selected_candidate_id]
    assert len(diff_cands) == 0, f"Determinism failure in selected_candidate_id: {diff_cands}"
    diff_reasons = [f for f in range(750) if recs1[f].rejection_reasons != recs2[f].rejection_reasons]
    assert len(diff_reasons) == 0, f"Determinism failure in rejection_reasons: {diff_reasons}"
    logger.info("Determinism confirmed: 750/750 frames identical across runs!")

    # Now generate visual artifacts
    logger.info("Generating visual validation artifacts...")
    viz = BallReliabilityVisualizer()
    val_dir = Path("outputs/validation/ball_reliability_patch")

    logger.info("1/6 Rendering field_marking_false_positive_audit.jpg...")
    viz.create_field_marking_false_positive_audit(
        res1["raw_candidates"],
        recs1,
        str(val_dir / "field_marking_false_positive_audit.jpg"),
    )

    logger.info("2/6 Rendering filter_reset_cause_audit.jpg...")
    viz.create_filter_reset_cause_audit(
        res1["filter_resets_audit"],
        str(val_dir / "filter_reset_cause_audit.jpg"),
    )

    logger.info("3/6 Rendering ball_candidate_reliability_audit.jpg...")
    viz.create_ball_candidate_reliability_audit(
        sum1,
        str(val_dir / "ball_candidate_reliability_audit.jpg"),
    )

    import json
    stage8_traj = [json.loads(l) for l in open("outputs/sample_match/possession/ball_trajectory.jsonl", encoding="utf-8")]
    logger.info("4/6 Rendering ball_reliability_timeline.jpg...")
    viz.create_ball_reliability_timeline(
        recs1,
        stage8_traj,
        str(val_dir / "ball_reliability_timeline.jpg"),
    )

    logger.info("5/6 & 6/6 Rendering 750-frame overlay and topdown mp4 videos...")
    viz.generate_videos(
        res1["raw_candidates"],
        recs1,
        str(val_dir / "ball_reliability_overlay.mp4"),
        str(val_dir / "topdown_ball_reliability.mp4"),
    )

    logger.info("All Pre-Stage-10 validation artifacts successfully created!")


if __name__ == "__main__":
    main()
