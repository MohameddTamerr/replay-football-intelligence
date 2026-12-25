"""Generate all Stage 11 Tactical Mistake Detection outputs, audits, and videos."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from replay.mistakes.config import MistakeConfig
from replay.mistakes.runner import run_stage11_mistake_pipeline
from replay.mistakes.visualizer import MistakeVisualizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_stage11")


def main():
    logger.info("=== Running Stage 11 Mistake Pipeline (Run 1) ===")
    res1 = run_stage11_mistake_pipeline()
    sum1 = res1["summary"]

    logger.info("=== Running Stage 11 Mistake Pipeline (Run 2: Determinism Check) ===")
    res2 = run_stage11_mistake_pipeline()
    sum2 = res2["summary"]

    # 1. Determinism assertion
    dec1 = res1["decision_mistakes"]
    dec2 = res2["decision_mistakes"]
    assert len(dec1) == len(dec2), f"Decision mistake count mismatch: {len(dec1)} vs {len(dec2)}"

    for d1, d2 in zip(dec1, dec2):
        assert d1.mistake_id == d2.mistake_id, "Mistake ID mismatch"
        assert d1.classification == d2.classification, "Classification mismatch"
        assert d1.classification_confidence == d2.classification_confidence, "Confidence mismatch"
        assert abs(d1.value_gap - d2.value_gap) < 1e-6, "Value gap mismatch"
        assert d1.actual_option_rank == d2.actual_option_rank, "Actual rank mismatch"
        assert d1.reference_alternative_option_id == d2.reference_alternative_option_id, "Ref alt mismatch"

    assess1 = res1["mistake_assessments"]
    assess2 = res2["mistake_assessments"]
    assert len(assess1) == len(assess2), "Assessment count mismatch"
    for a1, a2 in zip(assess1, assess2):
        assert a1.event_id == a2.event_id, "Assessment event ID mismatch"
        assert a1.classification == a2.classification, "Assessment classification mismatch"
        assert a1.reason == a2.reason, "Assessment reason mismatch"

    pos1 = res1["positioning_records"]
    pos2 = res2["positioning_records"]
    assert len(pos1) == len(pos2), f"Positioning records count mismatch: {len(pos1)} vs {len(pos2)}"
    for p1, p2 in zip(pos1, pos2):
        assert p1.mistake_id == p2.mistake_id, "Positioning mistake ID mismatch"
        assert p1.classification == p2.classification, "Positioning classification mismatch"
        assert abs(p1.value_gap - p2.value_gap) < 1e-6, "Positioning gap mismatch"

    ep1 = res1["episodes"]
    ep2 = res2["episodes"]
    assert len(ep1) == len(ep2), f"Episodes count mismatch: {len(ep1)} vs {len(ep2)}"
    for e1, e2 in zip(ep1, ep2):
        assert e1.episode_id == e2.episode_id, "Episode ID mismatch"
        assert e1.track_id == e2.track_id, "Episode track mismatch"
        assert e1.start_frame == e2.start_frame and e1.end_frame == e2.end_frame, "Episode frames mismatch"
        assert abs(e1.peak_gap - e2.peak_gap) < 1e-6, "Episode peak gap mismatch"
        assert e1.classification == e2.classification, "Episode classification mismatch"

    logger.info("Determinism verified: 100% identical outputs across consecutive pipeline runs!")

    # 2. Generate Visual Audit Artifacts (6 JPGs)
    viz = MistakeVisualizer(video_path="data/test/sample_match.mp4")
    val_dir = Path("outputs/validation/stage_11")
    val_dir.mkdir(parents=True, exist_ok=True)

    logger.info("1/6 Rendering decision_mistake_audit.jpg...")
    viz.create_decision_mistake_audit(assess1, dec1, str(val_dir / "decision_mistake_audit.jpg"))

    logger.info("2/6 Rendering f022_decision_mistake_deep_audit.jpg...")
    f022_rec = next(r for r in dec1 if r.event_id == "act_b_0001")
    viz.create_f022_deep_audit(f022_rec, str(val_dir / "f022_decision_mistake_deep_audit.jpg"))

    logger.info("3/6 Rendering option_value_robustness_audit.jpg...")
    viz.create_option_value_robustness_audit(f022_rec, res1["family_scale_audit"], str(val_dir / "option_value_robustness_audit.jpg"))

    logger.info("4/6 Rendering positioning_mistake_audit.jpg...")
    viz.create_positioning_mistake_audit(pos1, str(val_dir / "positioning_mistake_audit.jpg"))

    logger.info("5/6 Rendering positioning_episode_audit.jpg...")
    viz.create_positioning_episode_audit(ep1, str(val_dir / "positioning_episode_audit.jpg"))

    logger.info("6/6 Rendering mistake_timeline.jpg...")
    viz.create_mistake_timeline(assess1, ep1, str(val_dir / "mistake_timeline.jpg"))

    # 3. Generate Videos (2 MP4s)
    logger.info("Rendering mistake context videos (750 frames, 25 FPS)...")
    viz.generate_videos(
        assess1,
        dec1,
        ep1,
        overlay_output_path=str(val_dir / "mistake_context_overlay.mp4"),
        topdown_output_path=str(val_dir / "topdown_mistake_context.mp4"),
    )

    logger.info("All Stage 11 visual artifacts and videos successfully generated!")


if __name__ == "__main__":
    main()
