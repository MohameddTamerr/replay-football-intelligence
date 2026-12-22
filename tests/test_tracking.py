"""Automated unit tests for Stage 4 Multi-Object Tracking & ReID."""

from __future__ import annotations
import json
import tempfile
from pathlib import Path
import numpy as np
import pytest

from replay.schemas.common import PixelBoundingBox
from replay.schemas.perception import DetectionItem, TrackObservation, Tracklet
from replay.tracking.ball_tracker import BallTracker
from replay.tracking.bytetrack import ByteTrackBaseline
from replay.tracking.matching import (
    box_iou,
    box_iou_matrix,
    cosine_distance_matrix,
    is_class_compatible,
    linear_assignment,
)
from replay.tracking.reid_tracker import StrongSORTReIDBaseline


class TestTrackingSchemas:
    """Test TrackObservation and Tracklet serialization, validation, and contracts."""

    def test_track_observation_serialization(self):
        box = PixelBoundingBox(x1=100.0, y1=200.0, x2=150.0, y2=320.0)
        obs = TrackObservation(
            frame_id=50,
            timestamp_ms=2000,
            track_id=17,
            detection_id="f000050_d02",
            class_name="player",
            role_hint="player",
            bbox=box,
            confidence=0.92,
            is_predicted=False,
            backend="ByteTrackBaseline",
            metadata={"speed_px": 5.2},
        )

        d = obs.model_dump()
        assert d["frame_id"] == 50
        assert d["track_id"] == 17
        assert d["is_predicted"] is False
        assert d["bbox"]["x1"] == 100.0

        # Reconstruct
        recon = TrackObservation(**d)
        assert recon.track_id == 17
        assert recon.confidence == 0.92

    def test_tracklet_serialization(self):
        tracklet = Tracklet(
            track_id=12,
            class_name="player",
            start_frame=0,
            end_frame=150,
            start_timestamp_ms=0,
            end_timestamp_ms=6000,
            observation_count=145,
            detected_observation_count=140,
            predicted_observation_count=5,
            max_gap_frames=2,
            mean_confidence=0.88,
            status="finished",
        )

        d = tracklet.model_dump()
        assert d["track_id"] == 12
        assert d["observation_count"] == 145
        assert d["max_gap_frames"] == 2
        recon = Tracklet(**d)
        assert recon.track_id == 12
        assert recon.mean_confidence == 0.88


class TestMatchingAndClassCompatibility:
    """Test IoU, cosine distance, Hungarian assignment, and class gating."""

    def test_box_iou(self):
        b1 = [0.0, 0.0, 10.0, 10.0]
        b2 = [0.0, 0.0, 10.0, 10.0]
        assert pytest.approx(box_iou(b1, b2), abs=1e-5) == 1.0

        b3 = [10.0, 10.0, 20.0, 20.0]
        assert box_iou(b1, b3) == 0.0

        b4 = [5.0, 0.0, 15.0, 10.0]
        # Intersection = 5 * 10 = 50. Union = 100 + 100 - 50 = 150. IoU = 50 / 150 = 0.3333
        assert pytest.approx(box_iou(b1, b4), abs=1e-3) == 0.3333

    def test_class_compatibility(self):
        assert is_class_compatible("player", "player") is True
        assert is_class_compatible("goalkeeper", "goalkeeper") is True
        assert is_class_compatible("player", "goalkeeper") is True  # Role flicker tolerance
        assert is_class_compatible("goalkeeper", "player") is True

        # Referee is strictly isolated from players
        assert is_class_compatible("referee", "player") is False
        assert is_class_compatible("player", "referee") is False

        # Ball is strictly isolated from all humans
        assert is_class_compatible("ball", "player") is False
        assert is_class_compatible("player", "ball") is False
        assert is_class_compatible("ball", "ball") is True

    def test_linear_assignment_gating(self):
        # 2 tracks, 2 detections
        cost = np.array([
            [0.1, 0.9],
            [0.8, 0.2],
        ])
        matches, u_rows, u_cols = linear_assignment(cost, thresh=0.5)
        assert (0, 0) in matches
        assert (1, 1) in matches
        assert len(u_rows) == 0
        assert len(u_cols) == 0

        # Cost too high: gating rejects match
        cost_high = np.array([
            [0.8, 0.9],
            [0.7, 0.9],
        ])
        matches, u_rows, u_cols = linear_assignment(cost_high, thresh=0.5)
        assert len(matches) == 0
        assert len(u_rows) == 2
        assert len(u_cols) == 2


class TestByteTrackBaseline:
    """Test Baseline A tracker: non-recycled IDs, two-stage matching, prediction extrapolation."""

    def test_unique_and_non_recycled_ids(self):
        tracker = ByteTrackBaseline(min_hits=1, max_age_frames=5)

        # Frame 0: 2 detections
        d0_1 = DetectionItem(
            detection_id="f0_d1",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=10, y1=10, x2=30, y2=50),
            confidence=0.9,
        )
        d0_2 = DetectionItem(
            detection_id="f0_d2",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=100, y1=100, x2=130, y2=150),
            confidence=0.85,
        )
        obs_0 = tracker.update([d0_1, d0_2], frame_id=0)
        assert len(obs_0) == 2
        tids_0 = {o.track_id for o in obs_0}
        assert len(tids_0) == 2

        # Frame 1: player 1 stays, player 2 disappears
        d1_1 = DetectionItem(
            detection_id="f1_d1",
            frame_id=1,
            class_name="player",
            bbox=PixelBoundingBox(x1=12, y1=11, x2=32, y2=51),
            confidence=0.9,
        )
        obs_1 = tracker.update([d1_1], frame_id=1)
        matched_obs = [o for o in obs_1 if not o.is_predicted]
        assert len(matched_obs) == 1
        assert matched_obs[0].track_id in tids_0

        # Fast forward past max_age_frames (6 frames without player 2)
        for f in range(2, 8):
            tracker.update([], frame_id=f)

        # Introduce a brand new player
        d_new = DetectionItem(
            detection_id="f8_d1",
            frame_id=8,
            class_name="player",
            bbox=PixelBoundingBox(x1=500, y1=500, x2=530, y2=550),
            confidence=0.95,
        )
        obs_8 = tracker.update([d_new], frame_id=8)
        new_obs = [o for o in obs_8 if not o.is_predicted]
        assert len(new_obs) == 1
        # ID MUST NOT BE RECYCLED from the retired player 2!
        assert new_obs[0].track_id not in tids_0
        assert new_obs[0].track_id > max(tids_0)

    def test_short_gap_predicted_flag(self):
        tracker = ByteTrackBaseline(min_hits=1, max_age_frames=10)

        # Frame 0: detection
        d0 = DetectionItem(
            detection_id="f0_d1",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=50, y1=50, x2=70, y2=100),
            confidence=0.9,
        )
        obs_0 = tracker.update([d0], frame_id=0)
        assert len(obs_0) == 1
        assert obs_0[0].is_predicted is False

        # Frame 1: detector misses player -> Kalman predicts observation
        obs_1 = tracker.update([], frame_id=1)
        assert len(obs_1) == 1
        assert obs_1[0].track_id == obs_0[0].track_id
        assert obs_1[0].is_predicted is True
        assert obs_1[0].detection_id is None

        # Frame 2: detector recovers player -> is_predicted returns to False
        d2 = DetectionItem(
            detection_id="f2_d1",
            frame_id=2,
            class_name="player",
            bbox=PixelBoundingBox(x1=52, y1=51, x2=72, y2=101),
            confidence=0.88,
        )
        obs_2 = tracker.update([d2], frame_id=2)
        assert len(obs_2) == 1
        assert obs_2[0].track_id == obs_0[0].track_id
        assert obs_2[0].is_predicted is False
        assert obs_2[0].detection_id == "f2_d1"


class TestBallTracker:
    """Test dedicated football trajectory association and false positive rejection."""

    def test_ball_velocity_gating_and_false_positive_rejection(self):
        ball_tracker = BallTracker(max_velocity_px=150.0, max_missing_frames=5)

        # Frame 0: genuine ball
        b0 = DetectionItem(
            detection_id="f0_b1",
            frame_id=0,
            class_name="ball",
            bbox=PixelBoundingBox(x1=500, y1=500, x2=515, y2=515),
            confidence=0.8,
        )
        obs_0 = ball_tracker.update([b0], frame_id=0, timestamp_ms=0)
        assert obs_0 is not None
        assert obs_0.track_id == 1
        assert obs_0.is_predicted is False

        # Frame 1: 2 ball detections (1 genuine slightly displaced, 1 false positive far away on boot)
        b1_real = DetectionItem(
            detection_id="f1_b1",
            frame_id=1,
            class_name="ball",
            bbox=PixelBoundingBox(x1=510, y1=508, x2=525, y2=523),
            confidence=0.75,
        )
        b1_fake = DetectionItem(
            detection_id="f1_b2",
            frame_id=1,
            class_name="ball",
            bbox=PixelBoundingBox(x1=900, y1=200, x2=915, y2=215),  # 400px away! Teleportation impossible!
            confidence=0.90,  # even if fake has higher detector confidence
        )
        obs_1 = ball_tracker.update([b1_real, b1_fake], frame_id=1, timestamp_ms=40)
        assert obs_1 is not None
        # Must select the genuine ball consistent with physics, not the teleporting false positive
        assert obs_1.detection_id == "f1_b1"

    def test_ball_short_gap_extrapolation(self):
        ball_tracker = BallTracker(max_missing_frames=5)

        # Initial ball moving right
        b0 = DetectionItem(
            detection_id="f0_b1",
            frame_id=0,
            class_name="ball",
            bbox=PixelBoundingBox(x1=100, y1=200, x2=114, y2=214),
            confidence=0.8,
        )
        ball_tracker.update([b0], frame_id=0, timestamp_ms=0)

        b1 = DetectionItem(
            detection_id="f1_b1",
            frame_id=1,
            class_name="ball",
            bbox=PixelBoundingBox(x1=120, y1=200, x2=134, y2=214),
            confidence=0.8,
        )
        ball_tracker.update([b1], frame_id=1, timestamp_ms=40)

        # Frame 2: Missed detection under motion blur -> Extrapolates along trajectory
        obs_pred = ball_tracker.update([], frame_id=2, timestamp_ms=80)
        assert obs_pred is not None
        assert obs_pred.is_predicted is True
        # Center x should be advanced ~ 127 + 20 ~ 147
        cx = (obs_pred.bbox.x1 + obs_pred.bbox.x2) / 2.0
        assert cx > 130.0


class TestReIDTrackerAppearanceGating:
    """Test Baseline B StrongSORT tracker appearance distance gating."""

    def test_appearance_gating_prevents_id_swap_in_crossing_players(self):
        tracker = StrongSORTReIDBaseline(
            match_thresh=0.7,
            max_appearance_dist=0.35,
            lambda_appearance=0.7,
            min_hits=1,
        )

        # Simulate two players: Player A (Home kit, emb=[1, 0, 0...]), Player B (Away kit, emb=[0, 1, 0...])
        emb_a = np.zeros(576, dtype=np.float32)
        emb_a[0] = 1.0

        emb_b = np.zeros(576, dtype=np.float32)
        emb_b[1] = 1.0

        tracker.set_embeddings({
            "f0_dA": emb_a,
            "f0_dB": emb_b,
            "f1_dA": emb_a,
            "f1_dB": emb_b,
        })

        # Frame 0: Player A at x=100, Player B at x=110 (approaching each other)
        dA_0 = DetectionItem(
            detection_id="f0_dA",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=100, y1=100, x2=130, y2=180),
            confidence=0.9,
        )
        dB_0 = DetectionItem(
            detection_id="f0_dB",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=110, y1=100, x2=140, y2=180),
            confidence=0.9,
        )
        obs_0 = tracker.update([dA_0, dB_0], frame_id=0)
        id_A = next(o.track_id for o in obs_0 if o.detection_id == "f0_dA")
        id_B = next(o.track_id for o in obs_0 if o.detection_id == "f0_dB")
        assert id_A != id_B

        # Frame 1: Boxes cross and overlap heavily (high IoU between both positions)
        # Even with high IoU, appearance distance forbids matching A to B!
        dA_1 = DetectionItem(
            detection_id="f1_dA",
            frame_id=1,
            class_name="player",
            bbox=PixelBoundingBox(x1=108, y1=100, x2=138, y2=180),
            confidence=0.9,
        )
        dB_1 = DetectionItem(
            detection_id="f1_dB",
            frame_id=1,
            class_name="player",
            bbox=PixelBoundingBox(x1=102, y1=100, x2=132, y2=180),
            confidence=0.9,
        )
        obs_1 = tracker.update([dA_1, dB_1], frame_id=1)
        curr_id_A = next(o.track_id for o in obs_1 if o.detection_id == "f1_dA")
        curr_id_B = next(o.track_id for o in obs_1 if o.detection_id == "f1_dB")

        # Identity MUST be preserved through the cross!
        assert curr_id_A == id_A
        assert curr_id_B == id_B


class TestArtifactRoundTripAndOrdering:
    """Test tracks.jsonl, tracklets.json persistence and chronological frame representation."""

    def test_tracks_jsonl_empty_frame_preservation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            jsonl_path = Path(tmp_dir) / "tracks.jsonl"
            records = [
                {
                    "frame_id": 0,
                    "timestamp_ms": 0,
                    "image_width": 1920,
                    "image_height": 1080,
                    "tracks": [
                        {
                            "frame_id": 0,
                            "timestamp_ms": 0,
                            "track_id": 1,
                            "detection_id": "f0_d1",
                            "class_name": "ball",
                            "bbox": {"x1": 50, "y1": 50, "x2": 60, "y2": 60},
                            "confidence": 0.8,
                            "is_predicted": False,
                            "backend": "test",
                            "role": "unknown",
                            "metadata": {},
                        }
                    ],
                },
                {
                    "frame_id": 1,
                    "timestamp_ms": 40,
                    "image_width": 1920,
                    "image_height": 1080,
                    "tracks": [],  # Empty frame MUST be preserved!
                },
            ]
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")

            # Parse back
            lines = [json.loads(line) for line in open(jsonl_path, "r", encoding="utf-8")]
            assert len(lines) == 2
            assert lines[0]["frame_id"] == 0
            assert len(lines[0]["tracks"]) == 1
            assert lines[1]["frame_id"] == 1
            assert len(lines[1]["tracks"]) == 0

    def test_tracker_reset_clears_active_pools(self):
        tracker = ByteTrackBaseline(min_hits=1)
        d = DetectionItem(
            detection_id="f0_d1",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=10, y1=10, x2=20, y2=20),
            confidence=0.9,
        )
        tracker.update([d], frame_id=0)
        assert len(tracker.tracked_stracks) == 1

        tracker.reset()
        assert len(tracker.tracked_stracks) == 0
        assert len(tracker.lost_stracks) == 0
        assert tracker.frame_id == 0

    def test_chronological_observation_sorting(self):
        tracker = ByteTrackBaseline(min_hits=1)
        dets = [
            DetectionItem(
                detection_id="f0_d2",
                frame_id=0,
                class_name="player",
                bbox=PixelBoundingBox(x1=100, y1=100, x2=150, y2=150),
                confidence=0.9,
            ),
            DetectionItem(
                detection_id="f0_d1",
                frame_id=0,
                class_name="player",
                bbox=PixelBoundingBox(x1=10, y1=10, x2=50, y2=50),
                confidence=0.95,
            ),
        ]
        obs = tracker.update(dets, frame_id=0)
        # Observations should be ordered deterministically by track_id
        tids = [o.track_id for o in obs]
        assert tids == sorted(tids)


@pytest.mark.tracking_integration
class TestTrackingIntegration:
    """Optional integration tests requiring external tracking environment and weights."""

    def test_reid_weights_exist(self):
        weights_path = Path("models/tracking/reid_mobilenet_v3_small.pth")
        assert weights_path.exists()
        assert weights_path.stat().st_size > 9 * 1024 * 1024


class TestValidationIntegrityAndSemantics:
    """Validation integrity tests verifying metric separation, prediction flags, and honesty constraints."""

    def test_raw_ball_coverage_not_inferred_from_predicted_track_coverage(self):
        """Verify raw ball detection coverage cannot be equated to predicted/tracked coverage."""
        from replay.tracking.runner import TrackingSequenceRunner
        total_frames = 10
        # 8 frames observed, 2 frames predicted
        tracks_by_frame = {}
        for f in range(total_frames):
            is_pred = (f in (4, 5))
            obs = TrackObservation(
                frame_id=f,
                timestamp_ms=f * 40,
                track_id=1,
                detection_id=f"f{f}_d0" if not is_pred else None,
                class_name="ball",
                bbox=PixelBoundingBox(x1=100.0, y1=100.0, x2=110.0, y2=110.0),
                confidence=0.8 if not is_pred else 0.4,
                is_predicted=is_pred,
            )
            tracks_by_frame[f] = [obs]

        tracklet = Tracklet(
            track_id=1,
            class_name="ball",
            start_frame=0,
            end_frame=9,
            start_timestamp_ms=0,
            end_timestamp_ms=360,
            observation_count=10,
            detected_observation_count=8,
            predicted_observation_count=2,
            max_gap_frames=0,
            mean_confidence=0.72,
            status="finished",
        )

        metrics = TrackingSequenceRunner.compute_descriptive_metrics(
            canonical_tracklets=[tracklet],
            tracks_by_frame=tracks_by_frame,
            total_frames=total_frames,
            fps=25.0,
            reid_time_s=0.01,
            track_time_s=0.01,
        )

        assert metrics["raw_ball_observed_frames"] == 8
        assert metrics["raw_ball_observation_coverage"] == 0.8
        assert metrics["tracked_ball_frames"] == 10
        assert metrics["tracked_ball_coverage"] == 1.0
        assert metrics["predicted_ball_frames"] == 2
        assert metrics["predicted_ball_ratio"] == 0.2
        assert metrics["raw_ball_observation_coverage"] != metrics["tracked_ball_coverage"]

    def test_predicted_ball_observations_flagged(self):
        """Verify that extrapolated ball observations strictly carry is_predicted=True."""
        bt = BallTracker()
        det = DetectionItem(
            detection_id="f0_b",
            frame_id=0,
            class_name="ball",
            bbox=PixelBoundingBox(x1=500.0, y1=500.0, x2=515.0, y2=515.0),
            confidence=0.9,
        )
        obs0 = bt.update([det], frame_id=0, timestamp_ms=0)
        assert obs0 is not None
        assert obs0.is_predicted is False
        assert obs0.detection_id == "f0_b"

        # Frame 1: missing detection
        obs1 = bt.update([], frame_id=1, timestamp_ms=40)
        assert obs1 is not None
        assert obs1.is_predicted is True
        assert obs1.detection_id is None

    def test_longest_raw_ball_detection_gap_computed_correctly(self):
        """Verify computation of longest raw detection gap."""
        from replay.tracking.runner import TrackingSequenceRunner
        total_frames = 10
        # Detections on frames 0, 1, 5, 9 -> missing runs: [2, 3, 4] (len 3), [6, 7, 8] (len 3)
        tracks_by_frame = {}
        for f in range(total_frames):
            is_pred = f not in (0, 1, 5, 9)
            obs = TrackObservation(
                frame_id=f,
                timestamp_ms=f * 40,
                track_id=1,
                detection_id=f"f{f}_d0" if not is_pred else None,
                class_name="ball",
                bbox=PixelBoundingBox(x1=100.0, y1=100.0, x2=110.0, y2=110.0),
                confidence=0.8 if not is_pred else 0.4,
                is_predicted=is_pred,
            )
            tracks_by_frame[f] = [obs]

        tracklet = Tracklet(
            track_id=1,
            class_name="ball",
            start_frame=0,
            end_frame=9,
            start_timestamp_ms=0,
            end_timestamp_ms=360,
            observation_count=10,
            detected_observation_count=4,
            predicted_observation_count=6,
            max_gap_frames=0,
            mean_confidence=0.6,
            status="finished",
        )

        metrics = TrackingSequenceRunner.compute_descriptive_metrics(
            canonical_tracklets=[tracklet],
            tracks_by_frame=tracks_by_frame,
            total_frames=total_frames,
            fps=25.0,
            reid_time_s=0.01,
            track_time_s=0.01,
        )

        assert metrics["longest_raw_ball_detection_gap_frames"] == 3
        assert metrics["longest_predicted_only_run_frames"] == 3
        assert metrics["ball_reacquisition_count"] == 2  # reacquired at frame 5 and frame 9

    def test_environment_reporting_does_not_claim_physical_isolation_for_junction(self):
        """Verify environment disclosure specifies shared/junction environment."""
        manifest_path = Path("outputs/validation/stage_04/validation.json")
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            env = data.get("environment", {})
            iso_desc = env.get("isolation_type", "")
            # Must state shared or junction, not claim physical isolation
            assert "junction" in iso_desc.lower() or "shared" in iso_desc.lower()
            assert "physically isolated" not in iso_desc.lower() or "not physical" in iso_desc.lower()

    def test_generic_appearance_model_not_labeled_as_specialized_football_reid(self):
        """Verify general-purpose feature extractor is not labeled as specialized football ReID."""
        from replay.tracking.reid_tracker import StrongSORTReIDBaseline
        tracker = StrongSORTReIDBaseline()
        doc = tracker.__doc__ or ""
        # Must clearly state general-purpose / NOT specialized football ReID
        assert "NOT domain-specific football person re-identification" in doc
        assert "MobileNet-V3 Small" in doc


class TestBaselineCIdentityTracking:
    """Automated unit tests for Baseline C: Identity-Aware Tracker with OSNet, kit consistency, and pitch motion gating."""

    def test_kit_descriptor_stability(self):
        """Verify torso color histogram descriptor is stable under slight perturbations."""
        from replay.tracking.kit_descriptor import KitDescriptorExtractor, bhattacharyya_distance
        extractor = KitDescriptorExtractor()

        # Synthetic green player crop (H=100, W=50)
        img = np.zeros((100, 50, 3), dtype=np.uint8)
        img[:, :] = [30, 200, 40]  # Green kit
        desc1 = extractor.extract_descriptor(img)

        # Slight brightness / contrast shift
        img2 = np.clip(img.astype(np.int32) + 15, 0, 255).astype(np.uint8)
        desc2 = extractor.extract_descriptor(img2)

        dist = bhattacharyya_distance(desc1, desc2)
        assert dist < 0.20, f"Kit descriptor should be stable under minor lighting change, got dist {dist}"

    def test_large_kit_color_mismatch_rejection(self):
        """Verify green vs white kit crops have large Bhattacharyya distance and are rejected by hard gating."""
        from replay.tracking.kit_descriptor import KitDescriptorExtractor, bhattacharyya_distance
        extractor = KitDescriptorExtractor()

        # Green kit
        green_crop = np.zeros((100, 50, 3), dtype=np.uint8)
        green_crop[:, :] = [20, 220, 30]
        desc_green = extractor.extract_descriptor(green_crop)

        # White kit
        white_crop = np.zeros((100, 50, 3), dtype=np.uint8)
        white_crop[:, :] = [235, 235, 235]
        desc_white = extractor.extract_descriptor(white_crop)

        dist = bhattacharyya_distance(desc_green, desc_white)
        assert dist > 0.40, f"Green and white kits must exceed rejection threshold 0.40, got {dist}"

        # Test rejection in IdentityAwareTracker
        from replay.tracking.identity_tracker import IdentityAwareTracker
        tracker = IdentityAwareTracker(max_kit_dist=0.40)
        # Det 1 at frame 0 (green)
        det_green = DetectionItem(
            detection_id="det_green_0",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=100, y1=100, x2=140, y2=200),
            confidence=0.90,
        )
        tracker.set_embeddings(
            embeddings_dict={"det_green_0": np.ones(512, dtype=np.float32) / np.sqrt(512)},
            kit_descriptors_dict={"det_green_0": desc_green},
        )
        obs_0 = tracker.update([det_green], frame_id=0)
        assert len(obs_0) == 1
        t_id = obs_0[0].track_id

        # Frame 1: Candidate at the EXACT same location but with WHITE kit
        det_white = DetectionItem(
            detection_id="det_white_1",
            frame_id=1,
            class_name="player",
            bbox=PixelBoundingBox(x1=100, y1=100, x2=140, y2=200),
            confidence=0.90,
        )
        tracker.set_embeddings(
            embeddings_dict={"det_white_1": np.ones(512, dtype=np.float32) / np.sqrt(512)},
            kit_descriptors_dict={"det_white_1": desc_white},
        )
        obs_1 = tracker.update([det_white], frame_id=1)
        # Association must be REJECTED: track t_id must NOT be assigned to det_white_1
        matched_obs = [o for o in obs_1 if o.detection_id == "det_white_1"]
        assert len(matched_obs) == 1
        assert matched_obs[0].track_id != t_id, f"Track {t_id} must NOT switch to opposite kit color!"

    def test_pitch_coordinate_motion_gating(self):
        """Verify physically impossible pitch displacement (> 2.0 m/frame) is rejected."""
        from replay.tracking.pitch_gating import PitchMotionGater
        gater = PitchMotionGater(max_jump_meters_per_frame=2.0)

        # 0.5m displacement (possible)
        p1 = (10.0, 15.0)
        p2 = (10.3, 15.4)  # ~0.5m
        assert gater.is_displacement_physically_possible(p1, p2, frame_gap=1) is True

        # 25m displacement in 1 frame (impossible)
        p3 = (35.0, 15.0)
        assert gater.is_displacement_physically_possible(p1, p3, frame_gap=1) is False

    def test_fallback_when_calibration_unavailable(self):
        """Verify PitchMotionGater and IdentityAwareTracker fallback gracefully when calibration file is missing."""
        from replay.tracking.pitch_gating import PitchMotionGater
        from replay.tracking.identity_tracker import IdentityAwareTracker
        gater = PitchMotionGater(calibration_json_path="nonexistent_calib.json")
        assert len(gater.homographies_by_frame) == 0

        # Project returns None gracefully
        res = gater.project_bottom_center_to_pitch(PixelBoundingBox(x1=10, y1=10, x2=50, y2=100), frame_id=0)
        assert res is None

        # Fallback to True
        assert gater.is_displacement_physically_possible(None, (10.0, 10.0)) is True

        tracker = IdentityAwareTracker(calibration_path="nonexistent_calib.json")
        det = DetectionItem(
            detection_id="d0",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=10, y1=10, x2=50, y2=100),
            confidence=0.9,
        )
        obs = tracker.update([det], frame_id=0)
        assert len(obs) == 1

    def test_specialized_reid_adapter_conversion(self):
        """Verify specialized ReID weights and OSNet architecture metadata."""
        weights_file = Path("models/tracking/osnet_x0_25_msmt17.pth")
        assert weights_file.exists(), f"OSNet weights must exist at {weights_file}"
        assert weights_file.stat().st_size > 8_000_000, "OSNet weights file should be ~8.9 MB"

        track_py = Path("external/replay-track/Scripts/python.exe")
        if track_py.exists():
            import subprocess
            cmd = [
                str(track_py),
                "-c",
                "import sys; sys.path.insert(0, 'external'); import torch; from osnet import osnet_x0_25; "
                "m = osnet_x0_25(num_classes=1000, pretrained=False); m.eval(); "
                "x = torch.randn(2, 3, 256, 128); out = m(x); assert out.shape == (2, 512)",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"OSNet inference check failed: {res.stderr}"

    def test_camera_pan_association_handling(self):
        """Verify camera pan does not cause track teleportation or improper cross-merges."""
        from replay.tracking.identity_tracker import IdentityAwareTracker
        from replay.tracking.kit_descriptor import KitDescriptorExtractor
        extractor = KitDescriptorExtractor()

        tracker = IdentityAwareTracker(max_pitch_jump_m=2.0)
        crop = np.zeros((100, 50, 3), dtype=np.uint8)
        crop[:, :] = [180, 50, 50]
        desc = extractor.extract_descriptor(crop)

        # Player A at x=100 at frame 0
        detA0 = DetectionItem(
            detection_id="det_a_0",
            frame_id=0,
            class_name="player",
            bbox=PixelBoundingBox(x1=100, y1=100, x2=140, y2=200),
            confidence=0.90,
        )
        tracker.set_embeddings(
            embeddings_dict={"det_a_0": np.ones(512, dtype=np.float32) / np.sqrt(512)},
            kit_descriptors_dict={"det_a_0": desc},
        )
        obs_0 = tracker.update([detA0], frame_id=0)
        tid_a = obs_0[0].track_id

        # Strong pan at frame 1: camera moves 600px
        # Instead of matching Player A to a completely different player B at x=100,
        # detection at x=100 has completely different appearance/pitch
        crop_b = np.zeros((100, 50, 3), dtype=np.uint8)
        crop_b[:, :] = [50, 200, 50]
        desc_b = extractor.extract_descriptor(crop_b)

        detB1 = DetectionItem(
            detection_id="det_b_1",
            frame_id=1,
            class_name="player",
            bbox=PixelBoundingBox(x1=100, y1=100, x2=140, y2=200),
            confidence=0.90,
        )
        tracker.set_embeddings(
            embeddings_dict={"det_b_1": -np.ones(512, dtype=np.float32) / np.sqrt(512)},
            kit_descriptors_dict={"det_b_1": desc_b},
        )
        obs_1 = tracker.update([detB1], frame_id=1)
        obs_b = [o for o in obs_1 if o.detection_id == "det_b_1"][0]
        assert obs_b.track_id != tid_a, f"Camera pan must not cause track {tid_a} to latch onto different player"

    def test_t004_t005_synthetic_swap_prevention(self):
        """Simulate T004 (white kit) and candidate detection (green kit) across a large jump at frame 706."""
        from replay.tracking.identity_tracker import IdentityAwareTracker
        from replay.tracking.kit_descriptor import KitDescriptorExtractor
        extractor = KitDescriptorExtractor()

        tracker = IdentityAwareTracker(max_kit_dist=0.40, max_pitch_jump_m=2.5)

        # White kit crop for T004
        white_crop = np.zeros((100, 50, 3), dtype=np.uint8)
        white_crop[:, :] = [240, 240, 240]
        desc_white = extractor.extract_descriptor(white_crop)

        # Green kit crop for candidate detection
        green_crop = np.zeros((100, 50, 3), dtype=np.uint8)
        green_crop[:, :] = [30, 220, 40]
        desc_green = extractor.extract_descriptor(green_crop)

        # Initialize T004 at frame 705
        det_705 = DetectionItem(
            detection_id="t4_f705",
            frame_id=705,
            class_name="player",
            bbox=PixelBoundingBox(x1=200.0, y1=400.0, x2=240.0, y2=520.0),
            confidence=0.92,
        )
        tracker.set_embeddings(
            embeddings_dict={"t4_f705": np.ones(512, dtype=np.float32) / np.sqrt(512)},
            kit_descriptors_dict={"t4_f705": desc_white},
        )
        obs_705 = tracker.update([det_705], frame_id=705)
        t4_id = obs_705[0].track_id

        # At frame 706, a green detection appears 729 pixels away
        det_706 = DetectionItem(
            detection_id="cand_f706",
            frame_id=706,
            class_name="player",
            bbox=PixelBoundingBox(x1=930.0, y1=400.0, x2=970.0, y2=520.0),
            confidence=0.88,
        )
        tracker.set_embeddings(
            embeddings_dict={"cand_f706": -np.ones(512, dtype=np.float32) / np.sqrt(512)},
            kit_descriptors_dict={"cand_f706": desc_green},
        )
        obs_706 = tracker.update([det_706], frame_id=706)

        cand_obs = [o for o in obs_706 if o.detection_id == "cand_f706"]
        assert len(cand_obs) == 1
        assert cand_obs[0].track_id != t4_id, f"Track {t4_id} must NOT merge with candidate of opposite kit color across 729px jump!"


class TestEnhancedBallTracker:
    """Automated unit tests for EnhancedBallTracker multi-stage kinematic filtering."""

    def test_static_penalty_spot_rejection(self):
        from replay.tracking.enhanced_ball_tracker import EnhancedBallTracker
        tracker = EnhancedBallTracker(fps=25.0)

        # Homography: identity mapping for simplicity
        h_ident = np.eye(3, dtype=np.float64)
        h_map = {f: h_ident for f in range(10)}

        # Detections: isolated spot on left penalty spot (-41.5, 0.0)
        dets_by_fid = {
            f: [{"detection_id": f"f{f}_pen", "bbox": {"x1": -42.0, "y1": -0.5, "x2": -41.0, "y2": 0.5}, "confidence": 0.85}]
            for f in range(10)
        }
        res = tracker.track_sequence(10, dets_by_fid, h_map)
        # Static penalty spot must NOT be initialized into a ball track
        assert len(res) == 0

    def test_motion_blur_gap_interpolation(self):
        from replay.tracking.enhanced_ball_tracker import EnhancedBallTracker
        tracker = EnhancedBallTracker(fps=25.0, max_gap_frames=6)
        h_ident = np.eye(3, dtype=np.float64)
        h_map = {f: h_ident for f in range(10)}

        # Ball moving from (10, 10) to (18, 10) with gap at frames 3, 4, 5
        dets_by_fid = {
            0: [{"detection_id": "d0", "bbox": {"x1": 5.0, "y1": 5.0, "x2": 15.0, "y2": 15.0}, "confidence": 0.9}],
            1: [{"detection_id": "d1", "bbox": {"x1": 6.0, "y1": 5.0, "x2": 16.0, "y2": 15.0}, "confidence": 0.9}],
            2: [{"detection_id": "d2", "bbox": {"x1": 7.0, "y1": 5.0, "x2": 17.0, "y2": 15.0}, "confidence": 0.9}],
            # Gap at 3, 4, 5
            6: [{"detection_id": "d6", "bbox": {"x1": 11.0, "y1": 5.0, "x2": 21.0, "y2": 15.0}, "confidence": 0.9}],
            7: [{"detection_id": "d7", "bbox": {"x1": 12.0, "y1": 5.0, "x2": 22.0, "y2": 15.0}, "confidence": 0.9}],
        }
        res = tracker.track_sequence(8, dets_by_fid, h_map)
        # Gaps at 3, 4, 5 must be interpolated smoothly
        assert 3 in res
        assert 4 in res
        assert 5 in res
        assert res[3]["is_predicted"] is True
        assert res[4]["is_predicted"] is True
        assert res[5]["is_predicted"] is True
        # Coordinates must be intermediate
        assert 11.0 < res[3]["image_center"][0] < res[5]["image_center"][0] < 17.0

    def test_rebound_outlier_despiking(self):
        from replay.tracking.enhanced_ball_tracker import EnhancedBallTracker
        tracker = EnhancedBallTracker(fps=25.0)
        h_ident = np.eye(3, dtype=np.float64)
        h_map = {f: h_ident for f in range(6)}

        # Ball moving along x=10..15, with a sudden single-frame 25px jump at frame 3
        dets_by_fid = {
            0: [{"detection_id": "d0", "bbox": {"x1": 5.0, "y1": 5.0, "x2": 15.0, "y2": 15.0}, "confidence": 0.9}],
            1: [{"detection_id": "d1", "bbox": {"x1": 6.0, "y1": 5.0, "x2": 16.0, "y2": 15.0}, "confidence": 0.9}],
            2: [{"detection_id": "d2", "bbox": {"x1": 7.0, "y1": 5.0, "x2": 17.0, "y2": 15.0}, "confidence": 0.9}],
            3: [{"detection_id": "d3_spike", "bbox": {"x1": 30.0, "y1": 5.0, "x2": 40.0, "y2": 15.0}, "confidence": 0.9}],
            4: [{"detection_id": "d4", "bbox": {"x1": 9.0, "y1": 5.0, "x2": 19.0, "y2": 15.0}, "confidence": 0.9}],
            5: [{"detection_id": "d5", "bbox": {"x1": 10.0, "y1": 5.0, "x2": 20.0, "y2": 15.0}, "confidence": 0.9}],
        }
        res = tracker.track_sequence(6, dets_by_fid, h_map)
        # Frame 3 spike should either be rejected or despiked to intermediate position
        if 3 in res:
            assert res[3]["image_center"][0] < 20.0, "Spike must be despiked"



