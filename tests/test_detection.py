"""Unit tests for Stage 3 Detection: schemas, coordinate restoration, NMS, and JSONL round-trip."""

from __future__ import annotations
import json
import tempfile
from pathlib import Path
import numpy as np
import pytest

from replay.detection.yolo_detector import (
    FootballYOLODetector,
    apply_nms,
    canonical_class_name,
    make_frame_local_id,
    parse_detections_jsonl,
    restore_coordinates,
)
from replay.schemas.common import BoundingBox, PixelBoundingBox
from replay.schemas.perception import DetectionItem


class TestDetectionSchemas:
    """Test DetectionItem and PixelBoundingBox serialization, contracts, and validation."""

    def test_pixel_bounding_box_valid(self):
        box = PixelBoundingBox(x1=100.0, y1=200.0, x2=300.0, y2=450.0)
        assert box.x1 == 100.0
        assert box.width == 200.0
        assert box.height == 250.0
        assert box.center == (200.0, 325.0)
        assert box.to_xyxy() == [100.0, 200.0, 300.0, 450.0]

    def test_pixel_bounding_box_invalid_coords(self):
        # x2 must be > x1
        with pytest.raises(ValueError):
            PixelBoundingBox(x1=300.0, y1=100.0, x2=200.0, y2=400.0)

        # y2 must be > y1
        with pytest.raises(ValueError):
            PixelBoundingBox(x1=100.0, y1=500.0, x2=200.0, y2=200.0)

        # negative coords not allowed
        with pytest.raises(ValueError):
            PixelBoundingBox(x1=-10.0, y1=0.0, x2=100.0, y2=100.0)

    def test_pixel_bounding_box_boundary_check(self):
        box = PixelBoundingBox(x1=100.0, y1=200.0, x2=1920.0, y2=1080.0)
        assert box.is_within_bounds(1920, 1080) is True

        out_of_bounds = PixelBoundingBox(x1=100.0, y1=200.0, x2=1950.0, y2=1080.0)
        assert out_of_bounds.is_within_bounds(1920, 1080) is False

    def test_detection_item_serialization(self):
        box = PixelBoundingBox(x1=500.0, y1=300.0, x2=550.0, y2=450.0)
        det = DetectionItem(
            detection_id="f00100_d01",
            frame_id=100,
            timestamp_ms=4000,
            class_name="player",
            role_hint="player",
            bbox=box,
            confidence=0.88,
            backend="FootballYOLODetector",
            metadata={"inside_pitch_hint": True},
        )

        d_dict = det.model_dump()
        assert d_dict["detection_id"] == "f00100_d01"
        assert d_dict["frame_id"] == 100
        assert d_dict["class_name"] == "player"
        assert d_dict["confidence"] == 0.88
        assert d_dict["bbox"]["x1"] == 500.0

        # Round-trip through pydantic
        reconstructed = DetectionItem(**d_dict)
        assert reconstructed.detection_id == det.detection_id
        assert reconstructed.bbox.to_xyxy() == det.bbox.to_xyxy()
        assert reconstructed.confidence == det.confidence

    def test_confidence_validation(self):
        box = PixelBoundingBox(x1=10.0, y1=10.0, x2=50.0, y2=50.0)

        # Confidence > 1.0 must fail
        with pytest.raises(ValueError):
            DetectionItem(
                detection_id="f0_d0",
                class_name="ball",
                bbox=box,
                confidence=1.25,
            )

        # Confidence < 0.0 must fail
        with pytest.raises(ValueError):
            DetectionItem(
                detection_id="f0_d0",
                class_name="ball",
                bbox=box,
                confidence=-0.1,
            )

    def test_frame_local_id_generation(self):
        id_1 = make_frame_local_id(frame_id=250, det_index=1)
        id_2 = make_frame_local_id(frame_id=250, det_index=2)
        id_3 = make_frame_local_id(frame_id=251, det_index=1)

        assert id_1 == "f000250_d01"
        assert id_2 == "f000250_d02"
        assert id_3 == "f000251_d01"
        # Must not look like persistent track IDs (e.g. "track_17" or "Player 1")
        assert "track" not in id_1.lower()
        assert "player" not in id_1.lower()


class TestCoordinateRestoration:
    """Test restoration of bounding boxes from inference space to original source pixels."""

    def test_restore_coordinates_letterbox(self):
        # Original: 1920x1080. Letterboxed to 1280x1280.
        # Scale = 1280 / 1920 = 0.666667
        # Resized H = 1080 * 0.666667 = 720.
        # Pad Y = (1280 - 720) / 2 = 280. Pad X = 0.
        # Suppose a box in 1280x1280 space is at [0, 280, 1280, 1000]
        # Restored to 1920x1080: [0, 0, 1920, 1080]
        restored = restore_coordinates(
            x1=0.0,
            y1=280.0,
            x2=1280.0,
            y2=1000.0,
            inference_w=1280,
            inference_h=1280,
            orig_w=1920,
            orig_h=1080,
        )
        assert pytest.approx(restored[0], abs=1.0) == 0.0
        assert pytest.approx(restored[1], abs=1.0) == 0.0
        assert pytest.approx(restored[2], abs=1.0) == 1920.0
        assert pytest.approx(restored[3], abs=1.0) == 1080.0

    def test_restore_coordinates_preserves_clipping(self):
        # Ensure clipping to original bounds
        restored = restore_coordinates(
            x1=-50.0,
            y1=-50.0,
            x2=2000.0,
            y2=2000.0,
            inference_w=1280,
            inference_h=1280,
            orig_w=1920,
            orig_h=1080,
        )
        assert restored[0] >= 0.0
        assert restored[1] >= 0.0
        assert restored[2] <= 1920.0
        assert restored[3] <= 1080.0


class TestClassMapping:
    """Test canonical class taxonomy mappings."""

    def test_canonical_classes(self):
        assert canonical_class_name("ball") == "ball"
        assert canonical_class_name("player") == "player"
        assert canonical_class_name("goalkeeper") == "goalkeeper"
        assert canonical_class_name("referee") == "referee"
        assert canonical_class_name("person") == "sports_person"
        assert canonical_class_name("unknown_object") == "unknown"


class TestNMS:
    """Test Non-Maximum Suppression logic."""

    def test_nms_removes_duplicate(self):
        # Two almost identical boxes
        boxes = [
            [100.0, 100.0, 200.0, 300.0],
            [102.0, 101.0, 201.0, 302.0],
        ]
        scores = [0.90, 0.85]
        keep = apply_nms(boxes, scores, iou_threshold=0.5)
        assert keep == [0]

    def test_nms_keeps_distinct_players_in_crowd(self):
        # Two players close together (e.g. tackle, IoU ~ 0.25)
        boxes = [
            [100.0, 100.0, 150.0, 250.0],
            [130.0, 100.0, 180.0, 250.0],
        ]
        scores = [0.92, 0.88]
        keep = apply_nms(boxes, scores, iou_threshold=0.6)
        assert len(keep) == 2
        assert 0 in keep and 1 in keep


class TestJSONLArtifactRoundTrip:
    """Test JSONL persistence, empty frame preservation, and parsing."""

    def test_empty_frame_preservation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            jsonl_file = Path(tmp_dir) / "detections.jsonl"

            # Create 3 frames: frame 0 has 1 det, frame 1 has 0 dets, frame 2 has 1 det
            records = [
                {
                    "frame_id": 0,
                    "timestamp_ms": 0,
                    "image_width": 1920,
                    "image_height": 1080,
                    "detections": [
                        {
                            "detection_id": "f000000_d01",
                            "frame_id": 0,
                            "timestamp_ms": 0,
                            "class_name": "ball",
                            "bbox": {"x1": 50.0, "y1": 50.0, "x2": 60.0, "y2": 60.0},
                            "confidence": 0.85,
                            "backend": "test",
                            "metadata": {},
                        }
                    ],
                },
                {
                    "frame_id": 1,
                    "timestamp_ms": 40,
                    "image_width": 1920,
                    "image_height": 1080,
                    "detections": [],  # MUST NOT BE OMITTED
                },
                {
                    "frame_id": 2,
                    "timestamp_ms": 80,
                    "image_width": 1920,
                    "image_height": 1080,
                    "detections": [
                        {
                            "detection_id": "f000002_d01",
                            "frame_id": 2,
                            "timestamp_ms": 80,
                            "class_name": "player",
                            "bbox": {"x1": 200.0, "y1": 300.0, "x2": 250.0, "y2": 450.0},
                            "confidence": 0.92,
                            "backend": "test",
                            "metadata": {},
                        }
                    ],
                },
            ]

            with open(jsonl_file, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")

            # Parse back
            parsed = parse_detections_jsonl(jsonl_file)
            assert len(parsed) == 3
            assert 0 in parsed and len(parsed[0]) == 1
            assert 1 in parsed and len(parsed[1]) == 0  # Empty frame preserved!
            assert 2 in parsed and len(parsed[2]) == 1
            assert parsed[0][0].class_name == "ball"
            assert parsed[2][0].class_name == "player"


class TestDescriptiveMetricsComputation:
    """Test non-ground-truth sanity metrics computation."""

    def test_metrics_computation(self):
        from replay.detection.runner import DetectionRunner

        # Simulate 10 frames
        dets_by_frame = {}
        for f_id in range(10):
            dets = []
            # 2 players in every frame
            dets.append(
                DetectionItem(
                    detection_id=f"f{f_id}_d1",
                    frame_id=f_id,
                    timestamp_ms=f_id * 40,
                    class_name="player",
                    bbox=PixelBoundingBox(x1=10, y1=10, x2=20, y2=20),
                    confidence=0.90,
                )
            )
            dets.append(
                DetectionItem(
                    detection_id=f"f{f_id}_d2",
                    frame_id=f_id,
                    timestamp_ms=f_id * 40,
                    class_name="player",
                    bbox=PixelBoundingBox(x1=30, y1=30, x2=40, y2=40),
                    confidence=0.85,
                )
            )
            # Ball present in 6 out of 10 frames
            if f_id < 6:
                dets.append(
                    DetectionItem(
                        detection_id=f"f{f_id}_d3",
                        frame_id=f_id,
                        timestamp_ms=f_id * 40,
                        class_name="ball",
                        bbox=PixelBoundingBox(x1=50, y1=50, x2=55, y2=55),
                        confidence=0.75,
                    )
                )
            dets_by_frame[f_id] = dets

        metrics = DetectionRunner.compute_descriptive_metrics(dets_by_frame, total_frames=10, total_runtime_s=1.0)
        assert metrics["total_frames"] == 10
        assert metrics["frames_with_person_detection"] == 10
        assert metrics["person_detection_frame_coverage"] == 1.0
        assert metrics["frames_with_ball_detection"] == 6
        assert metrics["ball_detection_frame_coverage"] == 0.6
        assert metrics["median_person_count_per_frame"] == 2.0
        assert metrics["total_detections_by_class"]["player"] == 20
        assert metrics["total_detections_by_class"]["ball"] == 6


@pytest.mark.detection_integration
class TestDetectionWorkerIntegration:
    """Optional integration tests requiring the external/replay-det environment."""

    def test_worker_availability(self):
        detector = FootballYOLODetector()
        avail = detector.check_worker_available()
        # In environment with replay-det and weights, available is True
        assert "backend" in avail
        assert avail["model_architecture"] == "Ultralytics YOLO11m"
