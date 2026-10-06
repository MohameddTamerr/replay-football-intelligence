"""Comprehensive unit and integration tests for Stage 5 Team Affiliation & Jersey Recognition."""

import json
import os
from pathlib import Path
import cv2
import numpy as np
import pytest

from replay.schemas.identity import (
    AlternativeJerseyCandidate,
    JerseyEvidenceItem,
    JerseyRecognition,
    TeamAffiliation,
    TrackAttributes,
)
from replay.identity.team_classifier import TeamClassifier, TorsoKitFeatureExtractor
from replay.identity.jersey_recognizer import (
    JerseyCropQualityEvaluator,
    JerseyDigitNormalizer,
    JerseyTrackletAggregator,
)


class TestTeamAffiliation:
    """Tests for track-level team clustering, referee isolation, and goalkeeper handling."""

    def test_torso_kit_feature_extractor_grass_masking(self):
        """Verify grass background exclusion from torso descriptor."""
        extractor = TorsoKitFeatureExtractor()
        
        # Pure green patch (grass)
        grass_crop = np.zeros((100, 60, 3), dtype=np.uint8)
        grass_crop[:, :] = (35, 140, 45)  # BGR green
        desc_grass, qual_grass = extractor.extract_descriptor(grass_crop)
        assert len(desc_grass) == 32
        assert float(np.sum(desc_grass)) == pytest.approx(1.0, abs=1e-4)

        # White kit crop
        white_crop = np.ones((100, 60, 3), dtype=np.uint8) * 240
        desc_white, qual_white = extractor.extract_descriptor(white_crop)
        assert len(desc_white) == 32
        assert float(np.sum(desc_white)) == pytest.approx(1.0, abs=1e-4)
        assert qual_white > 0.5

    def test_deterministic_cluster_mapping(self):
        """Verify deterministic canonical TEAM_A and TEAM_B labels regardless of initial cluster index."""
        classifier = TeamClassifier()

        # Generate synthetic track features for 2 distinct team kits
        np.random.seed(42)
        # Team 1: White/Light kit (high value/lightness, low green hue)
        team_white_feat = np.zeros(32, dtype=np.float32)
        team_white_feat[0:3] = 0.1
        team_white_feat[16:24] = 0.05
        team_white_feat[24:32] = 0.4
        team_white_feat /= np.sum(team_white_feat)

        # Team 2: Green kit (dominant green hue in bins 4-6)
        team_green_feat = np.zeros(32, dtype=np.float32)
        team_green_feat[4:7] = 0.4
        team_green_feat[16:24] = 0.3
        team_green_feat[24:32] = 0.1
        team_green_feat /= np.sum(team_green_feat)

        track_features = {}
        track_metadata = {}

        # 5 white tracks, 5 green tracks
        for tid in range(1, 6):
            noise = np.random.uniform(0, 0.01, size=32).astype(np.float32)
            f = team_white_feat + noise
            track_features[tid] = f / np.sum(f)
            track_metadata[tid] = {"class_name": "player", "evidence_count": 10, "feature_quality": 0.9}

        for tid in range(6, 11):
            noise = np.random.uniform(0, 0.01, size=32).astype(np.float32)
            f = team_green_feat + noise
            track_features[tid] = f / np.sum(f)
            track_metadata[tid] = {"class_name": "player", "evidence_count": 10, "feature_quality": 0.9}

        results = classifier.fit_and_predict(track_features, track_metadata)

        # All white tracks should receive canonical TEAM_A
        for tid in range(1, 6):
            assert results[tid].label == "TEAM_A"
            assert results[tid].confidence >= 0.70

        # All green tracks should receive canonical TEAM_B
        for tid in range(6, 11):
            assert results[tid].label == "TEAM_B"
            assert results[tid].confidence >= 0.70

    def test_referee_strict_isolation(self):
        """Verify referee tracks are never assigned to TEAM_A or TEAM_B."""
        classifier = TeamClassifier()
        track_features = {
            1: np.ones(32, dtype=np.float32) / 32.0,
            2: np.ones(32, dtype=np.float32) / 32.0,
            99: np.ones(32, dtype=np.float32) / 32.0,
        }
        track_metadata = {
            1: {"class_name": "player", "evidence_count": 10},
            2: {"class_name": "player", "evidence_count": 10},
            99: {"class_name": "referee", "evidence_count": 15},
        }

        results = classifier.fit_and_predict(track_features, track_metadata)
        ref_aff = results[99]
        assert ref_aff.label == "REFEREE"
        assert ref_aff.confidence == 1.0
        assert ref_aff.raw_cluster_id is None
        assert ref_aff.method == "referee_isolation"

    def test_goalkeeper_special_handling(self):
        """Verify goalkeeper affiliation uses pitch spatial positioning, not outfield color clustering."""
        classifier = TeamClassifier()
        # White kit (TEAM_A) defending on left side X < -20
        # Green kit (TEAM_B) defending on right side X > 20
        feat_a = np.zeros(32, dtype=np.float32)
        feat_a[0:3] = 0.5
        feat_a /= np.sum(feat_a)

        feat_b = np.zeros(32, dtype=np.float32)
        feat_b[4:7] = 0.5
        feat_b /= np.sum(feat_b)

        track_features = {
            1: feat_a,
            2: feat_a,
            3: feat_b,
            4: feat_b,
            50: np.ones(32, dtype=np.float32) / 32.0,  # GK with yellow/pink unique kit
        }
        track_metadata = {
            1: {"class_name": "player", "evidence_count": 10, "pitch_positions": [(-35.0, 5.0), (-30.0, -10.0)]},
            2: {"class_name": "player", "evidence_count": 10, "pitch_positions": [(-40.0, 0.0), (-32.0, 8.0)]},
            3: {"class_name": "player", "evidence_count": 10, "pitch_positions": [(35.0, 5.0), (30.0, -10.0)]},
            4: {"class_name": "player", "evidence_count": 10, "pitch_positions": [(40.0, 0.0), (32.0, 8.0)]},
            50: {"class_name": "goalkeeper", "evidence_count": 25, "pitch_positions": [(-48.0, 0.0), (-47.5, 0.5)]},
        }

        results = classifier.fit_and_predict(track_features, track_metadata)
        gk_aff = results[50]
        # GK is defending on left goal (-48m), which is occupied by TEAM_A defenders
        assert gk_aff.label == "TEAM_A"
        assert gk_aff.raw_cluster_id is None
        assert "gk_" in gk_aff.method

    def test_low_evidence_returns_unknown(self):
        """Verify tracks with insufficient observations return UNKNOWN."""
        classifier = TeamClassifier(min_evidence_count=5)
        track_features = {
            1: np.ones(32, dtype=np.float32) / 32.0,
            2: np.ones(32, dtype=np.float32) / 32.0,
        }
        track_metadata = {
            1: {"class_name": "player", "evidence_count": 2},  # below min_evidence_count
            2: {"class_name": "player", "evidence_count": 2},
        }
        results = classifier.fit_and_predict(track_features, track_metadata)
        assert results[1].label == "UNKNOWN"

    def test_team_assignment_serialization(self):
        """Verify schema compliance for TeamAffiliation and TrackAttributes."""
        team_aff = TeamAffiliation(
            label="TEAM_A",
            confidence=0.94,
            method="kmeans_torso_hsv",
            evidence_count=45,
            raw_cluster_id=0,
            feature_quality=0.88,
            metadata={"cluster_margin": 0.42}
        )
        jersey_rec = JerseyRecognition(
            number=8,
            confidence=0.85,
            status="CONFIDENT",
            evidence_count=5,
            alternatives=[]
        )
        track_attr = TrackAttributes(
            track_id=34,
            class_name="player",
            team=team_aff,
            jersey=jersey_rec,
            metadata={}
        )
        dumped = track_attr.model_dump()
        assert dumped["track_id"] == 34
        assert dumped["team"]["label"] == "TEAM_A"
        assert dumped["jersey"]["number"] == 8


class TestJerseyRecognition:
    """Tests for OCR candidate scoring, digit normalization, and tracklet consensus voting."""

    def test_digit_normalization_valid_integers(self):
        """Verify strict digit normalization for valid jersey numbers (1-99)."""
        normalizer = JerseyDigitNormalizer()
        
        num, conf = normalizer.normalize("7", 0.95)
        assert num == 7
        assert conf == 0.95

        num, conf = normalizer.normalize("10", 0.92)
        assert num == 10
        assert conf == 0.92

        num, conf = normalizer.normalize("99", 0.88)
        assert num == 99

    def test_digit_normalization_penalized_substitutions(self):
        """Verify character substitutions with confidence reduction."""
        normalizer = JerseyDigitNormalizer()

        # 'B' -> '8' with 0.60x penalty
        num, conf = normalizer.normalize("B", 0.90)
        assert num == 8
        assert conf == pytest.approx(0.90 * 0.60, abs=0.01)

        # 'O8' -> '08' -> 8 with penalties
        num, conf = normalizer.normalize("O8", 0.90)
        assert num == 8
        assert conf < 0.80

    def test_invalid_ocr_rejection(self):
        """Verify rejection of arbitrary words or out-of-domain numbers."""
        normalizer = JerseyDigitNormalizer()

        # Words rejected
        assert normalizer.normalize("FLY EMIRATES", 0.95)[0] is None
        assert normalizer.normalize("NIKE", 0.85)[0] is None

        # Numbers > 99 rejected
        assert normalizer.normalize("105", 0.99)[0] is None

        # Zero rejected (football jerseys are 1-99)
        assert normalizer.normalize("0", 0.90)[0] is None
        assert normalizer.normalize("00", 0.90)[0] is None

    def test_unknown_jersey_when_no_evidence(self):
        """Verify tracklet returns honest UNKNOWN when no valid digits are found."""
        aggregator = JerseyTrackletAggregator()
        rec = aggregator.aggregate([])
        assert rec.number is None
        assert rec.confidence == 0.0
        assert rec.status == "UNKNOWN"

    def test_single_frame_false_certainty_prevention(self):
        """Verify a single isolated frame does not produce CONFIDENT status."""
        aggregator = JerseyTrackletAggregator(min_confident_frames=2)

        single_item = JerseyEvidenceItem(
            track_id=10,
            frame_id=100,
            raw_ocr_text="7",
            normalized_number=7,
            ocr_confidence=0.95,
            crop_quality=0.85,
            orientation_hint="back",
            vote_weight=1.2  # Meets minimum vote weight for candidate tracking
        )

        rec = aggregator.aggregate([single_item])
        # Single frame must NOT be marked CONFIDENT
        assert rec.status != "CONFIDENT"
        assert rec.status == "LOW_CONFIDENCE"
        assert rec.number is None  # Non-confident output must have number = null

    def test_multi_frame_consensus_confident(self):
        """Verify multi-frame consensus achieves CONFIDENT status when temporally independent."""
        aggregator = JerseyTrackletAggregator(min_confident_frames=2, min_confident_votes=1.5, min_temporal_spacing=3)

        items = [
            JerseyEvidenceItem(
                track_id=10,
                frame_id=100 + i * 5,  # Spaced 5 frames apart >= 3
                raw_ocr_text="8",
                normalized_number=8,
                ocr_confidence=0.90,
                crop_quality=0.80,
                orientation_hint="back",
                vote_weight=0.86
            )
            for i in range(3)
        ]

        rec = aggregator.aggregate(items)
        assert rec.number == 8
        assert rec.status == "CONFIDENT"
        assert rec.confidence >= 0.70
        assert rec.supporting_frame_count == 3
        assert rec.metadata.get("independent_supporting_frame_count") == 3

    def test_adjacent_duplicate_frames_not_counted_as_independent(self):
        """Verify consecutive frames (e.g. F583, F584) are not counted twice as independent evidence."""
        aggregator = JerseyTrackletAggregator(min_confident_frames=2, min_temporal_spacing=3)

        items = [
            # Two consecutive frames with the same detection
            JerseyEvidenceItem(
                track_id=162, frame_id=587, raw_ocr_text="1", normalized_number=1,
                ocr_confidence=0.90, crop_quality=0.80, orientation_hint="back", vote_weight=1.5
            ),
            JerseyEvidenceItem(
                track_id=162, frame_id=589, raw_ocr_text="1", normalized_number=1,  # 589 - 587 = 2 < 3
                ocr_confidence=0.92, crop_quality=0.80, orientation_hint="back", vote_weight=1.5
            ),
        ]

        rec = aggregator.aggregate(items)
        # Fails temporal independence (< 3 frames spacing) -> Must be downgraded!
        assert rec.status != "CONFIDENT"
        assert rec.status == "LOW_CONFIDENCE"
        assert rec.number is None

    def test_partial_multi_digit_safeguard(self):
        """Verify wide text detection with only 1 recognized digit triggers partial_digit_warning and reduces confidence."""
        normalizer = JerseyDigitNormalizer()

        # Normal single digit: clean confidence
        n1, c1 = normalizer.normalize("7", 0.90, partial_digit_warning=False)
        assert n1 == 7
        assert c1 == 0.90

        # Partial single digit on wide box: heavily penalized confidence
        n2, c2 = normalizer.normalize("7", 0.90, partial_digit_warning=True)
        assert n2 == 7
        assert c2 < 0.40  # Heavily penalized

    def test_conflicting_candidate_handling(self):
        """Verify close contest between competing numbers triggers CONFLICTING status and null number."""
        aggregator = JerseyTrackletAggregator(conflicting_margin_threshold=0.35)

        items = [
            # Two votes for #8
            JerseyEvidenceItem(
                track_id=10, frame_id=100, raw_ocr_text="8", normalized_number=8,
                ocr_confidence=0.85, crop_quality=0.75, orientation_hint="back", vote_weight=1.0
            ),
            JerseyEvidenceItem(
                track_id=10, frame_id=110, raw_ocr_text="8", normalized_number=8,
                ocr_confidence=0.85, crop_quality=0.75, orientation_hint="back", vote_weight=1.0
            ),
            # Two votes for #6
            JerseyEvidenceItem(
                track_id=10, frame_id=120, raw_ocr_text="6", normalized_number=6,
                ocr_confidence=0.85, crop_quality=0.75, orientation_hint="back", vote_weight=0.95
            ),
            JerseyEvidenceItem(
                track_id=10, frame_id=130, raw_ocr_text="6", normalized_number=6,
                ocr_confidence=0.85, crop_quality=0.75, orientation_hint="back", vote_weight=0.95
            ),
        ]

        rec = aggregator.aggregate(items)
        assert rec.status == "CONFLICTING"
        assert rec.number is None  # Conflicting evidence must resolve to null!
        assert len(rec.alternatives) == 2
        assert rec.metadata.get("competing_number") == 6

    def test_t149_specific_conflict_scenario(self):
        """Audit test specifically verifying T149 scenario (#1 with 1 obs vs #4 with 2 obs)."""
        aggregator = JerseyTrackletAggregator()

        # #1 observed once with conf 0.67
        # #4 observed twice with conf 0.49 and 0.07
        items = [
            JerseyEvidenceItem(
                track_id=149, frame_id=742, raw_ocr_text="1", normalized_number=1,
                ocr_confidence=0.667, crop_quality=0.75, orientation_hint="back", vote_weight=0.603
            ),
            JerseyEvidenceItem(
                track_id=149, frame_id=743, raw_ocr_text="4", normalized_number=4,
                ocr_confidence=0.494, crop_quality=0.74, orientation_hint="back", vote_weight=0.438
            ),
            JerseyEvidenceItem(
                track_id=149, frame_id=744, raw_ocr_text="4", normalized_number=4,
                ocr_confidence=0.069, crop_quality=0.72, orientation_hint="back", vote_weight=0.059
            ),
        ]

        rec = aggregator.aggregate(items)
        # Must resolve to CONFLICTING and null number
        assert rec.status == "CONFLICTING"
        assert rec.number is None

    def test_single_frame_weak_rejection_to_unknown(self):
        """Verify single weak fabric-fold detection (like T110, T121, T160) resolves to UNKNOWN."""
        aggregator = JerseyTrackletAggregator()

        item = JerseyEvidenceItem(
            track_id=110, frame_id=100, raw_ocr_text="1", normalized_number=1,
            ocr_confidence=0.62, crop_quality=0.70, orientation_hint="back", vote_weight=0.83
        )
        rec = aggregator.aggregate([item])
        assert rec.status == "UNKNOWN"
        assert rec.number is None

    def test_back_torso_roi_extraction_and_enhancement(self):
        """Verify back-torso ROI extraction cuts boots/shorts and enhances contrast."""
        from replay.identity.jersey_recognizer import extract_and_enhance_roi

        dummy_crop = np.zeros((100, 60, 3), dtype=np.uint8) + 128
        # Put simulated white digit '8' in upper back
        cv2.putText(dummy_crop, "8", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        enhanced_roi = extract_and_enhance_roi(dummy_crop)
        assert enhanced_roi is not None
        assert enhanced_roi.shape[0] > 50
        assert enhanced_roi.shape[1] > 30


class TestVisualArtifactIntegrity:
    """Tests verifying generated videos and image artifacts preserve duration and frame integrity."""

    @pytest.mark.skipif(
        not os.path.exists("outputs/validation/stage_05/team_overlay.mp4"),
        reason="Run stage-5 demo first to generate visual artifacts",
    )
    def test_overlay_video_properties(self):
        """Verify team_overlay.mp4 and identity_overlay.mp4 have 750 frames at 25 FPS (30.0s)."""
        for vid_name in ["team_overlay.mp4", "identity_overlay.mp4"]:
            vid_path = Path("outputs/validation/stage_05") / vid_name
            assert vid_path.exists(), f"Missing {vid_path}"

            cap = cv2.VideoCapture(str(vid_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            assert fps == pytest.approx(25.0, abs=0.5)
            assert count == 750
            assert w == 1920
            assert h == 1080

    @pytest.mark.skipif(
        not os.path.exists("outputs/sample_match/identity/track_attributes.json"),
        reason="Run stage-5 demo first to generate canonical attributes",
    )
    def test_non_confident_numbers_are_null(self):
        """Verify that every track with status != CONFIDENT has jersey number == null."""
        with open("outputs/sample_match/identity/track_attributes.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        for track in data["tracks"]:
            j = track["jersey"]
            if j["status"] != "CONFIDENT":
                assert j["number"] is None, f"Track {track['track_id']} has status {j['status']} but number is {j['number']}"

    @pytest.mark.skipif(
        not os.path.exists("outputs/sample_match/identity/jersey_evidence.jsonl"),
        reason="Run stage-5 demo first to generate jersey evidence",
    )
    def test_visual_evidence_frame_integrity(self):
        """Verify displayed frame ID equals underlying OCR evidence frame ID for all evidence items."""
        with open("outputs/sample_match/identity/jersey_evidence.jsonl", "r", encoding="utf-8") as f:
            evidence_items = [json.loads(line) for line in f]

        for ev in evidence_items:
            fid = ev["frame_id"]
            crop_path = ev.get("crop_path", "")
            if crop_path and "frame_" in crop_path:
                # Extract frame from filename e.g. track_0149_frame_00742.jpg
                filename = os.path.basename(crop_path)
                frame_part = filename.split("frame_")[1].split(".")[0]
                assert int(frame_part) == fid, f"Crop filename frame {frame_part} != evidence frame_id {fid}"

    @pytest.mark.skipif(
        not os.path.exists("outputs/sample_match/identity/track_attributes.json"),
        reason="Run stage-5 demo first",
    )
    def test_confident_audit_contains_every_confident_track(self):
        """Verify that every CONFIDENT track is present in track_attributes and has complete supporting evidence."""
        with open("outputs/sample_match/identity/track_attributes.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        with open("outputs/sample_match/identity/jersey_evidence.jsonl", "r", encoding="utf-8") as f:
            evidence_items = [json.loads(line) for line in f]

        confident_tracks = [t for t in data["tracks"] if t["jersey"]["status"] == "CONFIDENT"]
        assert len(confident_tracks) >= 1, "Expected at least 1 CONFIDENT track (T192)"

        # Verify T192 is CONFIDENT
        t192 = next((t for t in confident_tracks if t["track_id"] == 192), None)
        assert t192 is not None, "T192 must be present in CONFIDENT tracks"
        assert t192["jersey"]["number"] == 1
        assert t192["jersey"]["supporting_frame_count"] == 4

        # Verify supporting frame count equals number of unique supporting evidence frames
        for ct in confident_tracks:
            tid = ct["track_id"]
            num = ct["jersey"]["number"]
            supp_evs = [
                e for e in evidence_items
                if e["track_id"] == tid and e["normalized_number"] == num
            ]
            unique_fids = set(e["frame_id"] for e in supp_evs)
            assert ct["jersey"]["supporting_frame_count"] == len(unique_fids), (
                f"supporting_frame_count ({ct['jersey']['supporting_frame_count']}) != unique frames ({len(unique_fids)})"
            )

    @pytest.mark.skipif(
        not os.path.exists("outputs/validation/stage_05/jersey_conflicting_montage_v3.jpg"),
        reason="Run stage-5 demo first",
    )
    def test_new_audit_artifacts_exist(self):
        """Verify all newly required audit artifacts exist and have non-zero size."""
        required = [
            "jersey_conflicting_montage_v3.jpg",
            "jersey_confident_T162_audit.jpg",
            "jersey_confident_T192_audit.jpg",
            "jersey_confident_predictions_audit.jpg",
        ]
        for name in required:
            p = os.path.join("outputs/validation/stage_05", name)
            assert os.path.exists(p), f"Artifact missing: {p}"
            assert os.path.getsize(p) > 10000, f"Artifact empty: {p}"
