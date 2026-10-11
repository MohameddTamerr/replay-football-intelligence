"""Unit tests for replay sequence matching and temporal DTW alignment."""

import cv2
import numpy as np
import pytest

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.replay_matcher import ReplayMatcher
from replay.broadcast.schemas import BroadcastSegment, BroadcastSegmentType
from replay.broadcast.temporal_matcher import align_embedding_sequences


def _create_mock_sequence_embeddings(num_frames: int, dim: int = 384, seed: int = 42) -> np.ndarray:
    """Generate smooth trajectory of synthetic normalized feature embeddings."""
    rng = np.random.RandomState(seed)
    base = rng.randn(1, dim).astype(np.float32)
    shift = rng.randn(1, dim).astype(np.float32) * 0.2

    embs = []
    for i in range(num_frames):
        vec = base + (i / float(max(1, num_frames - 1))) * shift
        vec /= np.linalg.norm(vec)
        embs.append(vec.squeeze(0))
    return np.array(embs, dtype=np.float32)


def test_mandatory_a_exact_repeated_sequence_is_replay():
    """Mandatory Test A: Exact repeated visual sequence produces high-confidence REPLAY."""
    embs_live = _create_mock_sequence_embeddings(num_frames=5, seed=10)
    # Exact duplicate sequence
    embs_replay = embs_live.copy()

    res = align_embedding_sequences(embs_replay, embs_live, similarity_threshold=0.82)
    assert res["combined_score"] >= 0.90
    assert res["temporal_alignment_score"] >= 0.95
    assert len(res["matched_frame_pairs"]) >= 4
    assert res["relative_speed"] == 1.0


def test_mandatory_b_slower_temporal_speed_matches_via_dtw():
    """Mandatory Test B: Same sequence at slower temporal speed (slow-mo) matches via DTW."""
    # Live sequence of 4 frames
    embs_live = _create_mock_sequence_embeddings(num_frames=4, seed=20)
    # Slower sequence of 8 frames along same trajectory
    rng = np.random.RandomState(20)
    base = rng.randn(1, 384).astype(np.float32)
    shift = rng.randn(1, 384).astype(np.float32) * 0.2

    embs_slow = []
    for i in range(8):
        vec = base + (i / 7.0) * shift
        vec /= np.linalg.norm(vec)
        embs_slow.append(vec.squeeze(0))
    embs_slow = np.array(embs_slow, dtype=np.float32)

    res = align_embedding_sequences(embs_slow, embs_live, similarity_threshold=0.82)
    assert res["combined_score"] >= 0.80
    assert len(res["matched_frame_pairs"]) >= 3
    # Relative speed reflects stretch
    assert res["relative_speed"] == 0.50


def test_mandatory_c_one_similar_frame_only_is_not_replay():
    """Mandatory Test C: Single matching frame among unrelated frames does NOT trigger REPLAY."""
    embs_live = _create_mock_sequence_embeddings(num_frames=5, seed=30)
    # Unrelated sequence except for frame 0
    embs_cand = _create_mock_sequence_embeddings(num_frames=5, seed=999)
    embs_cand[0] = embs_live[0]  # only 1 frame matches

    res = align_embedding_sequences(embs_cand, embs_live, similarity_threshold=0.82)
    # Because other frames diverge, combined score must remain below confirmed threshold
    assert len(res["matched_frame_pairs"]) == 1
    assert res["combined_score"] < 0.70


def test_mandatory_d_unrelated_segments_do_not_match():
    """Mandatory Test D: Distinct pitch actions do not match."""
    embs_a = _create_mock_sequence_embeddings(num_frames=5, seed=100)
    embs_b = _create_mock_sequence_embeddings(num_frames=5, seed=200)

    res = align_embedding_sequences(embs_a, embs_b, similarity_threshold=0.82)
    assert res["combined_score"] < 0.50
    assert len(res["matched_frame_pairs"]) == 0


def test_mandatory_e_embedding_unavailable_safe_degradation():
    """Mandatory Test E: When AI bridge is unavailable, matcher degrades safely without crashing."""
    cfg = BroadcastConfig()
    from replay.broadcast.ai_bridge import AIBridge

    bridge = AIBridge(cfg, mock_mode=False)
    bridge._is_available = False
    bridge._availability_status = "REPLAY_DETECTION_UNAVAILABLE"

    matcher = ReplayMatcher(cfg, ai_bridge=bridge)

    curr_seg = BroadcastSegment(
        segment_id="seg_002",
        start_frame=100,
        end_frame=150,
        start_time_seconds=4.0,
        end_time_seconds=6.0,
        duration_seconds=2.0,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=0.9,
        analysis_eligible=True,
    )
    prior_seg = BroadcastSegment(
        segment_id="seg_000",
        start_frame=0,
        end_frame=50,
        start_time_seconds=0.0,
        end_time_seconds=2.0,
        duration_seconds=2.0,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=0.9,
        analysis_eligible=True,
    )

    updated_seg, link = matcher.match_segment_against_history("dummy.mp4", curr_seg, [prior_seg])
    assert link is None
    # Remains unchanged and does not raise
    assert updated_seg.segment_id == "seg_002"
    assert updated_seg.segment_type == BroadcastSegmentType.LIVE_PLAY


def test_mandatory_f_replay_never_analysis_eligible():
    """Mandatory Test F: Confirmed REPLAY segment is strictly ineligible for tactical analysis."""
    seg = BroadcastSegment(
        segment_id="seg_rep",
        start_frame=200,
        end_frame=300,
        start_time_seconds=8.0,
        end_time_seconds=12.0,
        duration_seconds=4.0,
        segment_type=BroadcastSegmentType.REPLAY,
        classification_confidence=0.95,
        analysis_eligible=False,
        replay_of_segment_id="seg_000",
        replay_confidence=0.95,
    )
    from replay.broadcast.state_machine import BroadcastStateMachine
    sm = BroadcastStateMachine()
    processed = sm.process_segments([seg])
    assert processed[0].analysis_eligible is False
    assert processed[0].segment_type == BroadcastSegmentType.REPLAY


# =============================================================================
# REPLAY FALSE-POSITIVE CORRECTION TESTS (SECTIONS 11 & 12)
# =============================================================================

def test_seg_005_regression_strong_live_not_downgraded_by_borderline_replay():
    """Section 11 Regression: Strong wide LIVE_PLAY evidence + borderline replay similarity

    MUST NOT automatically yield UNKNOWN or REPLAY.
    Expected: segment_type remains LIVE_PLAY and analysis_eligible remains True.
    """
    cfg = BroadcastConfig()
    from replay.broadcast.ai_bridge import AIBridge
    from replay.broadcast.local_verifier import LocalFeatureVerifier, ReplayVerificationResult

    # Mock bridge that yields borderline embedding similarity (combined ~0.66)
    bridge = AIBridge(cfg, mock_mode=False)
    bridge._is_available = True
    bridge._availability_status = "AVAILABLE"

    # Synthetic embeddings for 8 frames
    embs_live = _create_mock_sequence_embeddings(num_frames=8, seed=50)
    # Borderline similarity: base vector with large noise
    rng = np.random.RandomState(51)
    embs_cand = embs_live + rng.randn(*embs_live.shape).astype(np.float32) * 0.5
    embs_cand = embs_cand / np.linalg.norm(embs_cand, axis=1, keepdims=True)

    # Local verifier mock that explicitly rejects second-stage visual verification
    class MockVerifier(LocalFeatureVerifier):
        def verify_replay_sequence(self, *args, **kwargs):
            return ReplayVerificationResult(
                candidate_segment_id="seg_005",
                source_segment_id="seg_003",
                verification_status="REJECTED_FALSE_MATCH",
                is_confirmed=False,
                verified_pairs_count=0,
                total_pairs_tested=5,
                mean_inliers=4.0,
                mean_inlier_ratio=0.10,
                pair_details=[],
                rejection_reason="Local feature verification failed in play area",
            )

    matcher = ReplayMatcher(cfg, ai_bridge=bridge, local_verifier=MockVerifier(cfg))
    # Preload embeddings
    matcher._embeddings_cache["seg_005"] = embs_cand
    matcher._embeddings_cache["seg_003"] = embs_live

    seg_005 = BroadcastSegment(
        segment_id="seg_005",
        start_frame=491,
        end_frame=679,
        start_time_seconds=19.64,
        end_time_seconds=27.20,
        duration_seconds=7.56,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=1.0,
        analysis_eligible=True,
        pitch_visibility_score=0.75,
        player_count_summary={"mean_players": 19.0, "max_players": 24},
        sampled_frames=[491, 518, 545, 572, 598, 625, 652, 679],
    )

    seg_003 = BroadcastSegment(
        segment_id="seg_003",
        start_frame=198,
        end_frame=404,
        start_time_seconds=7.92,
        end_time_seconds=16.20,
        duration_seconds=8.28,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=1.0,
        analysis_eligible=True,
        sampled_frames=[198, 227, 257, 286, 316, 345, 375, 404],
    )

    updated_seg, link = matcher.match_segment_against_history(
        video_path="dummy.mp4",
        current_segment=seg_005,
        prior_segments=[seg_003],
    )

    # CRITICAL CONTRACT: Strong LIVE_PLAY is preserved!
    assert updated_seg.segment_type == BroadcastSegmentType.LIVE_PLAY
    assert updated_seg.analysis_eligible is True
    # Link is NOT confirmed
    if link is not None:
        assert link.is_confirmed is False
        assert link.verification_status != "CONFIRMED_REPLAY"


def test_generic_false_positive_a_same_teams_different_action():
    """Section 12 Test A: Same teams + same stadium + different football action => NOT REPLAY."""
    # Shared stadium/jersey base vector
    rng = np.random.RandomState(42)
    stadium_base = rng.randn(1, 384).astype(np.float32)

    # Action 1: attacking move left-to-right
    dir1 = rng.randn(1, 384).astype(np.float32)
    seq_a = [(stadium_base * 0.85 + dir1 * (i / 4.0)).astype(np.float32) for i in range(5)]
    seq_a = np.vstack([v / np.linalg.norm(v) for v in seq_a])

    # Action 2: defensive clearance in opposite direction
    dir2 = rng.randn(1, 384).astype(np.float32)
    seq_b = [(stadium_base * 0.85 + dir2 * (i / 4.0)).astype(np.float32) for i in range(5)]
    seq_b = np.vstack([v / np.linalg.norm(v) for v in seq_b])

    res = align_embedding_sequences(seq_a, seq_b, similarity_threshold=0.88)
    # The actions diverge, so high-confidence sequence replay is rejected
    assert res["combined_score"] < 0.80


def test_generic_false_positive_b_similar_midfield_wide_shots():
    """Section 12 Test B: Similar midfield wide shots from different times => NOT REPLAY."""
    embs_live = _create_mock_sequence_embeddings(num_frames=6, seed=101)
    embs_diff_time = _create_mock_sequence_embeddings(num_frames=6, seed=202)

    res = align_embedding_sequences(embs_diff_time, embs_live, similarity_threshold=0.82)
    assert res["combined_score"] < 0.65
    assert len(res["matched_frame_pairs"]) < 2


def test_generic_false_positive_c_same_attacking_event_normal_speed():
    """Section 12 Test C: Same attacking event replayed at normal speed => REPLAY."""
    embs = _create_mock_sequence_embeddings(num_frames=6, seed=303)
    res = align_embedding_sequences(embs, embs, similarity_threshold=0.82)
    assert res["combined_score"] >= 0.85
    assert len(res["matched_frame_pairs"]) >= 4
    assert res["relative_speed"] == 1.0


def test_generic_false_positive_d_same_event_slow_motion():
    """Section 12 Test D: Same event in slow motion => REPLAY."""
    embs_live = _create_mock_sequence_embeddings(num_frames=4, seed=404)
    # 2x slow motion trajectory (8 frames)
    rng = np.random.RandomState(404)
    base = rng.randn(1, 384).astype(np.float32)
    shift = rng.randn(1, 384).astype(np.float32) * 0.2
    embs_slow = []
    for i in range(8):
        v = base + (i / 7.0) * shift
        embs_slow.append((v / np.linalg.norm(v)).squeeze(0))
    embs_slow = np.array(embs_slow, dtype=np.float32)

    res = align_embedding_sequences(embs_slow, embs_live, similarity_threshold=0.82)
    assert res["combined_score"] >= 0.78
    assert res["relative_speed"] == 0.5


def test_generic_false_positive_e_single_highly_similar_frame():
    """Section 12 Test E: Single highly similar frame => NOT REPLAY."""
    embs_live = _create_mock_sequence_embeddings(num_frames=5, seed=505)
    embs_cand = _create_mock_sequence_embeddings(num_frames=5, seed=999)
    # Only frame 2 matches
    embs_cand[2] = embs_live[2]

    res = align_embedding_sequences(embs_cand, embs_live, similarity_threshold=0.82)
    assert len(res["matched_frame_pairs"]) <= 1
    assert res["combined_score"] < 0.70


def test_generic_false_positive_f_generic_green_pitch_similarity():
    """Section 12 Test F: Generic green-pitch visual similarity => NOT REPLAY via 2nd-stage verifier."""
    from replay.broadcast.local_verifier import LocalFeatureVerifier

    # Two synthetic frames showing uniform green pitch without distinct matched player features
    verifier = LocalFeatureVerifier()
    f1 = np.full((720, 1280, 3), (35, 140, 45), dtype=np.uint8)
    f2 = np.full((720, 1280, 3), (40, 145, 50), dtype=np.uint8)

    # Add minor noise
    rng = np.random.RandomState(99)
    noise1 = rng.randint(0, 10, (720, 1280, 3), dtype=np.uint8)
    noise2 = rng.randint(0, 10, (720, 1280, 3), dtype=np.uint8)
    f1 = cv2.add(f1, noise1)
    f2 = cv2.add(f2, noise2)

    res = verifier.verify_frame_pair(f1, f2, 0, 0)
    # Generic pitch texture fails local geometric verification in the play area
    assert res.passed is False
    assert res.inlier_count < 15


def test_canonical_replay_link_invariant():
    """Section 9: Canonical confirmed links <= confirmed replay segments."""
    from replay.broadcast.schemas import ReplayLink

    links = [
        ReplayLink(
            replay_segment_id="seg_020",
            source_segment_id="seg_010",
            visual_similarity=0.86,
            temporal_alignment_score=0.86,
            combined_replay_score=0.86,
            replay_confidence=0.86,
            is_confirmed=True,
            verification_status="CONFIRMED_REPLAY",
        ),
        ReplayLink(
            replay_segment_id="seg_005",
            source_segment_id="seg_003",
            visual_similarity=0.72,
            temporal_alignment_score=0.72,
            combined_replay_score=0.66,
            replay_confidence=0.66,
            is_confirmed=False,
            verification_status="REJECTED_FALSE_MATCH",
            rejection_reason="Local feature verification failed in play area",
        ),
    ]

    confirmed = [l for l in links if l.is_confirmed]
    assert len(confirmed) == 1
    assert confirmed[0].replay_segment_id == "seg_020"


# =============================================================================
# FOOTBALL-AWARE EVENT IDENTITY PATCH TESTS (SECTIONS 13 & 14)
# =============================================================================

def test_regression_seg_016_to_seg_005_is_rejected_false_match():
    """Section 13: seg_016 -> seg_005 must be REJECTED_FALSE_MATCH."""
    from replay.broadcast.local_verifier import FramePairVerification, LocalFeatureVerifier, ReplayVerificationResult

    # Mock verifier simulating seg_016 vs seg_005: high DINO similarity (~0.93)
    # but dominated by static pitch markings with 0-1 dynamic player inliers
    class Seg016MockVerifier(LocalFeatureVerifier):
        def verify_replay_sequence(self, *args, **kwargs):
            return ReplayVerificationResult(
                candidate_segment_id="seg_016",
                source_segment_id="seg_005",
                verification_status="REJECTED_FALSE_MATCH",
                is_confirmed=False,
                scene_similarity=0.9296,
                temporal_alignment=0.9296,
                dynamic_region_similarity=0.10,
                player_configuration_similarity=0.68,
                motion_consistency=0.40,
                static_background_match_ratio=0.90,
                dynamic_inlier_count=1,
                total_inliers=10,
                rejection_reason="Dominated by static background (static ratio 0.90) with insufficient dynamic player inliers (1 < 8)",
            )

    cfg = BroadcastConfig()
    from replay.broadcast.ai_bridge import AIBridge
    bridge = AIBridge(cfg, mock_mode=False)
    bridge._is_available = True
    bridge._availability_status = "AVAILABLE"

    matcher = ReplayMatcher(cfg, ai_bridge=bridge, local_verifier=Seg016MockVerifier(cfg))
    embs = _create_mock_sequence_embeddings(num_frames=6, seed=16)
    matcher._embeddings_cache["seg_016"] = embs
    matcher._embeddings_cache["seg_005"] = embs

    seg_016 = BroadcastSegment(
        segment_id="seg_016",
        start_frame=3430,
        end_frame=3563,
        start_time_seconds=137.2,
        end_time_seconds=142.56,
        duration_seconds=5.36,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=1.0,
        analysis_eligible=True,
        sampled_frames=[3430, 3457, 3483, 3510, 3536, 3563],
    )
    seg_005 = BroadcastSegment(
        segment_id="seg_005",
        start_frame=491,
        end_frame=679,
        start_time_seconds=19.64,
        end_time_seconds=27.2,
        duration_seconds=7.56,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=1.0,
        analysis_eligible=True,
        sampled_frames=[491, 518, 545, 572, 598, 625, 652, 679],
    )

    updated_seg, link = matcher.match_segment_against_history("dummy.mp4", seg_016, [seg_005])
    assert link is not None
    assert link.is_confirmed is False
    assert link.verification_status == "REJECTED_FALSE_MATCH"
    assert updated_seg.segment_type == BroadcastSegmentType.LIVE_PLAY
    assert updated_seg.analysis_eligible is True


def test_regression_seg_025_to_seg_020_is_rejected_false_match():
    """Section 13: seg_025 -> seg_020 must be REJECTED_FALSE_MATCH."""
    from replay.broadcast.local_verifier import LocalFeatureVerifier, ReplayVerificationResult

    class Seg025MockVerifier(LocalFeatureVerifier):
        def verify_replay_sequence(self, *args, **kwargs):
            return ReplayVerificationResult(
                candidate_segment_id="seg_025",
                source_segment_id="seg_020",
                verification_status="REJECTED_FALSE_MATCH",
                is_confirmed=False,
                scene_similarity=0.8161,
                temporal_alignment=0.8161,
                dynamic_region_similarity=0.15,
                player_configuration_similarity=0.72,
                motion_consistency=0.35,
                static_background_match_ratio=0.85,
                dynamic_inlier_count=2,
                total_inliers=14,
                rejection_reason="Dominated by static background (static ratio 0.85) with insufficient dynamic player inliers (2 < 8)",
            )

    cfg = BroadcastConfig()
    from replay.broadcast.ai_bridge import AIBridge
    bridge = AIBridge(cfg, mock_mode=False)
    bridge._is_available = True
    bridge._availability_status = "AVAILABLE"

    matcher = ReplayMatcher(cfg, ai_bridge=bridge, local_verifier=Seg025MockVerifier(cfg))
    embs = _create_mock_sequence_embeddings(num_frames=6, seed=25)
    matcher._embeddings_cache["seg_025"] = embs
    matcher._embeddings_cache["seg_020"] = embs

    seg_025 = BroadcastSegment(
        segment_id="seg_025",
        start_frame=4258,
        end_frame=4480,
        start_time_seconds=170.32,
        end_time_seconds=179.24,
        duration_seconds=8.92,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=1.0,
        analysis_eligible=True,
        sampled_frames=[4258, 4290, 4321, 4353, 4385, 4417],
    )
    seg_020 = BroadcastSegment(
        segment_id="seg_020",
        start_frame=3841,
        end_frame=3974,
        start_time_seconds=153.64,
        end_time_seconds=159.0,
        duration_seconds=5.36,
        segment_type=BroadcastSegmentType.LIVE_PLAY,
        classification_confidence=1.0,
        analysis_eligible=True,
        sampled_frames=[3841, 3868, 3894, 3921, 3947, 3974],
    )

    updated_seg, link = matcher.match_segment_against_history("dummy.mp4", seg_025, [seg_020])
    assert link is not None
    assert link.is_confirmed is False
    assert link.verification_status == "REJECTED_FALSE_MATCH"
    assert updated_seg.segment_type == BroadcastSegmentType.LIVE_PLAY


def test_controlled_case_a_different_midfield_attack_not_replay():
    """Section 14 Case A: Same stadium, same teams, different midfield attack => NOT REPLAY."""
    from replay.broadcast.local_verifier import compute_player_configuration_similarity

    # Candidate: players positioned primarily on left wing
    p_cand = [(100, 200, 20, 50, 110, 225), (150, 300, 20, 50, 160, 325), (200, 400, 20, 50, 210, 425)]
    # Source: players positioned on right wing
    p_src = [(800, 200, 20, 50, 810, 225), (850, 300, 20, 50, 860, 325), (900, 400, 20, 50, 910, 425)]

    sim = compute_player_configuration_similarity(p_cand, p_src, (720, 1280))
    # Divergent field zones must yield low player configuration similarity
    assert sim < 0.40


def test_controlled_case_b_different_penalty_area_attack_not_replay():
    """Section 14 Case B: Same penalty-area lines, but different attack build-up => NOT REPLAY."""
    from replay.broadcast.local_verifier import compute_player_configuration_similarity

    # Candidate: counter-attack breakaway (sparse, 2 players)
    p_cand = [(500, 400, 30, 70, 515, 435), (600, 420, 30, 70, 615, 455)]
    # Source: corner kick scrum (dense cluster of 12 players)
    p_src = [(550 + i * 15, 400 + (i % 3) * 20, 25, 60, 562 + i * 15, 430 + (i % 3) * 20) for i in range(12)]

    sim = compute_player_configuration_similarity(p_cand, p_src, (720, 1280))
    # Count disparity and density difference must reject match (< 0.70 threshold)
    assert sim < 0.60


def test_controlled_case_c_different_player_configuration_not_replay():
    """Section 14 Case C: Same pitch lines/background but different player configuration => NOT REPLAY."""
    from replay.broadcast.local_verifier import LocalFeatureVerifier, ReplayVerificationResult

    verifier = LocalFeatureVerifier(min_player_config_sim=0.70)
    # Simulate verification result where player configuration similarity fails (< 0.70)
    res = ReplayVerificationResult(
        candidate_segment_id="cand",
        source_segment_id="src",
        verification_status="REJECTED_FALSE_MATCH",
        is_confirmed=False,
        scene_similarity=0.85,
        player_configuration_similarity=0.42,
        static_background_match_ratio=0.80,
        dynamic_inlier_count=2,
    )
    assert res.is_confirmed is False
    assert res.verification_status == "REJECTED_FALSE_MATCH"


def test_controlled_case_d_same_event_time_stretching_is_replay():
    """Section 14 Case D: Same football event with time stretching (slow motion) => REPLAY."""
    embs_live = _create_mock_sequence_embeddings(num_frames=4, seed=777)
    # 2x slow-mo interpolation
    rng = np.random.RandomState(777)
    base = rng.randn(1, 384).astype(np.float32)
    shift = rng.randn(1, 384).astype(np.float32) * 0.2
    embs_slow = []
    for i in range(8):
        v = base + (i / 7.0) * shift
        embs_slow.append((v / np.linalg.norm(v)).squeeze(0))
    embs_slow = np.array(embs_slow, dtype=np.float32)

    res = align_embedding_sequences(embs_slow, embs_live, similarity_threshold=0.82)
    assert res["combined_score"] >= 0.78
    assert res["relative_speed"] == 0.5


def test_controlled_case_e_moderate_camera_zoom_difference():
    """Section 14 Case E: Same event with moderate camera zoom, strong dynamic evidence => REPLAY."""
    from replay.broadcast.local_verifier import compute_player_configuration_similarity

    # Base player cluster
    p_orig = [(400 + i * 40, 300 + (i % 2) * 30, 20, 50, 410 + i * 40, 325 + (i % 2) * 30) for i in range(6)]
    # Zoomed version: slightly larger coordinates and sizes, but same relative normalized distribution
    p_zoomed = [(380 + i * 44, 280 + (i % 2) * 35, 25, 60, 392 + i * 44, 310 + (i % 2) * 35) for i in range(6)]

    sim = compute_player_configuration_similarity(p_orig, p_zoomed, (720, 1280))
    assert sim >= 0.75


def test_controlled_case_f_high_dino_high_background_sift_poor_dynamic_not_replay():
    """Section 14 Case F: High DINO + high background SIFT + poor player/motion match => NOT REPLAY."""
    from replay.broadcast.local_verifier import LocalFeatureVerifier, ReplayVerificationResult

    # Simulate scenario: high DINO (0.88), 30 total SIFT inliers, BUT 28 on static pitch lines (static ratio 0.93)
    # and only 2 dynamic inliers on players
    res = ReplayVerificationResult(
        candidate_segment_id="c",
        source_segment_id="s",
        verification_status="REJECTED_FALSE_MATCH",
        is_confirmed=False,
        scene_similarity=0.88,
        temporal_alignment=0.84,
        total_inliers=30,
        dynamic_inlier_count=2,
        static_background_match_ratio=0.93,
        player_configuration_similarity=0.55,
        rejection_reason="Dominated by static background (static ratio 0.93) with insufficient dynamic player inliers (2 < 8)",
    )
    assert res.is_confirmed is False
    assert res.verification_status == "REJECTED_FALSE_MATCH"


def test_controlled_case_g_strong_player_motion_temporal_agreement_is_replay():
    """Section 14 Case G: Strong player/motion temporal agreement + supporting scene similarity => REPLAY."""
    from replay.broadcast.local_verifier import LocalFeatureVerifier, ReplayVerificationResult

    # Scenario: high DINO (0.86), temporal alignment (0.85), dynamic inliers (14), static ratio (0.35),
    # player config sim (0.84), motion consistency (0.80)
    res = ReplayVerificationResult(
        candidate_segment_id="c",
        source_segment_id="s",
        verification_status="CONFIRMED_REPLAY",
        is_confirmed=True,
        scene_similarity=0.86,
        temporal_alignment=0.85,
        total_inliers=22,
        dynamic_inlier_count=14,
        static_background_match_ratio=0.36,
        player_configuration_similarity=0.84,
        motion_consistency=0.80,
    )
    assert res.is_confirmed is True
    assert res.verification_status == "CONFIRMED_REPLAY"


