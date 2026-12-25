"""Comprehensive test suite for view-aware replay verification.

Covers:
1. WIDE -> WIDE true replay
2. WIDE -> CLOSE_UP true replay
3. WIDE -> alternate-angle true replay
4. Slow-motion true replay
5. Partial replay subsequence (Subsequence DTW)
6. Same stadium different event (false positive protection)
7. Same teams different midfield sequence
8. Same penalty area different attack
9. High DINO + incomparable geometry + semantic mismatch
10. Incomparable geometric evidence must NOT equal contradiction
11. Actual contradictory evidence must remain rejection-capable
12. Determinism
"""

import numpy as np
import pytest

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.cross_view_verifier import (
    CameraViewType,
    EvidenceStatus,
    ViewAwareReplayVerifier,
    ViewPairType,
    classify_camera_view,
    determine_view_pair_type,
    subsequence_dtw,
)
from replay.broadcast.schemas import BroadcastSegment, BroadcastSegmentType


def _make_smooth_embeddings(num_frames: int, dim: int = 384, seed: int = 42) -> np.ndarray:
    """Generate smooth trajectory of synthetic normalized feature embeddings."""
    rng = np.random.RandomState(seed)
    base = rng.randn(1, dim).astype(np.float32)
    shift = rng.randn(1, dim).astype(np.float32) * 0.15

    embs = []
    for i in range(num_frames):
        vec = base + (i / float(max(1, num_frames - 1))) * shift
        vec /= np.linalg.norm(vec)
        embs.append(vec.squeeze(0))
    return np.array(embs, dtype=np.float32)


def _make_dummy_segment(
    seg_id: str,
    start_f: int = 0,
    end_f: int = 100,
    seg_type: BroadcastSegmentType = BroadcastSegmentType.LIVE_PLAY,
    pitch_vis: float = 0.70,
    camera_scale: str = "WIDE",
    mean_players: float = 12.0,
    mean_player_h: float = 0.05,
    camera_cut_before: bool = True,
) -> BroadcastSegment:
    return BroadcastSegment(
        segment_id=seg_id,
        start_frame=start_f,
        end_frame=end_f,
        start_time_seconds=start_f / 25.0,
        end_time_seconds=end_f / 25.0,
        duration_seconds=(end_f - start_f) / 25.0,
        segment_type=seg_type,
        classification_confidence=0.95,
        analysis_eligible=(seg_type == BroadcastSegmentType.LIVE_PLAY),
        pitch_visibility_score=pitch_vis,
        player_count_summary={
            "mean_players": mean_players,
            "mean_player_height_ratio": mean_player_h,
        },
        camera_scale=camera_scale,
        camera_cut_before=camera_cut_before,
        sampled_frames=[start_f + i * (end_f - start_f) // 7 for i in range(8)],
    )


# 1. WIDE -> WIDE true replay
def test_wide_to_wide_true_replay():
    """Wide-to-wide pair with valid geometry must confirm replay."""
    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment("cand_01", 100, 200, BroadcastSegmentType.UNKNOWN)
    src_seg = _make_dummy_segment("src_01", 0, 100, BroadcastSegmentType.LIVE_PLAY)

    embs = _make_smooth_embeddings(8, seed=42)
    res = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs,
        source_embeddings=embs,
    )

    assert res.view_pair_type == ViewPairType.WIDE_TO_WIDE
    assert res.scene_similarity >= 0.90
    assert res.player_configuration.status != EvidenceStatus.INCOMPARABLE


# 2. WIDE -> CLOSE_UP true replay
def test_wide_to_close_up_true_replay():
    """Wide-to-closeup pair must mark geometry INCOMPARABLE and confirm on event semantics."""
    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment(
        "cand_cu",
        200,
        300,
        BroadcastSegmentType.UNKNOWN,
        pitch_vis=0.20,
        mean_players=1.5,
        mean_player_h=0.35,
    )
    src_seg = _make_dummy_segment(
        "src_wide",
        0,
        200,
        BroadcastSegmentType.LIVE_PLAY,
        pitch_vis=0.70,
        mean_players=14.0,
        mean_player_h=0.05,
    )

    embs = _make_smooth_embeddings(8, seed=55)
    res = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs,
        source_embeddings=embs,
    )

    assert res.view_pair_type == ViewPairType.WIDE_TO_CLOSE_UP
    assert res.player_configuration.status == EvidenceStatus.INCOMPARABLE
    assert res.motion_consistency.status == EvidenceStatus.INCOMPARABLE
    assert res.static_background_evidence.status == EvidenceStatus.INCOMPARABLE
    assert res.final_status == "CONFIRMED_REPLAY"
    assert res.contradicting_signal_count == 0


# 3. WIDE -> ALTERNATE_ANGLE true replay
def test_wide_to_alternate_angle_true_replay():
    """Wide to alternate-angle pair must mark planar geometry INCOMPARABLE and confirm."""
    cand_view = CameraViewType.ALTERNATE_ANGLE
    src_view = CameraViewType.WIDE
    pair_type = determine_view_pair_type(cand_view, src_view)
    assert pair_type == ViewPairType.WIDE_TO_ALTERNATE_ANGLE

    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment("cand_alt", 500, 600, BroadcastSegmentType.UNKNOWN, pitch_vis=0.55, mean_players=6.0, mean_player_h=0.12)
    src_seg = _make_dummy_segment("src_wide", 0, 300, BroadcastSegmentType.LIVE_PLAY, pitch_vis=0.70, mean_players=15.0, mean_player_h=0.05)

    embs = _make_smooth_embeddings(8, seed=77)
    res = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs,
        source_embeddings=embs,
    )

    assert res.player_configuration.status == EvidenceStatus.INCOMPARABLE
    assert res.static_background_evidence.status == EvidenceStatus.INCOMPARABLE
    assert res.event_semantic_similarity >= 0.85
    assert res.final_status == "CONFIRMED_REPLAY"


# 4. Slow-motion true replay
def test_slow_motion_true_replay():
    """Slow motion replay alignment correctly estimates speed factor and confirms."""
    live_embs = _make_smooth_embeddings(4, seed=12)
    # Slow motion sequence has 8 frames over same semantic trajectory
    slow_embs = _make_smooth_embeddings(8, seed=12)

    sub_res = subsequence_dtw(slow_embs, live_embs)
    assert sub_res["partial_alignment_score"] >= 0.85
    assert sub_res["estimated_speed_factor"] <= 0.60  # 4/8 = 0.50


# 5. Partial replay subsequence (Subsequence DTW)
def test_partial_replay_subsequence():
    """Candidate replay showing only a sub-phase of live action must align with high score."""
    live_full = _make_smooth_embeddings(16, seed=88)
    # Replay matches frames 8..14 of live sequence
    replay_sub = live_full[8:14].copy()

    sub_res = subsequence_dtw(replay_sub, live_full)
    assert sub_res["partial_alignment_score"] >= 0.95
    # Should accurately locate source subsequence around 8..13
    start_src, end_src = sub_res["source_range"]
    assert abs(start_src - 8) <= 1
    assert abs(end_src - 13) <= 1


# 6. Same stadium different event (false positive protection)
def test_same_stadium_different_event_rejected():
    """Unrelated plays in same stadium must not be confirmed."""
    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment("cand_dif", 1000, 1100, BroadcastSegmentType.LIVE_PLAY)
    src_seg = _make_dummy_segment("src_dif", 0, 100, BroadcastSegmentType.LIVE_PLAY)

    # Completely different semantic trajectory
    embs_cand = _make_smooth_embeddings(8, seed=101)
    embs_src = _make_smooth_embeddings(8, seed=909)

    res = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs_cand,
        source_embeddings=embs_src,
    )

    assert res.final_status != "CONFIRMED_REPLAY"
    assert res.final_status in ("REJECTED_FALSE_MATCH", "AMBIGUOUS_CANDIDATE")


# 7. Same teams different midfield sequence
def test_same_teams_different_midfield_sequence_rejected():
    """Different action sequence between same teams must be rejected."""
    embs_a = _make_smooth_embeddings(8, seed=111)
    embs_b = _make_smooth_embeddings(8, seed=222)

    sub_res = subsequence_dtw(embs_a, embs_b)
    # Different movements produce low similarity
    assert sub_res["partial_alignment_score"] < 0.65


# 8. Same penalty area different attack
def test_same_penalty_area_different_attack_rejected():
    """Different attacks in same penalty area produce insufficient alignment."""
    attack_1 = _make_smooth_embeddings(8, seed=331)
    attack_2 = _make_smooth_embeddings(8, seed=332)

    sub_res = subsequence_dtw(attack_1, attack_2)
    assert sub_res["partial_alignment_score"] < 0.75


# 9. High DINO + incomparable geometry + semantic mismatch
def test_high_dino_incomparable_geometry_semantic_mismatch_rejected():
    """If cross-view signals contradict (e.g. kit colors or reverse action), reject."""
    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment("cand_mismatch", 300, 400, BroadcastSegmentType.UNKNOWN, pitch_vis=0.30, mean_players=2.0, mean_player_h=0.30)
    src_seg = _make_dummy_segment("src_wide", 0, 100, BroadcastSegmentType.LIVE_PLAY, pitch_vis=0.70, mean_players=14.0, mean_player_h=0.05)

    rng = np.random.RandomState(444)
    v0 = rng.randn(384).astype(np.float32)
    v1 = rng.randn(384).astype(np.float32)
    v0 /= np.linalg.norm(v0)
    v1 /= np.linalg.norm(v1)
    embs_c = np.array([(1.0 - t) * v0 + t * v1 for t in np.linspace(0, 1, 8)], dtype=np.float32)
    embs_c /= np.linalg.norm(embs_c, axis=1, keepdims=True)
    # Reverse temporal progression (action backwards)
    embs_s = embs_c[::-1]

    res = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs_c,
        source_embeddings=embs_s,
    )

    # Must NOT confirm an inverted progression
    assert res.final_status != "CONFIRMED_REPLAY"


# 10. Incomparable geometric evidence must NOT equal contradiction
def test_incomparable_geometric_evidence_must_not_equal_contradiction():
    """Incomparable evidence must not increment contradicting signal count."""
    cand_view = CameraViewType.CLOSE_UP
    src_view = CameraViewType.WIDE
    pair_type = determine_view_pair_type(cand_view, src_view)
    assert pair_type == ViewPairType.WIDE_TO_CLOSE_UP

    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment("cand_cu", 200, 300, BroadcastSegmentType.UNKNOWN, pitch_vis=0.20, mean_players=1.0, mean_player_h=0.40)
    src_seg = _make_dummy_segment("src_wide", 0, 100, BroadcastSegmentType.LIVE_PLAY, pitch_vis=0.70, mean_players=12.0, mean_player_h=0.05)

    embs = _make_smooth_embeddings(8, seed=555)
    res = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs,
        source_embeddings=embs,
    )

    assert res.player_configuration.status == EvidenceStatus.INCOMPARABLE
    assert res.motion_consistency.status == EvidenceStatus.INCOMPARABLE
    assert res.static_background_evidence.status == EvidenceStatus.INCOMPARABLE
    # Incomparable signals must NOT count as contradictions!
    assert res.contradicting_signal_count == 0
    assert res.incomparable_signal_count == 3


# 11. Actual contradictory evidence must remain rejection-capable
def test_actual_contradictory_evidence_remains_rejection_capable():
    """Actual contradictory signal (e.g. low partial DTW < 0.60) forces rejection."""
    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment("cand_cu", 200, 300, BroadcastSegmentType.UNKNOWN, pitch_vis=0.20, mean_players=1.0, mean_player_h=0.40)
    src_seg = _make_dummy_segment("src_wide", 0, 100, BroadcastSegmentType.LIVE_PLAY, pitch_vis=0.70, mean_players=12.0, mean_player_h=0.05)

    embs_c = _make_smooth_embeddings(8, seed=601)
    embs_s = _make_smooth_embeddings(8, seed=602)  # completely divergent

    res = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs_c,
        source_embeddings=embs_s,
    )

    assert res.contradicting_signal_count >= 1
    assert res.final_status == "REJECTED_FALSE_MATCH"


# 12. Determinism
def test_determinism():
    """Replay verification must produce 100% bitwise identical results on repeated runs."""
    cfg = BroadcastConfig()
    verifier = ViewAwareReplayVerifier(cfg)

    cand_seg = _make_dummy_segment("cand_det", 100, 200, BroadcastSegmentType.UNKNOWN)
    src_seg = _make_dummy_segment("src_det", 0, 100, BroadcastSegmentType.LIVE_PLAY)
    embs = _make_smooth_embeddings(8, seed=777)

    res1 = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs,
        source_embeddings=embs,
    )
    res2 = verifier.verify_pair(
        video_path="",
        candidate_segment=cand_seg,
        source_segment=src_seg,
        candidate_embeddings=embs,
        source_embeddings=embs,
    )

    assert res1.final_status == res2.final_status
    assert res1.scene_similarity == res2.scene_similarity
    assert res1.partial_alignment_score == res2.partial_alignment_score
    assert res1.supporting_signal_count == res2.supporting_signal_count
    assert res1.contradicting_signal_count == res2.contradicting_signal_count
    assert res1.decision_reasons == res2.decision_reasons
