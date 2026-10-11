"""Controlled unit tests for broadcast transition detection and false-cut protections."""

from pathlib import Path
import cv2
import numpy as np
import pytest

from replay.broadcast.config import BroadcastConfig
from replay.broadcast.schemas import CameraCut
from replay.broadcast.shot_detector import detect_camera_cuts, get_last_vetoed_transitions


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 25.0) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def _make_pitch_frame(w: int = 320, h: int = 180, brightness: int = 120) -> np.ndarray:
    """Create a realistic synthetic football pitch frame with grass and white pitch line."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Green pitch (BGR)
    frame[:, :, 0] = 30
    frame[:, :, 1] = brightness
    frame[:, :, 2] = 40
    # White penalty box line
    cv2.line(frame, (20, h // 2), (w - 20, h // 2), (240, 240, 240), 2)
    return frame


def test_positive_hard_cut(tmp_path):
    """Test standard hard cut between two distinct scenes."""
    p = tmp_path / "hard_cut.mp4"
    shot1 = [_make_pitch_frame(brightness=130) for _ in range(30)]
    # Red non-pitch shot
    shot2 = [np.full((180, 320, 3), (20, 20, 200), dtype=np.uint8) for _ in range(30)]
    _write_video(p, shot1 + shot2)

    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) >= 1
    assert any(c.cut_type == "HARD_CUT" for c in cuts)
    assert len(segs) >= 2


def test_positive_fade_transition(tmp_path):
    """Test fade-to-black and recovery into new shot."""
    p = tmp_path / "fade.mp4"
    shot1 = [_make_pitch_frame() for _ in range(25)]
    # 8 black frames
    fade_black = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(8)]
    # Shot 2: Blue studio shot
    shot2 = [np.full((180, 320, 3), (200, 50, 30), dtype=np.uint8) for _ in range(25)]
    _write_video(p, shot1 + fade_black + shot2)

    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) >= 1
    assert any(c.cut_type in ["FADE", "HARD_CUT"] for c in cuts)


def test_positive_dissolve_transition(tmp_path):
    """Test multi-frame cross-dissolve between two camera angles."""
    p = tmp_path / "dissolve.mp4"
    frame_a = _make_pitch_frame(brightness=140)
    frame_b = np.full((180, 320, 3), (200, 30, 30), dtype=np.uint8)  # Blue shot

    frames = [frame_a.copy() for _ in range(25)]
    # 10 frames of cross-dissolve
    for k in range(1, 11):
        alpha = k / 11.0
        blended = cv2.addWeighted(frame_a, 1.0 - alpha, frame_b, alpha, 0.0)
        frames.append(blended)
    frames += [frame_b.copy() for _ in range(25)]

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) >= 1
    assert any(c.cut_type in ["DISSOLVE", "HARD_CUT"] for c in cuts)


def test_positive_replay_stinger(tmp_path):
    """Test full-screen broadcast graphic wipe / replay stinger."""
    p = tmp_path / "stinger.mp4"
    shot1 = [_make_pitch_frame() for _ in range(25)]
    # 8 frames of bright graphic logo (yellow/cyan non-green)
    stinger = [np.full((180, 320, 3), (0, 220, 220), dtype=np.uint8) for _ in range(8)]
    shot2 = [_make_pitch_frame(brightness=100) for _ in range(25)]
    _write_video(p, shot1 + stinger + shot2)

    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) >= 1
    assert any(c.cut_type in ["GRAPHIC_TRANSITION", "HARD_CUT", "FADE"] for c in cuts)


def test_positive_closeup_wide_cuts(tmp_path):
    """Test transitions between close-up framing and wide broadcast view."""
    p = tmp_path / "scale_cuts.mp4"
    wide_frame = _make_pitch_frame(brightness=130)
    # Closeup: player face / red jersey occupying 70% of frame
    closeup_frame = np.full((180, 320, 3), (40, 40, 210), dtype=np.uint8)
    cv2.circle(closeup_frame, (160, 90), 50, (200, 200, 200), -1)

    frames = [closeup_frame for _ in range(25)] + [wide_frame for _ in range(25)] + [closeup_frame for _ in range(25)]
    _write_video(p, frames)

    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) >= 2


def test_false_cut_guard_fast_pan(tmp_path):
    """Test fast horizontal camera pan across football pitch does NOT trigger cuts."""
    p = tmp_path / "fast_pan.mp4"
    # Create wide pitch canvas and pan a window across it
    canvas_w, canvas_h = 1200, 180
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :, 0] = 30
    canvas[:, :, 1] = 130
    canvas[:, :, 2] = 40
    # Add multiple white pitch markings
    for x in range(50, canvas_w - 50, 120):
        cv2.line(canvas, (x, 20), (x, 160), (240, 240, 240), 2)

    frames = []
    # Rapid camera pan moving 15 pixels every frame
    for t in range(50):
        x_start = min(canvas_w - 320, t * 15)
        crop = canvas[:, x_start : x_start + 320].copy()
        frames.append(crop)

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) == 0
    assert len(segs) == 1


def test_false_cut_guard_zoom(tmp_path):
    """Test camera zooming into pitch markings does NOT trigger false cuts."""
    p = tmp_path / "zoom.mp4"
    base_frame = _make_pitch_frame()
    h, w = base_frame.shape[:2]

    frames = []
    # Smooth zoom from 1.0x to 1.3x over 40 frames
    for i in range(40):
        scale = 1.0 + 0.3 * (i / 40.0)
        new_w, new_h = int(w * scale), int(h * scale)
        scaled = cv2.resize(base_frame, (new_w, new_h))
        # Center crop back to (w, h)
        x_c, y_c = new_w // 2, new_h // 2
        crop = scaled[y_c - h // 2 : y_c + h // 2, x_c - w // 2 : x_c + w // 2]
        frames.append(crop)

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) == 0
    assert len(segs) == 1


def test_false_cut_guard_player_motion(tmp_path):
    """Test rapid player movement across pitch does NOT trigger false cuts."""
    p = tmp_path / "player_motion.mp4"
    base = _make_pitch_frame()
    frames = []
    for i in range(45):
        f = base.copy()
        # Fast moving player (white/red circle)
        px = int(30 + i * 5.5)
        py = int(50 + 20 * np.sin(i / 3.0))
        cv2.circle(f, (px, py), 12, (20, 20, 220), -1)
        frames.append(f)

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) == 0
    assert len(segs) == 1


def test_false_cut_guard_lighting_shift(tmp_path):
    """Test lighting / exposure shift with continuous pitch footage does NOT trigger cuts."""
    p = tmp_path / "lighting_shift.mp4"
    base = _make_pitch_frame(brightness=110)
    frames = []
    for i in range(40):
        # Exposure ramp up and down
        shift = int(25 * np.sin(i / 6.0))
        adjusted = np.clip(base.astype(np.int16) + shift, 0, 255).astype(np.uint8)
        frames.append(adjusted)

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) == 0
    assert len(segs) == 1


def test_continuity_veto_pan_and_player_motion(tmp_path):
    """Test continuous camera pan with player movement is NOT classified as dissolve."""
    p = tmp_path / "pan_player_motion.mp4"
    canvas_w, canvas_h = 1000, 180
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :, 0] = 30
    canvas[:, :, 1] = 125
    canvas[:, :, 2] = 40
    # Pitch line
    cv2.line(canvas, (0, 90), (canvas_w, 90), (240, 240, 240), 2)

    frames = []
    for t in range(50):
        x_start = min(canvas_w - 320, t * 10)
        crop = canvas[:, x_start : x_start + 320].copy()
        # Moving players
        cv2.circle(crop, (50 + t * 4, 60), 8, (20, 20, 220), -1)
        cv2.circle(crop, (250 - t * 3, 120), 8, (220, 20, 20), -1)
        frames.append(crop)

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) == 0
    assert len(segs) == 1


def test_continuity_veto_exposure_variation(tmp_path):
    """Test continuous wide football play with transient exposure fluctuation is vetoed."""
    p = tmp_path / "exposure_variation.mp4"
    base = _make_pitch_frame(brightness=125)
    frames = []
    for i in range(50):
        f = base.copy()
        # Add players
        cv2.circle(f, (100 + i * 2, 70), 8, (20, 20, 220), -1)
        # Transient exposure dip between frames 20 and 30
        if 20 <= i <= 30:
            dip = int(18 * np.sin((i - 20) / 10.0 * np.pi))
            f = np.clip(f.astype(np.int16) - dip, 0, 255).astype(np.uint8)
        frames.append(f)

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) == 0
    assert len(segs) == 1


def test_continuity_veto_continuous_pitch_high_diff(tmp_path):
    """Test continuous pitch motion with high frame difference does not yield false dissolve."""
    p = tmp_path / "high_diff_pitch.mp4"
    base = _make_pitch_frame(brightness=120)
    frames = []
    for i in range(45):
        f = base.copy()
        # Several running players creating frame delta
        for k in range(5):
            cv2.circle(f, (40 + k * 50 + (i * 3) % 80, 50 + k * 20), 10, (200, 200, 20), -1)
        frames.append(f)

    _write_video(p, frames)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) == 0
    assert len(segs) == 1


def test_continuity_veto_cannot_override_obvious_hard_cut(tmp_path):
    """Test that continuity veto NEVER suppresses an obvious hard cut between two shots."""
    p = tmp_path / "hard_cut_pitch_to_pitch.mp4"
    # Shot 1: Wide green pitch view
    shot1 = [_make_pitch_frame(brightness=135) for _ in range(25)]

    # Shot 2: Red close-up / bench shot with high delta >= 30.0
    shot2 = []
    for _ in range(25):
        f = np.full((180, 320, 3), (25, 30, 215), dtype=np.uint8)
        cv2.circle(f, (160, 90), 45, (220, 220, 220), -1)
        shot2.append(f)

    _write_video(p, shot1 + shot2)
    cuts, segs, total, fps, _ = detect_camera_cuts(p)
    assert len(cuts) >= 1
    assert any(c.cut_type == "HARD_CUT" for c in cuts)
    assert len(segs) >= 2


def test_continuity_veto_provenance(tmp_path):
    """Test that vetoed candidates are recorded with complete diagnostic provenance."""
    # Run on broadcast_replay_test fixture to verify frame 975 veto recording
    video_path = Path("data/test/broadcast_replay_test.mp4")
    if not video_path.exists():
        pytest.skip("Test video broadcast_replay_test.mp4 not found")

    cuts, segs, total, fps, _ = detect_camera_cuts(video_path)
    vetoed = get_last_vetoed_transitions()
    assert len(vetoed) >= 1
    # Check that frame 975 was vetoed with full provenance
    vetoed_975 = next((v for v in vetoed if v["candidate_frame"] == 975), None)
    assert vetoed_975 is not None
    assert vetoed_975["candidate_timestamp"] == 39.0
    assert "dissolve_detector" in vetoed_975["original_detectors"]
    assert "CONTINUOUS_SHOT" in vetoed_975["veto_reason"]
    assert "span_hist" in vetoed_975["continuity_evidence"]
    assert "ncc" in vetoed_975["continuity_evidence"]
    # Check provenance in broadcast segments
    assert "vetoed_transitions" in segs[0].provenance

