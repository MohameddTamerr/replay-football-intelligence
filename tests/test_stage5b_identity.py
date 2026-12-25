import json
from pathlib import Path

import numpy as np

from replay.identity.stage5b import RosterPlayer, Stage5BIdentityEngine


def _write_inputs(tmp_path: Path, rows, spans):
    attrs = {"tracks": rows}
    (tmp_path / "attrs.json").write_text(json.dumps(attrs), encoding="utf-8")
    (tmp_path / "tracklets.json").write_text(json.dumps(spans), encoding="utf-8")
    return tmp_path / "attrs.json", tmp_path / "tracklets.json"


def _attr(tid, team="TEAM_A", number=10, status="CONFIDENT"):
    return {"track_id": tid, "class_name": "player", "team": {"label": team}, "jersey": {"number": number, "status": status}}


def test_no_roster_preserves_unknown_identity(tmp_path):
    attrs, tracks = _write_inputs(tmp_path, [_attr(1)], [{"track_id": 1, "start_frame": 0, "end_frame": 10}])
    result = Stage5BIdentityEngine().associate(track_attributes_path=attrs, tracklets_path=tracks)
    assert result["assignments"][0]["player_id"] is None
    assert result["assignments"][0]["identity_state"] == "UNKNOWN"
    assert result["identity_inference_enabled"] is False


def test_confident_jersey_assigns_roster_player(tmp_path):
    attrs, tracks = _write_inputs(tmp_path, [_attr(1)], [{"track_id": 1, "start_frame": 0, "end_frame": 10}])
    roster = [RosterPlayer(player_id="a-10", name="A Ten", jersey_number=10, team_id="TEAM_A")]
    row = Stage5BIdentityEngine().associate(track_attributes_path=attrs, tracklets_path=tracks, roster=roster)["assignments"][0]
    assert row["player_id"] == "a-10"
    assert row["identity_state"] == "CONFIRMED"
    assert row["score_is_probability"] is False


def test_concurrent_tracks_cannot_receive_same_identity(tmp_path):
    attrs, tracks = _write_inputs(tmp_path, [_attr(1), _attr(2)], [{"track_id": 1, "start_frame": 0, "end_frame": 10}, {"track_id": 2, "start_frame": 5, "end_frame": 15}])
    roster = [RosterPlayer(player_id="a-10", name="A Ten", jersey_number=10, team_id="TEAM_A")]
    rows = Stage5BIdentityEngine().associate(track_attributes_path=attrs, tracklets_path=tracks, roster=roster)["assignments"]
    assert [r["player_id"] for r in rows] == ["a-10", None]
    assert rows[1]["reason"] == "global_assignment_conflict"


def test_appearance_only_does_not_assign_identity(tmp_path):
    attrs, tracks = _write_inputs(tmp_path, [_attr(1, number=None, status="UNKNOWN")], [{"track_id": 1, "start_frame": 0, "end_frame": 10}])
    roster = [RosterPlayer(player_id="a-10", name="A Ten", jersey_number=10, team_id="TEAM_A")]
    row = Stage5BIdentityEngine().associate(track_attributes_path=attrs, tracklets_path=tracks, roster=roster, embeddings_by_track={1: np.ones(4)})["assignments"][0]
    assert row["identity_state"] == "UNCERTAIN"
    assert row["player_id"] is None


def test_substitution_availability_blocks_early_identity(tmp_path):
    attrs, tracks = _write_inputs(tmp_path, [_attr(1)], [{"track_id": 1, "start_frame": 0, "end_frame": 10}])
    roster = [RosterPlayer(player_id="a-10", name="A Ten", jersey_number=10, team_id="TEAM_A", active_from_frame=20)]
    row = Stage5BIdentityEngine().associate(track_attributes_path=attrs, tracklets_path=tracks, roster=roster)["assignments"][0]
    assert row["identity_state"] == "UNKNOWN"


def test_synthetic_roster_fixture_is_explicitly_marked():
    fixture = Path(__file__).parent / "fixtures" / "stage5b_synthetic_roster.json"
    raw = json.loads(fixture.read_text(encoding="utf-8"))
    assert raw["synthetic"] is True
    assert Stage5BIdentityEngine.load_roster(fixture)[0].player_id == "synthetic-team-a-1"


def test_camera_cut_disables_reid_continuity_bridge(tmp_path):
    attrs, tracks = _write_inputs(tmp_path, [_attr(1), _attr(2, number=None, status="UNKNOWN")], [{"track_id": 1, "start_frame": 0, "end_frame": 10}, {"track_id": 2, "start_frame": 20, "end_frame": 30}])
    roster = [RosterPlayer(player_id="a-10", name="A Ten", jersey_number=10, team_id="TEAM_A")]
    embs = {1: np.ones(4), 2: np.ones(4)}
    rows = Stage5BIdentityEngine().associate(track_attributes_path=attrs, tracklets_path=tracks, roster=roster, embeddings_by_track=embs, camera_cut_frames=[15])["assignments"]
    assert rows[0]["identity_state"] == "CONFIRMED"
    assert rows[1]["player_id"] is None
    assert rows[1]["identity_state"] == "UNCERTAIN"
