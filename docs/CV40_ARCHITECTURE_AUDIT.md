# RE:PLAY CV 4.0 — Stage A Architecture Audit

Date: 2026-10-19  
Scope: repository inventory and existing baseline evidence. No production CV default is changed by this audit.

## Executive finding

RE:PLAY already has working components for nearly every requested stage, but they are not yet a single validated broadcast-understanding pipeline. The repository has a broadcast cut/segment/replay filter, several detector and tracker backends, an experimental identity linker and jersey evidence path, multiple calibration backends, uncertainty-aware ball tracking, and resumable continuous reconstruction. Current broadcast scene labels are coarse (`LIVE_PLAY`, `REPLAY`, `NON_PLAY`, `UNKNOWN`); detailed categories such as live dead-ball, crowd, coach, ad, studio, and slow-motion replay are not reliably separated by the current feature set. Identity merges and the long-segment run remain experimental and do not have independent physical-player identity ground truth.

## Reusable architecture inventory

| Concern | Existing implementation | Current evidence / boundary |
|---|---|---|
| Video ingestion | OpenCV-backed video readers in detection, broadcast and continuous runners | Three source videos are present under `data/test`; timestamps are frame/FPS-based in these paths. |
| Shot boundaries | `replay/broadcast/shot_detector.py` | Multi-signal OpenCV cut/fade/dissolve candidates with continuity veto; tests in `tests/test_broadcast_cut_detection.py` and transition tests. |
| Broadcast scene/filtering | `replay/broadcast/segment_features.py`, `segment_classifier.py`, `replay_matcher.py`, `state_machine.py`, `runner.py` | Segment types remain coarse. Replay matching has a very expensive prior long-run record; must be profiled and bounded before reuse at full duration. |
| CV 4.0 broadcast sidecar | `replay/cv40/broadcast.py`, `scripts/run_cv40_broadcast_experiment.py` | Fine scene category and tracking suitability are experimental and separate. The existing production broadcast core is hash-frozen and remains unchanged. |
| Player detection | `replay/detection/yolo_detector.py`, `runner.py` | Local detector/config/model path exists. Accuracy by resolution/camera condition is unavailable without dense independent boxes. |
| Local tracking | `replay/tracking/` including ByteTrack, identity-aware tracker, OSNet, kit descriptors, motion gating and camera-motion compensation | Current sample metadata reports 192 track IDs over 750 frames and proxy continuity summaries; no HOTA/IDF1 labels. |
| Persistent identity | `replay/identity/manager.py`, `pipeline.py`, `stage5b.py`, `jersey_recognizer.py`, `evaluation.py` | Candidate tracklet linking uses temporal, appearance, kit, team/jersey and spatial constraints. The persisted sample `track_attributes.json` is not verified physical identity ground truth; jersey review remains pending. |
| Team classification | `replay/identity/team_classifier.py`, `replay/live/team_classifier.py` | Existing experimental team cues can constrain association, not establish a named roster identity. |
| Ball | `replay/tracking/enhanced_ball_tracker.py`, `ball_tracker.py`, `replay/cv_reliability/ball_tracker.py`, `replay/live/ball_tracker.py` | Several versions coexist. UNKNOWN and rejected-candidate evidence exists in the reliability pipeline; keep its artifacts and compare before selecting one. |
| Pitch calibration | `replay/calibration/backends/` plus homography validator, temporal calibration and pitch-lock modules | Baseline and experimental calibrators coexist. Structural validation is not independent metric accuracy. Reset/reacquire at cuts; do not interpolate across cuts. |
| Game state / export | `replay/gamestate/`, `replay/schemas/gamestate.py`, `replay/scenario/` | Engine-neutral schema, adapter and reconciliation exist. Preserve source frame/time and uncertainty; never compress excluded time into continuous motion. |
| Continuous reconstruction | `replay/continuous/runner.py`, `scripts/run_continuous_reconstruction.py` | Chunk/checkpoint processing, shot/cut boundaries, calibration and ball timelines are already implemented. Existing viewer inputs include a 30-second scenario; 60-second full upstream coverage is not yet demonstrated. |
| Viewer compatibility | `viewer/tactical-3d/` | Existing consumers use engine-neutral game state. CV 4.0 should not change rendering/animation except necessary schema compatibility. |

## Dataset inventory

OpenCV metadata was read directly from the local files:

| Source | Duration | Frames | FPS | Resolution | Notes |
|---|---:|---:|---:|---|---|
| `data/test/sample_match.mp4` | 30.00 s | 750 | 25 | 1920×1080 | Existing broadcast artifact reports one segment and zero detected cuts. |
| `data/test/known_true_replay.mp4` | 85.00 s | 2,125 | 25 | 640×360 | Name is not proof of content/labels. Existing evaluation plan explicitly warns about this. |
| `data/test/broadcast_replay_test.mp4` | 190.56 s | 4,764 | 25 | 1920×1080 | Existing broadcast artifact reports 46 cuts and 47 segments. |

Only these three independent source files were found in the project data inventory. No completed dense cross-match tracking, scene-category, identity, or geometric calibration annotations were found. The existing stage 4 manual tracking set is a template/limited partial review, not sufficient to claim universal accuracy or HOTA/IDF1.

## Existing broadcast baseline risks

- Scene labels are currently collapsed to four broad types. An excluded close-up is not necessarily non-live; a live dead-ball can remain tactically relevant.
- Current feature extraction uses pitch-green fraction and contour-derived player counts, not the production player detector; this is a useful triage signal but weak evidence for fine scene categories.
- Replay identity is supported by a separate similarity workflow, but a candidate match is not the same as a verified live-to-replay source link.
- Persisted `sample_match` broadcast metadata has no video hash and reports mock replay-embedding mode; it is not an independent scene-classification evaluation.
- The old `broadcast_replay_test` replay-matching metadata records about 4,863.6 seconds in replay matching and 4,921.3 seconds total for a 190.56-second source. This is an existing measurement, not a new controlled benchmark. It makes bounded sampling/caching and resumable stages a priority before any longer run.
- Filtering should be non-destructive and produce explicit time gaps. A cut/reset is a shot-local tracking boundary, not evidence that the physical players changed.

## Stage A exit criteria and next actions

1. Capture the repository test baseline and source/model/config hashes in `outputs/validation/cv40/stage_a/`.
2. Add an additive, two-axis scene taxonomy and tracking-suitability sidecar while preserving existing frozen schemas and outputs.
3. Emit a source-time-preserving segment manifest and tests proving that replay/excluded intervals do not compress time or authorize interpolation.
4. Only then connect shot-local tracker resets and persistent-ID *candidates*; unresolved links must remain unresolved.
5. Run detection/re-ID/calibration/ball evaluations only where matching independent annotations exist. Report other metrics as unavailable.

## CV 4.0 implementation note

The first attempt to extend the legacy broadcast Pydantic model was rejected by the repository's frozen-hash regression. The implementation was moved to `replay/cv40/broadcast.py`; the frozen production files remain byte-identical. The sidecar schema is versioned separately and can be reviewed or discarded without replacing the legacy run artifacts.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The full suite passes **767 tests, 0 failures** (450 warnings, primarily a pre-existing NumPy scalar-conversion deprecation in pitch-lock calibration). The result and exact source inventory are stored in `outputs/validation/cv40/stage_a/`. The established broadcast core is explicitly hash-frozen in an existing regression test; the CV 4.0 scene/suitability implementation therefore lives in a sidecar adapter. This audit deliberately does not change production detector, tracker, calibration, or game-state defaults.
