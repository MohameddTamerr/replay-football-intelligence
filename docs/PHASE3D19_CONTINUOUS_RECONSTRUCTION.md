# RE:PLAY Phase 3D 1.9 — Continuous Match Reconstruction

## Outcome

Phase 3D 1.9 adds a downstream, resumable chunk-processing layer without changing production detection, tracking, calibration, or ball-tracking defaults. It processes existing matching game-state records incrementally, retains source frame/time relationships, and refuses to create a longer scenario when matching CV artifacts do not exist.

The longest real, validated, continuous reconstruction remains **29.96 seconds**. A 60-, 120-, or 300-second scenario was not produced. This is an evidence limitation, not a runner limitation.

## Source and artifact audit

| Source | Source footage | Detection | Tracking | Matching calibration/game state | Verified scenario |
|---|---:|---:|---:|---:|---:|
| `sample_match` | 30.00 s / 750 frames | 750 | 750 | 750 frames / 29.96 s | 29.96 s |
| `known_true_replay` | 85.00 s / 2,125 frames | 2,125 | 2,125 | 750 frames / 29.96 s | unavailable |
| `broadcast_replay_test` | 190.56 s / 4,764 frames | unavailable for the matching run | 189 | 189 frames / 7.52 s | unavailable |

The 85-second source has detections and tracking for its complete duration, but its matching calibration and game-state artifacts stop at frame 749. The 190.56-second source is long enough for 60 and 120 seconds, but the available reconstructed window is frames 491–679 only and lacks a matching detection artifact in the combined run.

Source footage duration, CV-artifact duration, reconstructable duration, and validated scenario duration are kept separate in `source_and_artifact_audit.json`.

## Continuous runner

`scripts/run_continuous_reconstruction.py` streams JSONL instead of loading the whole sequence into memory. For each chunk it writes an atomic JSONL artifact and manifest before updating `checkpoint.json`.

Supported behavior:

- configurable chunk duration and frame range;
- original global frame IDs and source timestamps;
- atomic per-chunk persistence;
- configuration and source-hash-validated resume;
- explicit shot/camera-cut boundaries;
- no homography interpolation across cuts;
- observed-ball reacquisition required after cuts;
- original tracker IDs and proposed identity provenance;
- no proximity-only identity merge;
- compact identity, ball-state, calibration, and performance diagnostics.

The verified run produced three chunks:

| Chunk | Frames | Source time |
|---|---:|---:|
| 0 | 0–249 | 0–9.96 s |
| 1 | 250–499 | 10.00–19.96 s |
| 2 | 500–749 | 20.00–29.96 s |

Both boundaries are frame-contiguous with a 40 ms timestamp step. At frame 250, 23 tracker IDs are shared and `track:35` appears. At frame 500, 24 IDs are shared and `track:38` disappears. The runner records these transitions without claiming a physical identity switch or merging any tracks.

## Identity continuity

The raw continuous game-state input contains 43 tracker identities. All 43 have proposed identity metadata from the existing identity artifact, but all remain `PROPOSED_UNVERIFIED`; none is presented as an independently verified physical player. The validated 3D scenario contains 40 entity IDs after the adapter excludes entities with no valid on-pitch samples.

Chunking preserves the upstream tracker ID exactly. Track appearance or disappearance at a boundary is diagnostic evidence only. Camera cuts close the continuity context, and the runner does not associate IDs across cuts by proximity.

## Calibration and camera cuts

The 29.96-second input contains a homography and `DIRECT` calibration mode on all 750 rows. The compact calibration timeline therefore has one interval. The associated broadcast metadata reports one continuous segment and no cut records.

The runner also supports real cut files and shot-ID changes. At every cut it:

- opens a new calibration interval;
- forbids raw-homography interpolation across the boundary;
- records the boundary and reacquisition policy;
- resets ball observation support;
- forbids automatic identity merging across the cut.

This is structural cut-handling validation. The current 29.96-second sample does not contain a real camera cut, so cut reacquisition quality is not empirically established by this run.

## Ball-state integrity

Continuous ball diagnostics contain:

| State | Frames |
|---|---:|
| Observed | 588 |
| Inferred | 120 |
| Unknown | 10 |
| Rejected | 32 |

Ten upstream ball records lack usable pitch coordinates and are exported as `UNKNOWN`. Thirty-two off-pitch projections are retained only as rejected-candidate provenance and are not exported as visible balls. Inferred ball state cannot carry across a camera cut until an observed ball is reacquired. The diagnostic timeline contains 101 state intervals.

## Unified game state and scenario

Each normalized JSONL row retains the upstream frame, timestamp, shot, calibration, entities, uncertainty, and coordinate data and adds a `continuous` envelope containing:

- global frame index;
- source timestamp;
- chunk ID;
- cut-boundary marker;
- ball observation state;
- identity-scope statement.

The engine-neutral scenario validator passed all schema, time, frame, coordinate, identity uniqueness, missing-set, and interpolation checks for 750 frames. It contains 16,623 observed entity samples, 186 inferred entity samples, and 1,083 rejected source entity samples. It remains compatible with the existing Three.js viewer and future Unity/VR/MR importers.

## Scenario targets

| Target | Produced | Reason |
|---|---|---|
| 60 seconds | No | No continuous matching calibrated game-state artifact reaches 60 seconds. |
| 120 seconds | No | The 190.56-second video lacks corresponding continuous detection/tracking/calibration/game-state coverage. |
| 300 seconds | No | No source video in the audited repository reaches 300 seconds. |

No unrelated segments, repeated frames, interpolation, or synthetic motion were used to satisfy a duration target.

## Coach Intelligence and review

The longest valid scenario works in Coach Mode and produces:

- 29.96-second player heatmaps and trajectories;
- observed-distance and missing-state-aware movement statistics;
- observed-only ball-proximity evidence;
- 245 geometric candidates consolidated into 207 events;
- 73 strong, 125 medium, 2 limited, and 7 insufficient geometric-evidence events;
- direct Coach Mode → First-Person → Free Scanning → Pause & Decide handoff.

The Phase 1.8 15-event review sample is preserved under `phase3d19/review/`. It still has zero independent judgments. Occurrence precision, category precision, recall, tactical relevance rate, evidence sufficiency rate, and temporal localization remain unavailable.

The event density is 207 events over 29.96 seconds. This is high, but it has not been reduced merely for presentation. Independent review is required to determine whether cooldowns or consolidation criteria need adjustment.

## Performance

These measurements have different provenance and must not be summed into a claimed longer-match end-to-end runtime.

| Component | Measurement |
|---|---:|
| Existing detector run | 49.34 s, 15.2 fps, 292.7 MB recorded peak VRAM |
| Existing calibration run | 6.03 s, 95.8 ms per sampled frame |
| Existing tracking run | 7.77 s, 96.47 fps |
| Existing game-state reconstruction | 1.491 s, 1.99 ms/frame |
| Continuous cold materialization | recorded in `performance_cold_run.json`; about 1–2 s for 750 frames |
| Resumed materialization | 3/3 chunks reused; only source verification, diagnostics, and assembly rerun |
| Scenario conversion and serialization | approximately 1.0 s for 750 frames |
| Assembled game-state storage | 30.01 MB/min |
| Scenario JSON storage | 16.54 MB/min |
| Browser switch to 29.96-second Coach view | 464 ms in one measured run, including a 100 ms settle interval |

The artifact layer uses approximately 70 MB peak process RAM in this run. Historical peak RAM for upstream components and historical GPU memory outside detection were not recorded. The materialization throughput excludes detector, calibration, tracking, and model inference and must not be reported as CV processing speed.

## Validation

- Repository Python suite: 761/761 tests passed. The suite emitted 450 existing NumPy deprecation warnings.
- Viewer JavaScript suite: 42/42 tests passed.
- Vite production build: passed, with the existing greater-than-500 kB main-chunk advisory.
- Scenario schema validation: passed for all 750 frames.
- Browser verification: Phase 1.9 status, 29.96-second selection, player `track:8`, consolidated event queue, video/3D context, and First-Person Free Scanning handoff all loaded successfully.
- Browser console: zero errors and zero warnings.
- No browser review decision was saved during verification.

## Reproducible commands

```powershell
.\.venv\Scripts\python.exe scripts\audit_phase3d19_sources.py

.\.venv\Scripts\python.exe scripts\run_continuous_reconstruction.py `
  --source-video data\test\sample_match.mp4 `
  --game-state outputs\validation\combined_best_pipeline\sample_match\gamestate.jsonl `
  --camera-cuts outputs\sample_match\broadcast\camera_cuts.jsonl `
  --identity-map outputs\sample_match\identity\track_attributes.json `
  --chunk-seconds 10 `
  --output-dir outputs\validation\phase3d19\longest_valid

.\.venv\Scripts\python.exe scripts\export_3d_scenario.py `
  --game-state outputs\validation\phase3d19\longest_valid\continuous_game_state.jsonl `
  --team-source outputs\sample_match\gamestate\game_state.jsonl `
  --duration-seconds 30 `
  --scenario-id sample-match-continuous-29.96s `
  --output outputs\validation\phase3d19\longest_valid\scenario_29_96s.json

.\.venv\Scripts\python.exe scripts\validate_3d_scenario.py `
  --scenario outputs\validation\phase3d19\longest_valid\scenario_29_96s.json `
  --expected-duration-seconds 30 `
  --output outputs\validation\phase3d19\longest_valid\scenario_validation.json

node scripts\run_event_consolidation.mjs `
  --scenario outputs\validation\phase3d19\longest_valid\scenario_29_96s.json `
  --output-dir outputs\validation\phase3d19\longest_valid\events

.\.venv\Scripts\python.exe scripts\benchmark_phase3d19.py
.\.venv\Scripts\python.exe scripts\export_phase3d19_viewer_status.py

.\.venv\Scripts\python.exe -m pytest -q
cd viewer\tactical-3d
npm test
npm run build
```

## Final questions

1. **Longest real continuous reconstruction:** 29.96 seconds / 750 frames.
2. **60-second scenario:** No.
3. **120-second scenario:** No.
4. **300-second scenario:** No.
5. **What prevents longer processing:** missing matching calibration and unified game-state coverage; the longest source itself is also shorter than 300 seconds.
6. **Are identities preserved across chunks:** Tracker IDs and proposed-identity provenance are preserved exactly. Physical-player identity remains unverified.
7. **Are camera cuts handled correctly:** The runner enforces correct cut policies and unit tests cover cut behavior. The selected 29.96-second sequence contains no real cut, so empirical reacquisition accuracy is unavailable.
8. **Are ball observations and missing states preserved:** Yes. Observed, inferred, unknown, and rejected remain distinct; unsupported/rejected positions are not displayed as balls.
9. **Is video-to-3D synchronization exact:** Yes for the validated sequence: global frames 0–749 map to source timestamps 0–29,960 ms at 25 fps.
10. **Can Coach Mode analyze the longer sequence:** Yes, for the longest valid 29.96-second sequence.
11. **Can Coach Mode launch First-Person Training:** Yes; focal player, absolute timestamp, quality warnings, and source context are retained.
12. **Runtime and storage costs:** See `performance/performance_benchmark.json`; only the detector has recorded GPU memory, and no 60/120/300-second end-to-end benchmark exists.
13. **Remaining work before full-match support:** continuous calibration and game-state generation beyond frame 749, cut-aware tracker/calibration restart orchestration, multi-minute ball uncertainty validation, independent identity/event labels, scalable scenario transport, and end-to-end hardware benchmarks.

## Deliverables

- Runner: `replay/continuous/runner.py`
- CLI: `scripts/run_continuous_reconstruction.py`
- Source audit: `scripts/audit_phase3d19_sources.py`
- Performance benchmark: `scripts/benchmark_phase3d19.py`
- Viewer status exporter: `scripts/export_phase3d19_viewer_status.py`
- Tests: `tests/test_continuous_runner.py`
- Source audit output: `outputs/validation/phase3d19/source_and_artifact_audit.json`
- Scenario attempts: `outputs/validation/phase3d19/scenario_attempts.json`
- Chunked run and diagnostics: `outputs/validation/phase3d19/longest_valid/`
- Review queue and empty independent decisions: `outputs/validation/phase3d19/review/`
- Performance: `outputs/validation/phase3d19/performance/performance_benchmark.json`
