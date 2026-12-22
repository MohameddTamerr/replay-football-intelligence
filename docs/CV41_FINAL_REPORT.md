# RE:PLAY Phase CV 4.1 — Final Report

## Quality gate: **B. PARTIAL IMPROVEMENT**

Confirmed a calibration-reporting/handoff defect, corrected its diagnostic semantics, added per-frame evidence audit outputs and synthetic coordinate regression checks, and tested all three available video sources. An 85-second source-hash-matched, shot-local scenario was also generated and materialized, with explicit calibration UNKNOWN intervals. Independent human-labelled calibration accuracy remains unavailable; therefore this is not a validated accuracy improvement.

## Requested distinctions

- **Implemented:** isolated CV41 calibration audit; direct-sample multi-video and learned 2 Hz probes; schema/handoff diagnostic fix; shot-local known_true_replay game-state and continuous materialization; no production CV algorithm/default or 3D renderer modified.
- **Tested:** coordinate contract synthetic cases; all 2,125 exported frames validate against `GameStateFrame`; shot-local interpolation and cut boundaries; full repository suite results in `outputs/validation/cv41/test_results.json`.
- **Independently verified:** only the diagnostic fact that same-source game state reports 63/682/5 accepted calibration modes while the raw matrix key is absent; no independent world-coordinate accuracy.
- **Not verified:** real-match pixel/metric accuracy, full match position accuracy, automated scene/calibration accuracy across broadcast cuts.
- **Still unavailable:** independent manual landmark/world-coordinate benchmark (0 reviewed labels). The 85-second timeline contains 9 cuts, 1,075 calibration-unavailable frames, and only 49.41% accepted calibration coverage; CV40 segment classifications are unreviewed.

## 85-second scenario

`known_true_replay` now has 2,125 contiguous 25 fps game-state rows, exact source timestamps, 10 segment IDs and 9 cut boundaries. Calibration is 104 DIRECT / 946 INTERPOLATED / 1,075 UNAVAILABLE. Interpolation is restricted to successful anchors within the same `TRACKABLE_LIVE` segment and at most 12 source frames apart; there is no extrapolation, cut-crossing, player-path interpolation, or synthetic frame. 512 frames belong to segments marked UNKNOWN. The complete export validates against the game-state schema, but coordinate accuracy is not independently established.

Materialized diagnostic timeline: 2,125 frames in 9 chunks, 84.96 seconds source time, 1.03 seconds artifact-processing runtime (~2,603 rows/s, ~72 MB peak RSS). This excludes upstream inference and is not a CV performance claim. Ball-state provenance counts are 534 observed, 7 rejected, and 1,584 unknown. Player samples: 16,539 observed and 2,009 tracker-inferred; only 12,211 have pitch coordinates. Tracker IDs remain unverified physical identities.

## Three source probe (legacy line-calibration backend, direct 2 Hz samples)

All runs used source-hash-matched CV40 segment sidecars, no matrix propagation, and the same 105×68 m pitch model. “Estimated” means the existing structural solver returned a homography—not that the transform is accurate. Estimates within UNKNOWN segments are explicitly not reconstruction-eligible.

| Source | Frames / duration | Cuts in prior sidecar | Direct attempts | Estimated | Trackability-stratified estimates | Median detected-line distance* | Runtime |
|---|---:|---:|---:|---:|---|---:|---:|
| `sample_match` | 750 / 30 s | 0 | 63 | 63 | trackable 63/63 | 35.34 px | 14.2 s |
| `known_true_replay` | 2,125 / 85 s | 9 | 178 | 31 | trackable 21/135; UNKNOWN 10/43 | 16.65 px | 3.5 s |
| `broadcast_replay_test` | 4,764 / 190.56 s | 46 | 397 | 211 | trackable 173/247; partial 11/13; UNKNOWN 27/137 | 47.28 px | 74.2 s |

*The line-distance metric is a geometric image-space proxy, aggregated over successful direct attempts; it is not an independently labelled calibration error. Source dimensions differ (known_true_replay is 640×360). Probe results include UNKNOWN frames for failure accounting but do not authorize their reconstruction.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\run_cv41_calibration_audit.py
.\.venv\Scripts\python.exe scripts\run_cv41_multisource_probe.py
.\.venv\Scripts\python.exe scripts\run_cv41_learned_calibration_probe.py
.\.venv\Scripts\python.exe scripts\build_cv41_shot_local_scenario.py
.\.venv\Scripts\python.exe scripts\validate_cv41_shot_local_scenario.py
.\.venv\Scripts\python.exe scripts\run_continuous_reconstruction.py `
  --source-video data\test\known_true_replay.mp4 `
  --game-state outputs\validation\cv41\known_true_replay_fullspan\continuous_game_state.jsonl `
  --output-dir outputs\validation\cv41\known_true_replay_fullspan\continuous_materialized `
  --broadcast-segments outputs\validation\cv40\stage_b\run_002\known_true_replay\cv40_segment_manifest.jsonl `
  --no-resume
.\.venv\Scripts\python.exe scripts\run_continuous_reconstruction.py `
  --source-video data\test\sample_match.mp4 `
  --game-state outputs\sample_match\gamestate\game_state.jsonl `
  --output-dir outputs\validation\cv41\continuous_sample_match `
  --broadcast-segments outputs\validation\cv40\stage_b\run_002\sample_match\cv40_segment_manifest.jsonl `
  --no-resume
.\.venv\Scripts\python.exe -m pytest -q --junitxml=outputs\validation\cv41\pytest_full.xml
.\.venv\Scripts\python.exe scripts\finalize_cv41_reports.py
```

The last line parses the JUnit result and refreshes the machine-readable quality gate. Running these commands writes only the versioned `outputs/validation/cv41/` area, apart from the specified `--output-dir` that is also within it.

See `docs/CV41_ROOT_CAUSE_ANALYSIS.md` for ranked causes, `docs/CV41_INDEPENDENT_EVALUATION.md` for metric limits, and `outputs/validation/cv41/quality_gate.json` for machine-readable gate status.
