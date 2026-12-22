# RE:PLAY Video-to-3D Reconstruction Validation

## Scope and claim boundary

This phase adds a synchronized evidence viewer and diagnostics around the existing 9.96-second reconstruction. It does not change detection, tracking, calibration, or game-state production code. The source is real match video, but there is no independent player-identity or metric-position ground truth for this clip. The findings below are therefore consistency diagnostics and visual-review evidence—not independent accuracy measurements.

## What was implemented

The Three.js viewer now presents the original source video and the metric 3D reconstruction side by side. A single transport controls both views: play/pause, 0.25×–2× speed, timeline scrubbing, reset, and ±1 source-frame navigation. The video is the playback clock while playing.

Each reconstructed sample now retains its source bounding box, image anchor, projection status, source frame, observation state, and frame homography. Selecting a video box, entity menu item, or 3D avatar highlights the same tracker key in both views. Missing entities are not rendered. Upstream inferred samples are dashed/translucent and are never used as interpolation endpoints.

The live dashboard reports source detections, rendered entities, observed/inferred/missing counts, rejected projections, homography availability, aggregate track-slot continuity, and ball state. Debug controls expose tracker IDs, metric coordinates, image/pitch trajectories, velocity, and rejected observations.

## Source synchronization

The mapped source is `data/test/sample_match.mp4` (SHA-256 `077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57`). FFprobe and the existing Stage 1 metadata agree on:

- H.264, 1920 × 1080, no audio.
- Constant 25.0 fps.
- 750 frames and 30.000 seconds.
- Stream start time 0.000 seconds.

The scenario contains source frames 0–249. Every exported frame satisfies `source_timestamp_ms = frame_id × 40`, and scenario time satisfies `scenario_time_ms = source_timestamp_ms − source_start_timestamp_ms`. For this scenario the start offset is 0 ms, but the viewer does not assume that: it evaluates `video_time_ms = source_start_timestamp_ms + scenario_time_ms` from the payload. This supports future non-zero-start broadcast and fixed-camera clips.

Browser validation confirmed that video, overlays, quality counters, and 3D frame labels advance together under play, pause, speed changes, frame stepping, and timeline seeking.

## Dataset summary

| Measure | Result | Interpretation |
|---|---:|---|
| Source/scenario frames | 250 | Frames 0–249, 40 ms steps |
| Scenario duration | 9.96 s | Timestamp span, not rounded clip duration |
| Tracker identities | 28 | Not verified physical-player identities |
| Directly observed player samples | 5,474 | Produced from source detections and accepted projection |
| Inferred player samples | 54 | Explicitly labelled inferred |
| Missing identity/frame slots | 1,472 | No avatar is fabricated |
| Rejected source observations | 365 | Missing, invalid, or off-pitch projection |
| Observed ball frames | 204 | Ground-plane model |
| Inferred ball frames | 14 | Explicitly labelled inferred |
| Missing ball frames | 32 | No ball rendered |
| Homography present | 250/250 | Availability only; not evidence of accuracy |
| Aggregate track-slot continuity | 79.0% | 5,528 present slots / 7,000 catalog slots |

## Ranked reconstruction issues

1. **Strong duplicate-record candidate: `track:31` and `track:32`.** They overlap in 82 frames. At frame 122 their pitch distance is 0.000 m and source-box IoU is 0.986, yet the team join assigns them to different teams. This is strong evidence of duplicate reconstruction records, but it does not independently identify the physical player.
2. **Short and fragmented tracker identities.** `track:30` covers 3/250 frames and contains only inferred samples; `track:27` covers 7 frames; `track:33` covers 18; `track:24` covers 19. Later IDs `track:29`, `track:31`, and `track:32` cover 33.6%, 34.0%, and 51.2%. These are fragmentation candidates, not verified identity switches.
3. **Visible metric-coordinate jumps.** The audit finds 85 consecutive observed transitions above 12 m/s. The largest is `track:13`, frames 140→141: 2.707 m in 40 ms (67.68 m/s). Other large one-frame events affect `track:14`, `track:15`, and `track:19`. The viewer exposes these rather than smoothing them away.
4. **Unexpected internal disappearances.** There are 17 internal missing runs. The longest are `track:31` for 29 frames (1.16 s), `track:29` for 18 frames (0.72 s), and `track:23` for 14 frames (0.56 s). No interpolation bridges these gaps.
5. **Overlapping duplicate candidates beyond the top pair.** The audit flags six total pairs under the joint criterion of ≤1.0 m pitch distance and ≥0.25 source-box IoU: `23/25`, `25/3`, `25/27`, `23/27`, and `29/33` in addition to `31/32`. Some may be transient detector overlap or occlusion rather than distinct duplicated people, so they require frame review.
6. **Projection rejection is material.** 365 source observations are excluded because their projection is invalid, unavailable, or outside the canonical 105 × 68 m pitch. Rejected image boxes remain visible in amber so the exclusion cannot be mistaken for successful reconstruction.
7. **Ball reconstruction is incomplete and planar.** The ball is missing in 32 frames, inferred in 14, and all available samples use the ground-plane assumption. The largest adjacent observed step is 0.801 m and no adjacent observed step exceeds 2.5 m, but this does not validate ball height or image-space identity.

## Identity and calibration interpretation

The 28 catalog entries are tracker keys. No roster labels, synchronized independent camera, manual identity annotations, or appearance ground truth verifies 28 distinct physical people. The `track:31`/`track:32` evidence is especially concerning, while short-lived IDs are consistent with fragmentation. Identity switches cannot be confirmed or excluded from these exports alone.

A homography exists on every frame, but homography availability is not calibration validity. The audit found no frame transition where at least five shared players simultaneously moved more than 0.5 m in pitch space under the current frame-global-shift heuristic. Consequently, the largest jumps look track-specific rather than proving a global calibration discontinuity. Calibration can still contribute to off-pitch rejects, local scale error, or systematic position bias; there is no independently annotated geometry here to separate those effects from detection-anchor and association errors.

The viewer uses the declared engine-neutral axes unchanged: pitch X runs along field length, pitch Y across width, and Z upward. Three.js maps `(x, y, z)` to `(x, z, −y)`. Tests establish internal orientation consistency, but the physical attack direction and absolute field dimensions remain source-unverified.

## Final questions

1. **Is the source video synchronized correctly?** Yes for this artifact. Metadata, all 250 frame/timestamp pairs, and browser transport checks agree exactly. The mapping is explicit and supports non-zero scenario offsets.
2. **Do reconstructed players follow the original movement?** They follow the exported source boxes and projected anchors by tracker key and timestamp. Visual inspection is now possible, but independent metric fidelity is not established; jumps, duplicates, rejects, and gaps prevent an accuracy claim.
3. **Are any tracker identities duplicated?** Six pairs are diagnostic candidates. `track:31`/`track:32` is the strongest, with 82 overlapping frames and near-identical image/pitch evidence. Physical identity remains unverified.
4. **Are there visible coordinate jumps?** Yes. There are 85 observed transitions above 12 m/s; the largest implies 67.68 m/s over one 40 ms frame.
5. **Are some errors caused by calibration?** Possibly, especially off-pitch and systematic projection error, but not proven here. Homographies are present in all frames and the audit did not find a strong multi-player frame-global shift signature. Tracking association and anchor noise remain plausible causes.
6. **How many reconstructed samples are directly observed?** 5,474 player samples. There are also 54 inferred player samples and 365 rejected source observations.
7. **What limits accurate tactical reconstruction?** No independent identity/position ground truth; duplicate and fragmented tracker IDs; one-frame coordinate jumps; internal missing runs; rejected/off-pitch projections; source-unverified pitch dimensions/orientation; and a missing, ground-plane-only ball model.
8. **What should be fixed before interactive VR training?** First validate/deduplicate identities with manual or multi-view evidence; benchmark calibration against annotated landmarks; gate implausible jumps without relabelling predictions as observations; repair track fragmentation; verify pitch scale/orientation; reconstruct ball height and continuity; then validate end-to-end player/ball error on held-out annotated clips. VR should consume only quality-gated scenarios with explicit uncertainty.

## Reproduction

```powershell
# Export scenario evidence and copy the mapped source video for the viewer
.\.venv\Scripts\python.exe scripts\export_3d_scenario.py

# Generate diagnostics
.\.venv\Scripts\python.exe scripts\analyze_video_to_3d.py

# Validate schema and artifact invariants
.\.venv\Scripts\python.exe scripts\validate_3d_scenario.py
.\.venv\Scripts\python.exe -m pytest tests\test_scenario_adapter.py tests\test_video_to_3d_validation.py -q

# Launch
cd viewer\tactical-3d
npm install
npm run dev -- --port 4173
```

Open `http://127.0.0.1:4173/`.

The machine-readable audit is at `outputs/validation/video_to_3d/diagnostics.json`. The validation screenshot is at `outputs/validation/video_to_3d/screenshots/synchronized_comparison.png`.

## Compatibility

The schema remains `replay.tactical-scenario.v1`. New image-space and calibration fields are optional; a test removes every debug extension and validates the payload as the original v1 shape. Video mapping lives under generic source metadata rather than rendering code. Future broadcast and fixed-camera exporters can provide their own URI, dimensions, FPS, frame range, and timestamp offset. Unity remains free to consume the metric game-state fields and ignore browser-only evidence fields.
