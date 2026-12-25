# RE:PLAY — Historical and Training Scanning Experiences

## Outcome

The viewer now separates two systems that must not be conflated:

1. **Original Scanning Replay** consumes only supported historical orientation records. The current broadcast clip supplies no validated world-space head orientation, so the mode displays **UNKNOWN** and holds a neutral/stable direction. It never substitutes ball-directed or movement-directed orientation.
2. **Free Scanning Training** gives the trainee independent desktop mouse-look, full horizontal rotation, bounded vertical rotation, recentering, sensitivity control, and optional post-pause scanning. Automatic assistance is disabled in this mode.

Assisted Demo and Approximate Body Heading remain available as clearly labeled simulation modes, outside independent decision training.

## Historical head-pose feasibility

Source: `viewer/tactical-3d/public/data/sample_match_source.mp4`, 1920×1080, 25 fps. Player association comes from each scenario frame's existing `entity_id` and `image_bbox`; production tracking was not changed.

The offline feasibility gate evaluated 5,528 player-box samples. A head-region crop was approximated from the upper 28% and central 55% of each player box. The experimental trial threshold requires at least 24×24 head pixels and Laplacian detail variance ≥18.

- 449 / 5,528 samples (8.12%) pass this coarse trial gate.
- Only 10 / 28 tracker identities have any passing crop.
- The default focal player `track:8` has 0 / 250 passing crops.
- The best sustained candidates are `track:5` (76/250), `track:18` (71/250), `track:3` (70/250), and `track:6` (68/250).
- The contact sheet confirms that even the largest crops are soft, partly occluded, and dominated by hairstyle/kit/background pixels.

Passing the size/detail gate is **not** a head-pose observation. No pretrained model was downloaded because the default focal player has no suitable samples and there is no independently labeled validation set or reliable image-camera-to-world-head transform. All 5,528 orientation records therefore remain `UNKNOWN` with null yaw, pitch, and roll.

Image-space yaw is not world-space yaw. A future estimator must combine camera extrinsics, image rays, body/head geometry, camera cuts, and per-track temporal association before its output can drive Original Scanning Replay. Movement heading and ball direction are not replacements.

## Data contracts

`replay.historical-head-orientation.v1` stores frame/time, tracker identity, nullable yaw/pitch/roll, confidence, provenance, crop evidence, and an empty `coach_authored_keyframes` array. Reviewed manual keyframes may be added later and are rendered as `COACH_AUTHORED_ORIENTATION`, never as observed pose.

`replay.scanning-session.v1` stores:

- session, scenario, and focal-player identifiers;
- synchronized scenario/source timestamps and source frame IDs;
- camera yaw, pitch, quaternion, and metric position;
- `USER_CONTROLLED_VIEWING_DIRECTION` provenance;
- decision-active state and the selected unscored decision;
- derived left/right turns, backward-scan entries, angular movement, and 30°-bin horizontal coverage.

These are camera/head-orientation metrics. They do not prove eye fixation, attention, perception, or that an object was noticed.

## Coach comparison

The Player Experience panel shows an Original ↔ Training comparison and yaw timeline. The current original side explicitly reports `UNKNOWN · 0 supported orientations`; the training side displays recorded user samples and derived events. Incompatible metrics are not compared. “Scan before receiving” remains null because this scenario has no independently verified receive-event label.

## Pause & Decide

Free Scanning Training remains the default. A coach option allows or prevents camera movement after the exact decision pause. In both cases the environment stays visible and decisions remain unscored. Recording captures the decision timestamp/action with the training session.

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts\estimate_historical_head_orientation.py `
  --scenario viewer\tactical-3d\public\data\sample_match_10s.json `
  --video viewer\tactical-3d\public\data\sample_match_source.mp4 `
  --output-dir outputs\validation\phase3d14_head_scanning

cd viewer\tactical-3d
npm test
npm run build
npm run dev -- --port 4173
```

Open `http://127.0.0.1:4173/?experience=1&camera=first&player=track%3A8&t=4.8`.

## Validation

- 18 focused JavaScript tests pass, including UNKNOWN handling, provenance, wrap-safe angular metrics, session recording, and comparison refusal.
- Python tests cover crop geometry and image-boundary clipping.
- The production viewer build passes.
- Browser validation confirmed Original Scanning reports `unknown historical orientation`; Free Training recorded synchronized samples; mouse-look exceeded 180° without changing player position; and post-pause scanning was both blocked and permitted according to the coach setting.
- Browser console: zero errors or warnings.

## Recommended next work

1. Capture a close/tactical camera or player-worn camera with heads consistently ≥64–96 pixels across.
2. Add synchronized multi-view cameras to reduce occlusion and resolve world orientation.
3. Build a manually labeled yaw/pitch/roll set with inter-annotator agreement and camera-cut annotations.
4. Validate a lightweight head/body-pose model offline on those labels before enabling estimated historical playback.
5. For training—not historical reconstruction—integrate headset orientation and optional eye tracking as separately labeled sensor streams.

