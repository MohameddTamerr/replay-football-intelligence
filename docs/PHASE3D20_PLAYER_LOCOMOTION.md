# RE:PLAY Phase 3D 2.0 — Player Locomotion

## Result

The viewer now renders articulated, team-coloured football avatars whose in-place gait is driven by timestamped world-space speed. The recorded root trajectory remains unchanged. Body heading and limb motion are explicitly marked as synthesized visualizations, not recovered historical pose.

The implementation does not change detection, tracking, calibration, scenario generation, or production defaults.

## Root-cause audit

| Class | Finding | Handling |
|---|---|---|
| Tracking | Missing samples and large velocity/acceleration discontinuities can cause visible disappearance or jumps. | No missing root is fabricated. Implausible motion becomes `UNKNOWN`; anomaly inspection remains available. |
| Calibration | Existing audit evidence contains calibration-sensitive coordinate shifts. | Locomotion does not smooth or rewrite these positions. |
| Animation | The prior avatar was an unrigged cylinder/box assembly. Limbs rotated directly from `sin(timestamp)` and the full group translated, which visually produced sliding. | A hierarchical procedural rig now has pelvis, torso, head, shoulder, hip, knee, shin, and foot nodes; cadence and amplitude vary by supported speed. |
| Camera | The former third-person camera rebuilt a velocity-follow offset continuously, limiting orbit inspection. | The follow target translates with the root while the user's orbit angle is preserved. |
| Coordinates | Pitch conversion is `world = (x_m, z_m, -y_m)` and metric avatar height is approximately 1.9 m. | A validation export confirms maximum root-coordinate deviation is `0 m`. |

## Motion estimation

`src/playerLocomotion.js` is independent of Three.js and emits `replay.animation-state.v1` records with identity, timestamp, position, movement direction, approximate body heading, speed, acceleration, turn rate, motion state, tracking provenance, animation provenance, and uncertainty.

Velocity uses exported world velocity when available, or timestamped position differences. It never assumes a constant frame interval. The default state thresholds are:

- `IDLE`: 0–0.25 m/s
- `WALK`: >0.25–2.0 m/s
- `JOG`: >2.0–4.0 m/s
- `RUN`: >4.0–7.0 m/s
- `SPRINT`: >7.0–12.0 m/s
- `UNKNOWN`: unsupported provenance, excessive gap, implausible speed, or implausible acceleration

`TURN`, `STRAFE`, and `BACKPEDAL` remain schema-compatible states but are not automatically asserted because velocity alone cannot establish body orientation or sideways/backward locomotion.

## Animation design

The local repository did not contain a suitable licensed rigged character/clip set. To avoid downloading a large or ambiguously licensed asset pack, this phase uses a lightweight procedural articulated placeholder. It is more legible than the legacy rigid markers but is not described as realistic motion capture.

The controller:

- uses in-place procedural motion so root motion cannot double-translate the player;
- derives cadence from speed and an approximate stride length;
- bends hips and knees, counter-swings arms, adds small vertical body motion, and leans the torso during movement;
- rate-limits approximate body heading to 270°/s;
- leaves unreliable states `UNKNOWN` and uses a safe pose;
- keeps player root position equal to the reconstructed coordinate on every rendered sample.

The comparison button enables a synchronized three-column view: original source, legacy rigid reconstruction, and improved articulated reconstruction. Both 3D views use the same timestamp and root coordinates.

## First- and third-person behavior

Third-person now follows the selected root while retaining free orbit around the player. First-person still uses the existing approximate eye position and its independent head/camera yaw. Body heading never overwrites Free Scanning orientation and no locomotion code targets the ball.

## Validation evidence

Source: `sample_match_30s.json`, 750 frames, 29.96 seconds, 40 catalog identities, 19–26 simultaneously visible entities (mean 22.412).

Offline animation export:

| State | Samples |
|---|---:|
| IDLE | 162 |
| WALK | 4,049 |
| JOG | 3,349 |
| RUN | 1,139 |
| SPRINT | 186 |
| UNKNOWN | 7,924 |
| Total | 16,809 |

The high `UNKNOWN` count is an honest consequence of conservative tracking/provenance and acceleration gates; it is not silently relabelled as valid motion.

Browser verification at the requested third-person close-up produced 60.0 FPS with the source, legacy renderer, and articulated renderer visible together. The improved renderer reported 111 draw calls and 10,040 triangles. This is an observed interactive sample on the stated development hardware, not a general capacity guarantee. The scenario exercised a maximum of 26 simultaneous avatars. First-person was also visually checked with Free Scanning active and animated surrounding players.

Automated validation:

- Viewer: 47/47 tests passed.
- Repository: 761/761 tests passed.
- Viewer production build passed; Vite reports an existing bundle-size advisory (>500 kB), not a build failure.
- Python emitted existing NumPy deprecation warnings in pitch-lock tests and an expected corrupt-video fixture message; no test failed.

## Reproduce

```powershell
node scripts/export_phase3d20_locomotion.mjs
cd viewer\tactical-3d
npm test
npm run build
npm run preview -- --port 4173
```

Open:

```text
http://127.0.0.1:4173/?camera=third&player=track%3A8&t=4.8&locomotion-compare=1
```

Full repository tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Outputs

- `outputs/validation/phase3d20/animation_states.json` — engine-neutral animation state collection.
- `outputs/validation/phase3d20/locomotion_validation.json` — state distribution and root-preservation result.
- `outputs/validation/phase3d20/browser_performance.json` — observed browser performance sample.
- `outputs/validation/phase3d20/locomotion_comparison.png` — synchronized before/after view.
- `outputs/validation/phase3d20/first_person_animated_players.png` — first-person rendering check.

## Remaining limitations

The viewer does not recover historical skeletal pose, foot contacts, body facing, head pose, gaze, acceleration biomechanics, or interactions with the ball. Procedural cadence can reduce the visual impression of sliding but cannot guarantee planted feet without verified contacts or motion-capture clips. Tracking and calibration anomalies remain visible because modifying the path would falsify the reconstruction. A future licensed GLTF rig can consume the same engine-neutral states in Three.js or Unity; OpenXR/MR integration is intentionally not implemented here.
