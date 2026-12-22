# RE:PLAY Phase 3D 2.1 — Locomotion Quality and Reliability

## Outcome

Phase 3D 2.1 improves animation continuity and diagnostic honesty while preserving every reconstructed root coordinate. Production detection, tracking, identity, calibration, and game-state artifacts are unchanged.

The animation remains an approximate procedural visualization. It is not historical motion capture, pose recovery, or verified body/head orientation.

## UNKNOWN audit

The Phase 2.0 baseline contains 16,809 rendered animation samples and 7,924 `UNKNOWN` samples. Every baseline UNKNOWN has a mutually exclusive primary cause:

| Primary cause | Count |
|---|---:|
| Movement-state classification limitation | 7,668 |
| Unreliable velocity | 141 |
| Identity ambiguity | 108 |
| Calibration instability | 7 |
| Insufficient temporal context | 0 primary / 3 overlapping evidence |
| Missing tracking observation | 0 rendered samples |
| **Total** | **7,924** |

Movement-state limitations are dominated by acceleration/provenance gates, not a lack of rendered coordinates. There are 13,191 absent catalog-entity/frame slots outside the rendered sample set. That number must not be interpreted as missing physical players because the 40-entry catalog includes fragmented tracker identities with different lifetimes.

The polished estimator produces 8,042 UNKNOWN samples. This deliberate increase comes from applying the previously omitted previous-sample gap check and incorporating known duplicate/calibration evidence. No speed, gap, or acceleration threshold was relaxed to improve coverage.

## Animation changes

- Transition presentation uses short half-life blending while the evidence state remains unchanged.
- Unsupported motion decays toward a safe pose instead of snapping immediately to idle.
- Gait phase advances from reliable root displacement and stride length rather than wall-clock time.
- The articulated feet receive alternating procedural contact phases, ankle compensation, and limited fore/aft stance offsets.
- Hip/knee lengths and offsets were corrected so feet sit approximately on the pitch plane.
- Approximate body rotation stays rate-limited; head and first-person camera orientation remain independent.
- Same-timestamp re-rendering is treated as the same sample, not a false temporal gap.

`TURN` is represented by rate-limited body-heading motion. `STRAFE` and `BACKPEDAL` remain available in the engine-neutral schema but are not asserted because the current data has no verified body-facing evidence. Movement direction alone cannot distinguish forward, sideways, and backward locomotion.

## Quality measurements

| Measure | Result |
|---|---:|
| Maximum root-position error | 0 m |
| Baseline state changes | 7,383 |
| Polished visual-state changes | 6,853 |
| Raw heading steps over 90° | 198 |
| Stabilized heading steps over 90° | 0 |
| Maximum stabilized step | 27° |
| Distance/phase residual samples | 8,731 |
| Mean distance/phase residual | 0.000099 m |
| P95 distance/phase residual | effectively 0 m |

The distance/phase residual measures cadence synchronization, not real foot sliding. True foot sliding requires independently observed foot locations or a validated skeleton with contact curves.

Steady-state browser samples remained at 60 FPS. The articulated view used 36.9 MB of reported JavaScript heap; the three-column source/legacy/articulated comparison used 56.5 MB. These figures are interactive observations, not GPU-memory measurements or general hardware guarantees.

## Viewer diagnostics and clean training

Developer Mode now offers optional animation-state labels and tracking-uncertainty rings alongside IDs, coordinates, trajectories, velocity, and rejected projections. The inspector shows the source state, visual transition state, approximate heading, uncertainty, and primary UNKNOWN cause.

Immersive First-Person Training disables every debug overlay by default, hides the legacy comparison panel, retains the quality-warning control, and preserves Free Scanning. Browser verification confirmed Pause & Decide stopped exactly at 5.000 seconds without changing the free-look mode.

## Rigged GLTF feasibility

No local GLB, GLTF, FBX, BVH, or suitable football humanoid was found. The working procedural system was therefore not replaced.

A future measured prototype should use `GLTFLoader`, `SkeletonUtils.clone`, one `AnimationMixer` per independently animated avatar, and cross-faded in-place clips. Root-translation tracks must be removed or ignored so RE:PLAY remains the sole owner of world position. Three.js documents mixer/action time scaling, weights, synchronization, and cross-fades; glTF 2.0 supports skinned animation through joint hierarchies.

Any candidate must pass these gates:

1. Explicit commercial/redistribution license and attribution record.
2. A standardized humanoid skeleton and offline-retargeted football clips.
3. Verified in-place clips with foot-contact metadata.
4. Better blinded visual and contact results than the procedural baseline.
5. A 26-avatar browser benchmark without unacceptable FPS, memory, or draw-call regression.

Khronos Sample Assets can validate the loader and skinning path, but they are not a production football-player pack. CesiumMan is CC-BY-4.0 but includes a Cesium mark, so it was not imported as a production avatar.

References:

- [Three.js animation system](https://threejs.org/manual/pages/animation-system.html)
- [Three.js AnimationAction](https://threejs.org/docs/pages/AnimationAction.html)
- [Khronos glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.pdf)
- [Khronos sample-asset licensing metadata](https://github.com/KhronosGroup/glTF-Sample-Assets)
- [CesiumMan license](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/CesiumMan/LICENSE.md)

## Browser validation

Verified interactively:

- multiple articulated players and synchronized legacy comparison;
- walking, jogging, running, UNKNOWN decay, and body turns;
- clean third-person and freely orbitable follow view;
- clean first-person Free Scanning with body/camera independence;
- all debug visibility controls;
- missing/uncertain-state visualization;
- Pause & Decide at exactly 5.000 seconds;
- no browser console warnings or errors during the verification run.

The five-second `locomotion_before_after.mp4` demonstration contains 50 synchronized browser captures encoded at 10 FPS.

Automated validation passed: 51/51 viewer tests, 761/761 repository tests, and the production Vite build. The repository suite retained existing NumPy deprecation warnings in pitch-lock tests plus the expected corrupt-video fixture diagnostic; no test failed.

## Reproduce

```powershell
node scripts\audit_phase3d21_locomotion.mjs
cd viewer\tactical-3d
npm test
npm run build
npm run preview -- --port 4173
```

Open the synchronized comparison:

```text
http://127.0.0.1:4173/?camera=third&player=track%3A8&t=4.8&locomotion-compare=1
```

Run the full repository suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Outputs

- `unknown_motion_audit.json`: complete baseline and polished classification audit.
- `rigged_character_feasibility.json`: asset inventory and GLTF adoption gates.
- `performance_comparison.json`: browser rendering and memory observations.
- `movement_diagnostics.jpg`: synchronized diagnostics screenshot.
- `clean_first_person.jpg`: clean immersive training screenshot.
- `locomotion_before_after.mp4`: short synchronized demonstration.

All outputs are under `outputs/validation/phase3d21/` and previous validation results were not overwritten.
