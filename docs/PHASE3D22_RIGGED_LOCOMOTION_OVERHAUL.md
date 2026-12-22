# RE:PLAY Phase 3D 2.2 — Rigged Locomotion Overhaul

## Outcome

Phase 3D 2.2 adds an **experimental**, opt-in rigged-human renderer and an isolated locomotion lab without changing production detection, tracking, calibration, source timestamps, or Game State coordinates. It is a material visual prototype, but it is **not ready to replace the procedural renderer by default**.

The implementation successfully provides a real skinned humanoid, authored skeletal idle/walk/jog/sprint clips, AnimationMixer crossfades, speed-bounded playback, exact source-root ownership, team colors, and compatibility with Tactical, Third-Person, First-Person, and Pause & Decide views. The full quality gate remains open because the selected free animation subset has no authored turn, strafe, or backpedal clips; the character is a generic superhero bodysuit rather than a football-kit asset; foot stabilization is not two-bone IK; and full-pitch performance did not sustain 60 FPS.

## Root-cause animation report

| Symptom | Primary class | Evidence | Phase 2.2 treatment |
|---|---|---|---|
| Toy-like proportions and motion | Character geometry + animation | Phase 2.1 uses code-built primitives and sinusoidal joint poses | Real skinned humanoid and authored clips |
| Stiff torso and weak weight transfer | Animation | Procedural pose exposes only a small hand-authored joint set | Authored whole-skeleton transforms |
| Apparent foot sliding | Foot contact + gait timing + tracking | World root is driven by observed travel while procedural cadence is only approximate; noisy velocity can change rate | In-place clips, bounded speed scaling, visual foot-height correction; lateral locking remains unimplemented |
| Abrupt gait presentation | Movement-state estimation + animation | Threshold transitions and unreliable samples can change state; Phase 2.1 blending reduced but did not eliminate visual artifacts | 0.22 s AnimationMixer crossfades and safe idle for unreliable estimates |
| Implausible facing | Body-orientation + tracking | Heading is inferred from motion and has no historical body-pose ground truth | Existing rate-limited approximate heading retained and labeled approximate |
| Jerky travel or teleport-like motion | Tracking/calibration | Source trajectories contain missing, ambiguous, or geometrically unstable samples | Not concealed or rewritten; diagnostics and UNKNOWN provenance remain authoritative |
| Defects look larger in follow view | Camera/rendering | A close camera magnifies limb, contact, and heading discontinuities | Rigged close-up inspection added; no camera-facing correction |
| High UNKNOWN count | Evidence quality + classification | Phase 2.1 audit: 7,668 state limitations, 141 unreliable velocity, 108 identity ambiguity, 7 calibration instability; stricter total 8,042 | Thresholds unchanged; uncertain trajectory uses safe idle rather than fabricated locomotion |

The main cause of unnatural walking was the procedural representation and gait model. Gait timing, uncertain/noisy tracking, approximate body orientation, and the close follow camera compounded it. Tracking was not the sole cause and has not been altered.

## Asset and license assessment

Selected prototype assets:

- `Superhero_Male_FullBody` from Quaternius Universal Base Characters Standard: one skinned humanoid, 14,318 triangles, 65/65 animation bones matched.
- `UAL1_Standard.glb` from Quaternius Universal Animation Library Standard: 43 clips, loaded as an in-place source; runtime strips root-position tracks defensively.
- Bundled `LICENSE-CHARACTER.txt` and `LICENSE-ANIMATIONS.txt` declare CC0 1.0. The audit records exact SHA-256 hashes.

The assets are suitable for a redistributable commercial prototype under CC0, but the selected character is not a production football-kit model. The animations are genuine authored skeletal clips. Motion-capture provenance was not established, so this report does not call them motion-captured.

Supported authored mapping:

| RE:PLAY state | Clip | Status |
|---|---|---|
| IDLE | `Idle_Loop` | available |
| WALK | `Walk_Loop` | available |
| JOG | `Jog_Fwd_Loop` | available |
| RUN | `Jog_Fwd_Loop` with bounded rate | approximate; no distinct run clip |
| SPRINT | `Sprint_Loop` | available |
| STOP | crossfade to `Idle_Loop` | approximate; no authored stop clip |
| TURN_LEFT / TURN_RIGHT | — | unavailable |
| STRAFE_LEFT / STRAFE_RIGHT | — | unavailable |
| BACKPEDAL | — | unavailable |

Unsupported directional states are shown as N/A in the lab and use a safe idle fallback. They are not synthesized or presented as completed historical motion.

## Implementation

- `src/riggedLocomotion.js`: GLTF loading, SkeletonUtils cloning, clip sanitization, AnimationMixer actions, crossfades, speed scaling, engine-neutral state export, and bounded visual foot-height correction.
- `locomotion-lab.html` + `src/locomotionLab.js`: tracking-independent synthetic single-character lab with explicit evidence boundaries and diagnostics.
- `src/main.js`: opt-in `?rigged=1` match integration, one mixer per clone, preserved tracker roots, team colors, focal-avatar exclusion in First-Person, performance counters, and renderer comparison controls.
- `scripts/audit_phase3d22_assets.mjs`: deterministic model, rig, clip, license, and root-channel audit.

Root motion never owns match translation. The source Game State sample sets the avatar container position; imported root translation tracks are stripped. Measured maximum root-position deviation was `0.000000 m`.

Foot stabilization is deliberately limited. It measures the two foot bones and applies at most ±0.07 m of damped **visual vertical** correction inside the avatar container. It does not change the tracked root. It is not stance locking, stride warping, or two-bone IK, and lateral foot drift was not independently measured.

## Engine-neutral animation state

`replay.rigged-animation-state.v1` exposes:

- entity identity and timestamp;
- source, render-root, and world position;
- requested and presentation motion states;
- motion speed, confidence, uncertainty, and UNKNOWN causes;
- approximate body heading, separate from head/camera direction;
- clip identifier, normalized playback phase, and playback rate;
- tracking and animation provenance;
- explicit root-motion, foot-contact, and historical-pose limitations.

The contract contains no Three.js object references and can be mapped to Unity, OpenXR, VR, or MR renderers. No headset, spatial-anchor, or physical-boundary integration is claimed.

## Validation results

| Check | Result |
|---|---|
| Skeleton compatibility | 65 animated bones matched; 0 missing |
| Authored clips discovered | 43 |
| Character complexity | 14,318 triangles |
| Match root preservation | 0.000000 m maximum measured error |
| Simultaneous real-scenario avatars | 25 visible |
| Third-Person sample | 45.0 FPS, 76 draw calls, 99,492 triangles, 61.4 MB JS heap |
| Full-pitch samples | 41–55 FPS, 212–222 draw calls, 319,058–333,526 triangles, 65.5–92.8 MB JS heap |
| JavaScript viewer tests | 56 passing |
| Python repository tests | 761 passing; 450 existing NumPy deprecation warnings in pitch-lock tests |

`performance.memory` exposes JavaScript heap, not GPU memory. These browser readings are observational and not a controlled cross-device benchmark. The full-pitch 60 FPS target was not met consistently, so optimization is required before default enablement.

Browser verification covered the isolated lab, Tactical view, Third-Person follow, First-Person with the focal body hidden, surrounding animated players, and Pause & Decide. The A–H recording set is indexed in `outputs/validation/phase3d22/visual_acceptance.json`. There was no blinded coach/player study and no historical body-pose ground truth; visual improvement is therefore a prototype assessment, not an accuracy claim.

## Reproducible commands

```powershell
cd C:\Users\user\Downloads\REPLAY\viewer\tactical-3d
npm install
npm run dev -- --port 4173
```

Open:

- `http://127.0.0.1:4173/locomotion-lab.html`
- `http://127.0.0.1:4173/?rigged=1&camera=third&player=track%3A8&t=4.8`

Validation:

```powershell
cd C:\Users\user\Downloads\REPLAY
node scripts\audit_phase3d22_assets.mjs
cd viewer\tactical-3d
npm test
npm run build
cd ..\..
.\.venv\Scripts\python.exe -m pytest -q
```

## Final questions

1. **What caused the unnatural walking?** Primitive geometry, sinusoidal partial-body poses, approximate cadence/stride matching, no robust planted-foot solver, and uncertain source motion together produced the toy-like result.
2. **Which issue dominated?** Procedural character/animation quality dominated; gait timing, tracking noise, approximate facing, and camera proximity compounded it.
3. **Which model was selected?** Quaternius `Superhero_Male_FullBody` from Universal Base Characters Standard, recolored by team.
4. **What licenses apply?** The bundled character and animation licenses are CC0 1.0; hashes and copied license text are in the audit output and asset directory.
5. **Are motions authored or motion-captured?** They are authored skeletal animation clips. Motion-capture provenance is unknown and is not claimed.
6. **Does the isolated character move naturally?** Forward idle/walk/jog/sprint motion is substantially more human-like than the procedural baseline. The full requested natural-football-motion gate is not met because directional/stop clips and IK are incomplete.
7. **Is foot sliding reduced?** Vertical grounding is more stable and in-place clips avoid double root motion. Lateral planted-foot sliding was not quantified, so a general reduction claim is unsupported.
8. **Are movement and animation synchronized?** Playback rate is bounded against reconstructed ground speed and transitions crossfade. It is an approximate visual synchronization, not historical pose recovery.
9. **Are positions preserved?** Yes; measured root deviation is 0 m and the animation cannot drive world translation.
10. **Does Third-Person look better?** Browser evidence shows a human-like rig and whole-body authored gait instead of primitives. This is a visual prototype result, not an independent perceptual score.
11. **Are surrounding First-Person players naturally animated?** They use the same rigged system and are visibly articulated; directional limitations and uncertainty remain.
12. **What happens in UNKNOWN states?** The tracked root/provenance remain visible; the animation falls back safely to idle and states that historical pose is unsupported.
13. **How many simultaneous characters were tested?** 25 visible rigged characters in the real 9.96-second scenario.
14. **Measured FPS and memory?** 45 FPS/61.4 MB JS heap in one Third-Person sample; 41–55 FPS/65.5–92.8 MB JS heap in full-pitch samples. GPU memory was unavailable.
15. **Unity/VR/MR compatible?** The data contract and root/animation separation are engine-neutral. Actual Unity/OpenXR/MR integrations are future work.
16. **What prevents historical body-motion accuracy?** No body/head pose ground truth, a broadcast-view tracking source, identity and calibration uncertainty, missing observations, no per-player skeleton inference, and no evidence for exact gait phase or foot contacts.
17. **What next?** Acquire a verified football-kit humanoid and complete directional/stop clips; add contact markers, stride warping, and real two-bone IK; build 2D blend spaces and better evidence-aware facing; add LOD/material sharing; then run blinded coach/player review against synchronized source footage.

## Quality-gate decision

**EXPERIMENTAL INTEGRATION ONLY.** Keep the existing procedural renderer as the default. Enable the rigged path deliberately via the UI or `?rigged=1` until clip coverage, football-specific appearance, IK/contact quality, performance, and independent visual review meet the replacement gate.
