# RE:PLAY Phase 3D 2.3 — Rigged Locomotion Quality & Performance Gate

## Decision

**Recommendation B: keep rigged rendering optional.** Do not make it the default. The 2.3 code adds distance-aware update tiers, focal-player priority, shared appearance materials, approximate directional fallbacks, and runtime foot-contact diagnostics. A prior 2.3 browser sample reached 60 FPS on the 9.96-second scenario. That measurement predates the final policy that retains rigged silhouettes for every quality tier, and the in-app browser became unavailable before final-build repeat testing. The stable 60 FPS and 22–26 actor gates therefore remain open.

The procedural renderer remains the default. Tracking, calibration, source scenarios, and player roots are unchanged.

## Audit of Phase 3D 2.2 evidence

The audit reviewed the existing isolated lab, same-scenario comparison, match, Third-Person, First-Person, and Pause & Decide recordings under `outputs/validation/phase3d22/`. Representative evidence:

| Recording-local time | Evidence | Visible finding |
|---|---|---|
| `rigged_locomotion_lab.mp4` 1.20 s | Walk pose | The authored walk articulates the full rig and reads more human than the old primitive figure. The selected asset still looks like a generic blue bodysuit character; the close view shows no football kit and no unmistakable football boot detail. |
| `rigged_locomotion_lab.mp4` 3.70 s | Run state | `RUN` is driven by `Jog_Fwd_Loop` at 5.4 m/s. Its bent-forward pose can read as a faster jog rather than a distinct run cycle. |
| `video_c_stop_turn_limit.mp4` | Stop/turn exercise | Stop blends to idle. The source pack has no authored turns, direction changes, strafes, or backpedal clip. |
| `video_e_match_reconstruction.mp4` | Match playback | The tracked root remains the world-position source; the short clip does not establish body-motion accuracy. |
| `video_f_third_person.mp4` | Close follow | Proximity makes generic clothing, foot contact, and the absence of football-specific turns more noticeable. |
| `video_g_first_person.mp4` | First-Person | Other rigs render around the focal camera; historical body/head orientation is still unsupported. |
| `video_h_pause_decide.mp4` | Frozen decision | Pause & Decide had previously been exercised with the rigged renderer. |

The Phase 2.2 lab ran at 8 FPS capture rate. Its timestamps are recording-local seconds, not scenario timestamps. This prevents a false claim that a particular lab frame corresponds to a source-video instant. The clips are useful for animation inspection but are not a synchronized, blinded quality study.

Ranked visible issues:

1. **Football character styling (high):** generic superhero bodysuit and bare-looking feet reduce football realism.
2. **Distinct run cycle (high):** run reuses the jog clip; increasing speed changes cadence but not the underlying motion.
3. **Foot planting (high, unresolved):** no independent sole-contact reference exists. The original vertical-only contact diagnostic did not show a reduction in measured stance drift; see below.
4. **Directional football motion (high):** no authored turn, strafe, or backpedal assets are present. Body heading remains only an approximation from tracking.
5. **Stopping/acceleration (medium):** available clips loop; stops crossfade into idle, while acceleration and deceleration are represented mainly by clip rate and crossfade.
6. **Tracking-driven irregularity (unclassified by appearance alone):** missing samples, identity uncertainty, calibration uncertainty, and coordinate jumps remain source-data issues. The animation does not hide or repair them.

## Directional motion and evidence boundary

The 43 included clips were inspected in Phase 2.2. They provide authored idle, walk, jog, and sprint clips but no independent run, turn, strafe, or backpedal clip.

Phase 2.3 offers clearly marked presentation fallbacks in the isolated lab:

| Requested state | Fallback | Meaning |
|---|---|---|
| TURN_LEFT / TURN_RIGHT | Idle with ±90° local orientation offset | Orientation-only visual cue; no turning animation is represented. |
| STRAFE_LEFT / STRAFE_RIGHT | Walk clip rotated ±90° | Rotated forward gait used as a rough visual approximation. |
| BACKPEDAL | Walk clip rotated 180° | Rotated forward gait used as a rough visual approximation. |

These fallbacks do not change the tracked root and are labeled `APPROXIMATE_*`. They are not historical facing, gaze, or direction recovery. Animation direction, approximate body heading, head direction, and first-person camera orientation remain distinct fields. Inferred or missing player samples continue to carry their observation state; no missing position is filled by this renderer.

## Foot contact experiment

The 2.3 character controller now detects a stance-like foot state from foot-bone height and vertical speed. It records stance frames, local stance drift per frame, penetration, hover, and visual correction. For HIGH quality only, it anchors a contacting foot and applies a damped planar visual offset plus a bounded vertical correction. The avatar host root remains tracking-owned and unchanged. This is a lightweight experimental lock, not full two-bone IK; the diagnostic foot bones are proxies and have no independent ground-truth contact labels.

Before planar anchoring was added, a short browser lab run reported 1.86 cm mean stance drift per frame without vertical stabilization and 2.08 cm with it. Those runs were separate samples with different stance-frame counts, so they are not a controlled before/after comparison. The vertical-only change did **not** establish improvement. Planar anchoring was added afterwards, but the browser became unavailable before the final build could be measured. Accordingly, foot-slide reduction is **not established** and the foot-contact gate remains open.

## Performance work

The 2.3 implementation adds:

- shared observed/inferred/team material variants;
- avatar shadow disabling outside HIGH;
- HIGH / MEDIUM / LOW update intervals of 1 / 2 / 3 render frames;
- automatic hysteresis around 12 m and 32 m from the selected player;
- selected focal player forced to HIGH and nearby actors prioritized by distance from that player;
- the same rigged silhouette across tiers to avoid geometry pops;
- asset load time, frame interval, JavaScript frame work, animation update time, renderer submission time, draw calls, triangles, JavaScript heap, visible rig count, quality-tier counts, and root error measurements where the browser exposes them.

The 2.3 AUTO browser sample before the final silhouette policy measured 60 FPS, 1.689 ms average animation-update work, 88 draw calls, 61,870 triangles, 76.0 MB JavaScript heap, and 0 m source-root error on a sampled 9.96-second playback window. The all-HIGH sample measured 60 FPS, 3.195 ms animation-update work, 68 draw calls, 86,786 triangles, and 83.0 MB JavaScript heap. Asset loading was 540 ms in that browser session. Phase 2.2 had earlier reported 41–55 FPS and 212–222 draw calls in full-pitch view. These are observational samples, not controlled hardware benchmarks.

The final policy now keeps rigged meshes at every level and changes animation update frequency and shadow work. That avoids swapping character geometry at LOD boundaries, but its final 22–26 actor FPS and motion quality have not been measured. `performance.memory` measures JavaScript heap only. GPU time, GPU memory, and stereo rendering were unavailable. The 29.96-second scenario contains 750 frames and up to 26 entities per frame; its data inventory is verified, but final interactive stress playback was not repeated.

## Validation status

| Gate | Status |
|---|---|
| Source root positions and tracking provenance | Pass by code path; previous browser sample had max root error 0.000000 m |
| 9.96-second authored avatar integration | Pass in prior browser sample; final AUTO policy needs recheck |
| 29.96-second continuous scenario | Scenario data inspected: 29,960 ms, 750 frames, 26 max simultaneous entities; final browser playback not retested |
| First-Person scanning and camera | Passed in Phase 2.2 and in prior 2.3 browser interaction; final build regression capture pending |
| Pause & Decide | Passed in Phase 2.2; final build regression capture pending |
| Foot-slide reduction | Not established; final contact-lock retest pending |
| Stable 60 FPS across full playback | Not established; a 60 FPS sample exists, not a sustained full-run test |
| Stereo / MR performance | Not tested; no headset or supported GPU timer query |
| Historical body orientation | Unsupported; never inferred from a smooth animation |

The browser helper reported that local browser use was disabled before final-build verification. This is why the final code state has no post-change browser recording or 29.96-second browser benchmark. Phase 3D 2.3 outputs preserve that boundary in `outputs/validation/phase3d23/quality_gate.json` and `performance_benchmark.json`.

## Test and launch commands

```powershell
cd C:\Users\user\Downloads\REPLAY\viewer\tactical-3d
npm test
npm run build
npm run dev -- --port 4173
```

Open the quality lab at `http://127.0.0.1:4173/locomotion-lab.html` and the real scenario at `http://127.0.0.1:4173/?rigged=1&avatar-quality=AUTO&camera=third&player=track%3A8&t=4.8`. The selector accepts `AUTO`, `HIGH`, `MEDIUM`, and `LOW`; `HIGH` is useful for close-up inspection. In AUTO, selection changes which player receives HIGH priority.

## Production-readiness recommendation

Choose **B: offer rigged rendering as an option**. The authored clips improve whole-body articulation, and the prior browser sample shows the renderer can reach 60 FPS in a short window. The final build still lacks a measured 22–26 actor stress result, controlled foot-slide reduction, football-specific directional clips, and independent visual review. Do not promote it to the default until those gates pass.

Next work should acquire a football-kit character and authored directional/run/stop set, add ground-contact markers or validated two-bone IK, compare foot drift on identical captured phases, then record the final 9.96- and 29.96-second A/B/C comparison on the reference desktop. VR/MR acceptance needs stereo hardware measurements; desktop FPS alone cannot establish readiness.
