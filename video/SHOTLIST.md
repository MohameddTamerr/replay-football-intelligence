# RE:PLAY submission shot list

**Delivery** `video/out/replay_submission.mp4` · 1920 × 1080 · 30 fps · H.264 · 2:45 · silent.

The submitted file uses the FFmpeg fallback. The Remotion render reached the 10-minute limit at 65%. Crossfades run for 0.4 seconds from each listed cut.

| Program time | Shot | Source file and edit |
| --- | --- | --- |
| 00:00–00:08 | Title and university credit | `video/index.jsx` and `video/public/replay-logo.png`, the supplied transparent wordmark. Credit supplied by the project team. |
| 00:08–00:24 | The coach sees the mistake | `data/test/sample_match.mp4`, source 00:00–00:16. |
| 00:24–00:40 | The player never gets the moment back | `data/test/sample_match.mp4`, source 00:14–00:30. |
| 00:40–00:54 | Match | `data/test/sample_match.mp4`, source 00:02–00:16. |
| 00:54–01:08 | Analyse | `outputs/validation/combined_best_pipeline/sample_match/side_by_side_tactical_2d.mp4`, source 00:00–00:14. The existing validation export pairs tracked broadcast footage with the projected pitch. |
| 01:08–01:16 | Recreate · orbit | `video/work/captures/orbit.mp4`, full shot. The live Three.js camera makes one rotation around source frame 22. |
| 01:16–01:22 | Recreate · push and heatmap | `video/work/captures/push.mp4`, full-frame shot. The camera pushes in for three seconds at frame 22, then cuts to the viewer’s actual position-occupancy card at 0.880 s. |
| 01:22–01:28 | Replay · player height | `video/work/captures/first-person.mp4`, full shot. Observed tracker P019 from 0.040 s with the viewer’s simulated assisted look. |
| 01:28–01:35 | Replay · half speed | `video/work/captures/replay-half.mp4`, full shot. The viewer plays the original broadcast window from 0.000 to 3.500 s at 0.5×. |
| 01:35–01:38.5 | Replay · normal speed | `video/work/captures/replay-normal.mp4`, the same source window at 1×. |
| 01:38.5–01:42 | Replay · passing option | `outputs/validation/stage_11/f022_decision_mistake_deep_audit.jpg`, existing top-down audit panel at decision frame 10. It marks the actual carry and the reference pass to P019. |
| 01:42–01:50 | Measure · position occupancy | `video/work/captures/push.mp4` from 00:03.2, then a hold on the existing heatmap and event marker. Occupancy covers the full clip. |
| 01:50–02:20 | Prototype evidence · four count-ups | `video/index.jsx` using the validation sources below. |
| 02:20–02:35 | Designed, still to build | `video/index.jsx`, sourced from `docs/PHASE3D15_COACH_INTELLIGENCE.md` and `replay/core/stage_catalog.py`. |
| 02:35–02:45 | Closing card | `video/index.jsx` and `video/public/replay-logo.png`. The demo link is a placeholder. |

## Evidence and limits

- **Event peak.** `outputs/sample_match/mistakes/decision_mistakes.jsonl` records `d_mistake_act_b_0001` at 880 ms with an actual drive and `opt_pass_t19` as the reference alternative. `outputs/sample_match/decisions/decision_opportunities.jsonl` distinguishes peak frame 22 from decision frame 10. The pass is a counterfactual option in the analysis.
- **Viewpoint.** `viewer/tactical-3d/public/data/sample_match_30s.json` contains observed P019 at the peak. The mistake actor P030 is unavailable there. The first-person shot uses P019 and the viewer’s assisted look, which simulates a camera direction.
- **773 Python tests.** `outputs/validation/cv41/test_results.json` records the passing full-suite run.
- **59 JavaScript tests.** `node --test --test-reporter=spec tests/*.test.mjs` in `viewer/tactical-3d`. The render verifies the current pass count.
- **30-second clip.** `viewer/tactical-3d/public/data/sample_match_30s.json` maps all 750 frames to the 30-second source. At 25 fps, the final source frame is stamped 29.96 s.
- **1,075 of 2,125 frames without calibration.** `outputs/validation/cv41/known_true_replay_fullspan/scenario_summary.json` identifies 1,075 calibration-unavailable frames in the 85-second `known_true_replay.mp4` run.

## Regenerate

Use the REPLAY workspace with the local viewer, exported scenarios, test clip, and validation artifacts. Install Node.js, Chrome and FFmpeg. Supply the original attached transparent wordmark as `replay-logo.png` in the repo root, or pass its path to the render command.

```powershell
npm.cmd install --prefix viewer/tactical-3d --save-dev --save-exact playwright@1.60.0
npm.cmd ci --prefix video
node scripts/record-viewer.mjs
node video/render.mjs ./replay-logo.png "C:/Program Files/Google/Chrome/Application/chrome.exe"
ffprobe -v error -show_entries stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames:format=duration,size -of json video/out/replay_submission.mp4
```

The Playwright originals and intermediate encodes stay under `video/work/`. The Remotion render copies only its input media to `video/public/`.

If Remotion is unavailable or its render exceeds 10 minutes, run `node video/render-fallback.mjs ./replay-logo.png`. The FFmpeg fallback uses the same shot sources and timed count-ups, with 0.4-second crossfades starting at the listed cuts.
