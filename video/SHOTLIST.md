# RE:PLAY submission shot list

The revised cut runs 2:45 at 1920 × 1080, 30 fps, silent H.264. It uses hard cuts. The original cut used the FFmpeg fallback after the full Remotion render reached its 10-minute limit. The revised cut uses Remotion for the graphics and HyperFrames for the player-selection chapter. FFmpeg packages the rendered sections and the source footage.

| Program time | Shot | Source |
| --- | --- | --- |
| 00:00–00:08 | Title and university credit | Remotion `recut-graphics.jsx` and supplied RE:PLAY wordmark |
| 00:08–00:14 | One broadcast angle | `data/test/sample_match.mp4`, 00:01–00:07 |
| 00:14–00:20 | Broadcast camera movement | `data/test/broadcast_replay_test.mp4`, 00:38–00:44 |
| 00:20–00:26 | Broadcast cut | `data/test/known_true_replay.mp4`, 00:25.6–00:31.6. The hard cut at 27.52 s is recorded in `outputs/known_true_replay_test/broadcast/camera_cuts.jsonl`. |
| 00:26–00:32 | Pitch calibration | `outputs/validation/stage_02/calibration_overlay.mp4`, 00:06–00:12 |
| 00:32–00:36 | Action spotting | `outputs/validation/stage_07/action_spotting_overlay.mp4`, 00:09–00:13 |
| 00:36–00:40 | Tactical reconstruction | `outputs/validation/combined_pipeline_v2/sample_match/tactical_minimap.mp4`, 00:22–00:26 |
| 00:40–00:46 | Match · source video | `data/test/sample_match.mp4`, 00:21–00:27 |
| 00:46–00:52 | Match · tracks and annotations | `outputs/validation/combined_pipeline_v2/sample_match/annotated.mp4`, 00:16–00:22 |
| 00:52–00:59 | Analyse · track projection | `outputs/validation/combined_best_pipeline/sample_match/side_by_side_tactical_2d.mp4`, 00:09–00:16 |
| 00:59–01:05 | Analyse · flagged carry | `outputs/validation/stage_11/mistake_context_overlay.mp4`, 00:00–00:06 |
| 01:05–01:13 | Recreate · tactical orbit | `video/work/captures/orbit.mp4`. The current viewer orbits the reconstruction at source frame 22. |
| 01:13–01:19 | Recreate · push and occupancy | `video/work/captures/push.mp4`. Push in at frame 22, then show the native occupancy panel at 0.880 s. |
| 01:19–01:28 | Select a player and change cameras | HyperFrames `video/work/viewer-chapter.mp4`, 00:00–00:09, sourced from `video/work/captures/select-player.mp4`. At source 8.840 s, the viewer selects P009, then P019, and switches to its third-person camera. |
| 01:28–01:35 | Third-person follow | HyperFrames `video/work/viewer-chapter.mp4`, 00:09–00:16, sourced from `video/work/captures/third-person.mp4`. The camera follows observed tracker P011 through a different part of the clip. |
| 01:35–01:41 | First-person replay | `video/work/captures/first-person.mp4`. P019 at eye height with simulated assisted look. |
| 01:41–01:45 | Compare the actual carry and passing option | `outputs/validation/stage_11/f022_decision_mistake_deep_audit.jpg`, cropped to its existing tactical radar. |
| 01:45–01:50 | Measure · change Coach Mode metric | `video/work/captures/coach-metrics.mp4`, 00:01–00:06. Occupancy, movement intensity, and observed ball proximity. |
| 01:50–01:55 | TactiCore companion project | `video/work/captures/tacticore.mp4`, 00:00–00:05. Real local TactiCore What-If screen for Liverpool, with observed values and scenario estimates. |
| 01:55–02:01 | Python test count | Remotion. `outputs/validation/cv41/test_results.json` records 773 passing Python tests. |
| 02:01–02:07 | JavaScript test count | Remotion. The render verifies 59 passing tests in `viewer/tactical-3d/tests/`. |
| 02:07–02:13 | Reconstructed clip length | Remotion. `viewer/tactical-3d/public/data/sample_match_30s.json` maps all 750 frames to the 30-second source. |
| 02:13–02:20 | Calibration limit | Remotion. `outputs/validation/cv41/known_true_replay_fullspan/scenario_summary.json` records 1,075 unavailable frames out of the 2,125 frames in the 85-second clip. |
| 02:20–02:35 | Three roadmap cards, five seconds each | Remotion. OpenXR orientation, mixed reality spatial anchors, and headset training, sourced from `docs/PHASE3D15_COACH_INTELLIGENCE.md` and `replay/core/stage_catalog.py`. |
| 02:35–02:40 | End on live tactical playback | `video/work/captures/tactical-play.mp4`, 00:01–00:06. |
| 02:40–02:45 | Closing wordmark and link placeholder | Remotion `recut-graphics.jsx` and supplied wordmark. |

At the event peak, the 30-second reconstruction has an observed position for P019. The mistake actor P030 has no sample at that frame. The audit shows a possible alternative pass, and the first-person camera simulates its look direction.

## Regenerate

The workspace needs the local viewer, exported scenarios, source clips, validation artifacts, and supplied wordmark. Use Node.js, FFmpeg, and Chrome. The HyperFrames chapter uses the locally installed Century Gothic Bold font.

```powershell
npm.cmd install --prefix viewer/tactical-3d --save-dev --save-exact playwright@1.60.0
npm.cmd ci --prefix video
node scripts/record-viewer.mjs
```

Run the TactiCore dashboard locally on port 8769, then capture its live What-If panel from the REPLAY workspace.

```powershell
node scripts/record-tacticore.mjs http://127.0.0.1:8769
New-Item -ItemType Directory -Force video/hyperframes/assets | Out-Null
Copy-Item video/work/captures/select-player.mp4,video/work/captures/third-person.mp4 video/hyperframes/assets
Copy-Item C:/Windows/Fonts/GOTHICB.TTF video/hyperframes/assets/century-gothic-bold.ttf
Copy-Item video/node_modules/gsap/dist/gsap.min.js video/hyperframes/assets/gsap.min.js
npx.cmd --yes hyperframes@0.10.32 render video/hyperframes --workers 4 --quality looks --strict -o video/work/viewer-chapter.mp4
node video/render-recut.mjs ./replay-logo.png "C:/Program Files/Google/Chrome/Application/chrome.exe"
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size -of json video/out/replay_submission.mp4
```
