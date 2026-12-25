# RE:PLAY five-minute submission

The cut runs 5:00 at 1920 × 1080, 30 fps, H.264. It opens with three synchronized views of frame 22. Each footage segment has a short explanation set directly over the image. Remotion provides the captions, opening graphics, cards, and count-ups. HyperFrames renders the player-picker and camera chapter. FFmpeg assembles the footage with hard cuts. The full-narration export reads all 41 English caption lines, timed to the shots in `video/narration.json`.

## Explainer opening and calibration cut

`video/out/replay_submission_explainer_cut.mp4` runs 5:00. These shots replace the first 14 seconds and the calibration and headset cards between 04:28 and 04:50 in the music version. Other program times follow the table below.

| Program time | Shot | Source |
| --- | --- | --- |
| 00:00–00:03.100 | Where would you pass? Broadcast into the recorded player view | First 3.100 s of `video/work/stronger-opening/hook-render.mp4` |
| 00:03.100–00:07.100 | Synchronized broadcast and 3D replay | `viewer/ui-b/media/sample_match_source.mp4` and `viewer/ui-b/media/match-tactical.mp4`, both from 0.880 s |
| 00:07.100–00:09 | Coach review | `video/work/captures/coach-source.mp4` |
| 00:09–00:11 | Player-height replay | `viewer/ui-b/media/match-first-person.mp4`, from 0.880 s |
| 00:11–00:14 | RE:PLAY title and university credit | Original title card at 00:05 in the earlier export |
| 04:28–04:34 | Calibration evidence with the missing-frame count | `data/test/known_true_replay.mp4`, source 01:16–01:22, and `outputs/validation/cv41/known_true_replay_fullspan/scenario_summary.json` |
| 04:34–04:42 | Calibration count and why it affects player positions | Still from the same source interval |
| 04:42–04:50 | Planned headset features | `docs/PHASE3D15_COACH_INTELLIGENCE.md` and `replay/core/stage_catalog.py` |

## Original five-minute cut

| Program time | Shot | Source |
| --- | --- | --- |
| 00:00–00:05 | One play, three views | Live captures `orbit.mp4`, `hero-third.mp4`, and `hero-first.mp4` from `video/work/captures/`. All use source frame 22 at 0.880 s. The player cameras use P019. |
| 00:05–00:08 | Title and university credit | Remotion `video/recut-graphics.jsx` |
| 00:08–00:14 | The problem · One play. One broadcast angle. | `data/test/sample_match.mp4`, source 00:01–00:07 |
| 00:14–00:20 | The problem · The camera follows the ball. | `data/test/broadcast_replay_test.mp4`, source 00:38–00:44 |
| 00:20–00:26 | The problem · A cut breaks spatial continuity. | `data/test/known_true_replay.mp4`, source 00:25.6–00:31.6 |
| 00:26–00:32 | The problem · The pitch has to be recovered. | `outputs/validation/stage_02/calibration_overlay.mp4`, source 00:06–00:12 |
| 00:32–00:36 | The problem · A coach can flag the moment. | `outputs/validation/stage_07/action_spotting_overlay.mp4`, source 00:09–00:13 |
| 00:36–00:40 | The problem · Give the player a way back into it. | `outputs/validation/combined_pipeline_v2/sample_match/tactical_minimap.mp4`, source 00:22–00:26 |
| 00:40–00:46 | Match · Start with the source broadcast. | `data/test/sample_match.mp4`, source 00:21–00:27 |
| 00:46–00:52 | Match · Track the entities through the play. | `outputs/validation/combined_pipeline_v2/sample_match/annotated.mp4`, source 00:16–00:22 |
| 00:52–00:58 | Computer vision · Detect players, officials, and the ball. | `outputs/validation/stage_03/detection_overlay.mp4`, source 00:02–00:08 |
| 00:58–01:04 | Computer vision · Build tracker and team identities. | `outputs/validation/stage_05/identity_overlay_fixed.mp4`, source 00:12–00:18 |
| 01:04–01:10 | Computer vision · Keep observed and inferred ball states visible. | `outputs/validation/ball_reliability_patch/ball_reliability_overlay.mp4`, source 00:09–00:15 |
| 01:10–01:16 | Broadcast analysis · Inspect a broadcast transition in context. | `outputs/validation/broadcast_transition_patch/cut_0013_temporal_proof.mp4`, source 00:06–00:12 |
| 01:16–01:22 | Broadcast analysis · Compare a replay candidate across camera views. | `outputs/validation/cross_view_replay_patch/known_true_replay_cross_view_temporal_proof.mp4`, source 00:03–00:09 |
| 01:22–01:29 | Analyse · Project the tracks onto a metric pitch. | `outputs/validation/combined_best_pipeline/sample_match/side_by_side_tactical_2d.mp4`, source 00:09–00:16 |
| 01:29–01:35 | Analyse · Inspect a flagged carry. | `outputs/validation/stage_11/mistake_context_overlay.mp4`, source 00:00–00:06 |
| 01:35–01:43 | Recreate · Tactical view · frame 22 at 0.880 s | `video/work/captures/orbit.mp4` |
| 01:43–01:49 | Push in, then fill the frame with occupancy | `video/work/captures/push.mp4` |
| 01:49–01:58 | Select a player and change camera | `video/work/viewer-chapter.mp4`, 00:00–00:09. The original `video/work/captures/select-player.mp4` shows P009, P019, and the native camera switch. |
| 01:58–02:05 | Follow P011 in third person | `video/work/viewer-chapter.mp4`, 00:09–00:16, from `video/work/captures/third-person.mp4`. |
| 02:05–02:10 | Player motion · Compare the two locomotion renders. | `outputs/validation/phase3d21/locomotion_before_after.mp4`, source 00:00–00:05 |
| 02:10–02:16 | Experimental motion lab · Inspect authored animation in isolation. | `outputs/validation/phase3d22/rigged_locomotion_lab.mp4`, source 00:00–00:06 |
| 02:16–02:19 | Experimental motion lab · Review the run-to-sprint transition. | `outputs/validation/phase3d22/video_b_run_sprint.mp4`, source 00:00–00:03 |
| 02:19–02:21 | Experimental motion lab · Compare procedural and rigged playback. | `outputs/validation/phase3d22/video_d_procedural_vs_rigged.mp4`, source 00:00–00:02 |
| 02:21–02:23 | Experimental motion lab · Flag unsupported turn animations. | `outputs/validation/phase3d22/video_c_stop_turn_limit.mp4`, source 00:0.5–00:2.5 |
| 02:23–02:29 | Replay · First person · P019 at player height | `video/work/captures/first-person.mp4` |
| 02:29–02:41 | Player training · Pause the play and record a decision. | `video/work/captures/decision-training.mp4` |
| 02:41–02:50 | Player training · Compare assisted look with other camera modes. | `outputs/validation/phase3d13_gaze/browser_demo/gaze_modes_browser_demo.mp4`, source 00:03–00:12 |
| 02:50–03:00 | Player training · Review a desktop scanning exercise. | `outputs/validation/phase3d14_head_scanning/browser_demo/scanning_experiences_demo.mp4`, source 00:01–00:11 |
| 03:00–03:08 | Player training · Send a selected moment from Coach Mode to training. | `outputs/validation/phase3d15/browser_demo/phase3d15_coach_training_demo.mp4`, source 00:02–00:10 |
| 03:08–03:12 | Replay · Compare the carry with the proposed pass. | `outputs/validation/stage_11/f022_decision_mistake_deep_audit.jpg`, cropped to the existing tactical radar |
| 03:12–03:17 | Measure · Switch the analysis without leaving the clip. | `video/work/captures/coach-metrics.mp4` |
| 03:17–03:29 | Coach review · Inspect a candidate and its evidence. | `video/work/captures/coach-review.mp4` |
| 03:29–03:37 | Coach review · Keep coach interpretations separate from observations. | `video/work/captures/coach-annotation.mp4`, a native draft created in the recording session |
| 03:37–03:45 | Coach review · Reopen the same moment in source video and 3D. | `video/work/captures/coach-source.mp4` |
| 03:45–03:53 | Coach review · Check how much of the clip supports the analysis. | `video/work/captures/coach-coverage.mp4` |
| 03:53–03:58 | Companion project · TactiCore · Compare observed play with a what-if scenario. | `video/work/captures/tacticore.mp4` |
| 03:58–04:04 | Calibration validation · This interval has pitch calibration. | `data/test/known_true_replay.mp4`, source 01:05–01:11 |
| 04:04–04:10 | Calibration validation · Calibration is unavailable in this interval. | `data/test/known_true_replay.mp4`, source 01:16–01:22 |
| 04:10–04:16 | 773 Python tests | Remotion `video/recut-graphics.jsx` using `outputs/validation/cv41/test_results.json` |
| 04:16–04:22 | 59 JavaScript tests | Remotion `video/recut-graphics.jsx` using `viewer/tactical-3d/tests/` |
| 04:22–04:28 | 30-second clip reconstructed end to end | Remotion `video/recut-graphics.jsx` using `viewer/tactical-3d/public/data/sample_match_30s.json` |
| 04:28–04:35 | 1,075 of 2,125 frames without calibration | Remotion `video/recut-graphics.jsx` using `outputs/validation/cv41/known_true_replay_fullspan/scenario_summary.json` |
| 04:35–04:40 | OpenXR headset orientation | Remotion `video/recut-graphics.jsx` using `docs/PHASE3D15_COACH_INTELLIGENCE.md` and `replay/core/stage_catalog.py` |
| 04:40–04:45 | Mixed reality spatial anchors and boundaries | Remotion `video/recut-graphics.jsx` using `docs/PHASE3D15_COACH_INTELLIGENCE.md` and `replay/core/stage_catalog.py` |
| 04:45–04:50 | Headset-based decision training | Remotion `video/recut-graphics.jsx` using `docs/PHASE3D15_COACH_INTELLIGENCE.md` and `replay/core/stage_catalog.py` |
| 04:50–04:55 | One play, from the broadcast to the pitch | `video/work/captures/tactical-play.mp4` |
| 04:55–05:00 | Closing wordmark | Remotion `video/recut-graphics.jsx` |

## Evidence boundaries

- The full-match material here is evidence from short source windows. The verified continuous reconstruction uses all 750 frames of the 30-second sample. The 85-second validation has 1,075 unavailable calibration frames.
- At the Stage 11 event peak (frame 22 at 0.880 s), P019 is observed and mistake actor P030 has no reconstructed sample. The audit marks a proposed pass. The player-height shot uses P019 and a simulated camera direction.
- Pause & Decide records unscored practice choices. The 5.000 s training freeze is a separate exercise. Free scanning records user-controlled camera orientation, and the viewer preserves its uncertainty disclosure.
- The motion lab shows experimental authored animation. The underlying reconstructed player trajectories are unchanged. Unsupported moves remain flagged.
- The two calibration windows use source footage from `known_true_replay.mp4`. The accepted rows in `outputs/validation/cv41/known_true_replay_fullspan/calibration_timeline.jsonl` cover source 65–71 s and omit the displayed 76–82 s interval.
- TactiCore is shown as a companion project. Its What-If comparison is a historical model scenario.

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
node video/render-recut.mjs ./replay-logo.png "C:/Program Files/Google/Chrome/Application/chrome.exe" --showcase
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size -of json video/out/replay_submission.mp4
```

For the narrated export, install `kokoro-onnx` and `soundfile` in your Python environment, then supply the Kokoro ONNX model and its matching voice library. The mix keeps the original video stream and adds English AAC audio.

```powershell
python video/synthesize-narration.py path/to/kokoro-v1.0.int8.onnx path/to/voices-v1.0.bin
node video/mix-narration.mjs
```
