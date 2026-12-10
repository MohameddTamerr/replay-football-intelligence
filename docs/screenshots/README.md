# RE:PLAY proposal screenshots

All three captures use the 30-second test clip `data/test/sample_match.mp4` and the viewer's `sample_match_30s.json` reconstruction. The selected moment is **0.880 s, source frame 22**, the event peak for Stage 11 decision mistake `d_mistake_act_b_0001` in `outputs/sample_match/mistakes/decision_mistakes.jsonl`. The upstream analysis used frame 10 for the decision itself.

| File | What the viewer shows at the selected moment |
| --- | --- |
| `01_tactical.png` | The overhead Three.js reconstruction alongside the live Coach Mode position-occupancy heatmap, with P019's position marked at 0.880 s. |
| `02_heatmap.png` | The same P019 heatmap in focus, with its trajectory, observation legend, and selected-moment marker. The occupancy cells summarize the clip. |
| `03_first_person.png` | P019's reconstructed eye-level view at frame 22, oriented by the viewer's approximate body-heading mode. |

P019 has an observed position at the event peak, and Stage 11 lists track 19 as its reference passing alternative. The continuous reconstruction has no sample for the mistake actor, P030, at frame 22. An actor-eye view would need a verified reconstruction sample for P030 at that frame. The viewer reports the missing ball sample and labels the camera heading as simulated.

## Regenerate

Use the REPLAY workspace with the current `viewer/tactical-3d` source and the test clip present. The viewer and its exported scenario were local to this workspace when these screenshots were made, so a bare checkout of the capture commit needs those inputs restored. Install Google Chrome and run these commands from the repo root. Save the supplied standalone transparent PNG wordmark as `replay-logo.png` in the repo root for the second command.

```sh
npm install --prefix viewer/tactical-3d --save-dev --save-exact playwright@1.60.0
node scripts/capture-screenshots.mjs ./replay-logo.png
```

The script also accepts an absolute path to the supplied wordmark. It launches the viewer locally, verifies the source clip hash, and saves 3840 × 2160 PNGs from a 1920 × 1080 viewport at device scale factor 2. The capture layout uses the viewer's dark theme and existing rendered panels, with the supplied logo shown in white.
