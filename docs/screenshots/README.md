# One play, three views

What changes when you stop watching the broadcast and step onto the pitch? These three captures show the same reconstructed play at **0.880 s (source frame 22)**. The [30-second scenario](../../viewer/tactical-3d/public/data/sample_match_30s.json) comes from `data/test/sample_match.mp4`.

## 1. See the shape of the play

[![Overhead reconstruction with a position-occupancy panel](01_tactical.png)](01_tactical.png)

The overhead Three.js view shows the team shape around the play. The Coach Mode panel marks P019's position at the selected instant.

## 2. Follow the player's movement

[![Position-occupancy heatmap with P019's path and observation legend](02_heatmap.png)](02_heatmap.png)

The occupancy cells summarize where P019 spent time across the clip. The path, observation legend, and marker let you compare that overall pattern with the position at frame 22.

## 3. Look from player height

[![Reconstructed eye-level view from player P019](03_first_person.png)](03_first_person.png)

P019 is the reference passing option in the Stage 11 analysis. This camera uses P019's observed position and the viewer's simulated body heading. The reconstruction has no P030 sample at frame 22, so an eye-level view from the player who made the decision would require a verified position for that instant. The viewer also flags the missing ball sample.

**Why this frame?** Frame 22 is the event peak for Stage 11 mistake `d_mistake_act_b_0001`. The analysis used frame 10 for the decision itself. [Decision records](../../outputs/sample_match/mistakes/decision_mistakes.jsonl)

## Regenerate the PNGs

Install Google Chrome and place the original `sample_match.mp4` at `data/test/sample_match.mp4`. The [capture script](../../scripts/capture-screenshots.mjs) checks the file hash against the bundled scenario. From the repository root in Windows PowerShell, run:

```powershell
npm.cmd ci --prefix viewer/tactical-3d
node scripts/capture-screenshots.mjs docs/media/replay-wordmark.png
```

Each PNG is **3840 × 2160**, captured from the running viewer at a 1920 × 1080 viewport with device scale factor 2.

[Watch the same play in the demo](https://www.youtube.com/watch?v=22JeDOkJAJc&t=95s) · [Project overview](../../README.md)
