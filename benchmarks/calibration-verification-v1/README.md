# Phase 2B independent calibration verification

[Locked split and acceptance rule](split.json). The original five clips and SNGS-027 are development cases. SNGS-025, SNGS-050, and SNGS-086 are locked clip-level validation in matches already represented in the pilot. The verifier receives video and cached calibration records. The labeled line audit is diagnostic and separate.

Phase 2B is opt-in. It compares same-shot, image-registered observed direct fits using independently extracted white paint, visible nonparallel Hough segments and their junctions, the halfway mark, center circle, penalty and goal areas, goal lines, and arcs. Goal mouths are represented by their ground-plane markings. Vertical posts are outside the homography model. The previous Phase 2A pose is scored as another proposal on equal terms. The verifier abstains when image evidence is insufficient or when materially different poses score similarly. It transports verified poses for at most 0.48 seconds within intact registration chains. It cannot infer absolute orientation if only a single self-consistent wrong hypothesis is present or mathematically symmetric assignments fit equally well without an orientation cue.

## Reproduce

From the RE:PLAY root, using the frozen artifacts from [Phase 2A](../calibration-repair-v1/README.md):

```powershell
$py = '.\.venv\Scripts\python.exe'
$b = 'benchmarks/calibration-verification-v1'
& $py benchmarks/cv-baseline-v1/fetch.py "$b/runs/dataset" --clips SNGS-025 SNGS-050 SNGS-086
& $py "$b/input.py"
& $py "$b/verify.py" --set development
& $py "$b/verify.py" --set locked
& $py "$b/score.py" --candidate "$b/runs/candidate-with-prior" --run "$b/runs/repro-with-prior"
& $py "$b/render.py"
& $py -m pytest -q tests/test_geometry_verification.py tests/test_shot_local_orientation.py
```

Use a fresh output folder if repeating verification with `--out`, and pass the same folder to scoring as `--candidate`. The controlled official GS-HOTA comparison uses the original five clips with frozen Stage 4 and 5 predictions. Additional clips use the unchanged learned calibration worker only, so their GS-HOTA is unavailable. The calibration scorer reports conditional, common-reference, and full-cohort results. The latter counts UNKNOWN as a miss. Review the [SNGS-027 audit](audit_027.md) for the exact failure and labeled overlays.
