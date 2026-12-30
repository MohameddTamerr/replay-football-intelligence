# RE:PLAY Phase 2A calibration repair

The reference is the five-clip SoccerNet GSR v1.3 run from RE:PLAY commit `bcc30b1adcbe461ec5e3600036bd78cb676a6fbf`. The original prediction and score directories are read-only inputs. This change adds an explicit shot-local calibration timeline that the existing pitch gate and game-state reconstructor can consume. Existing sparse calibration artifacts retain their prior behavior.

## Scope

- Pilot sequences are SNGS-021, SNGS-030, SNGS-042, SNGS-080, and SNGS-094.
- SNGS-052 and SNGS-059 were the first additional clips. A full-clip abstention on SNGS-052 prompted a safety refinement. SNGS-027 and SNGS-089 were reserved before that refinement was measured and form the fresh final check. These are clip-level checks on matches represented in the pilot. Only calibration is compared on the additional clips.
- The official evaluator, model weights, application configuration, UI, and database are preserved. The production repair receives video frames, existing keypoint calibration records, and detected cut indices. It does not receive SoccerNet annotations or the diagnostic oracle.
- All dataset files, predictions, overlays, and benchmark logs stay in ignored `runs/` directories.

## Protocol

Run from the RE:PLAY root. The Phase 1 prerequisites and official evaluator checkout are described in [the baseline README](../cv-baseline-v1/README.md).

```powershell
$py = '.\.venv\Scripts\python.exe'
$b = 'benchmarks/calibration-repair-v1'
$base = 'benchmarks/cv-baseline-v1/runs'
& $py "$b/adapter_audit.py" --output "$b/runs/adapter-audit-repro"
& $py "$b/prepare.py" --out "$b/runs/selective-repro"
& $py "$b/paired.py" --candidate "$b/runs/selective-repro" --out "$b/runs/paired-repro.json"
& $py "$b/rerun.py" --mode fixed-tracks --candidate "$b/runs/selective-repro" --run "$b/runs/repro-fixed"
& $py "$b/rerun.py" --mode full --candidate "$b/runs/selective-repro" --run "$b/runs/repro-full"
& $py -m pytest -q tests/test_shot_local_orientation.py tests/test_calibration_coordinates.py tests/test_gamestate.py tests/test_tracking.py
& $py benchmarks/cv-baseline-v1/fetch.py "$b/runs/dataset" --clips SNGS-052 SNGS-059 SNGS-027 SNGS-089
& $py "$b/holdout.py"
& $py "$b/prepare.py" --source-run "$b/runs/holdout-base" --out "$b/runs/holdout-candidate" --clip SNGS-052 --clip SNGS-059
& $py "$b/paired.py" --dataset "$b/runs/dataset" --base "$b/runs/holdout-base" --candidate "$b/runs/holdout-candidate" --out "$b/runs/holdout-paired.json" --clip SNGS-052 --clip SNGS-059
& $py "$b/holdout.py" --clip SNGS-027 --clip SNGS-089
& $py "$b/prepare.py" --source-run "$b/runs/holdout-base" --out "$b/runs/fresh-holdout" --clip SNGS-027 --clip SNGS-089
& $py "$b/paired.py" --dataset "$b/runs/dataset" --base "$b/runs/holdout-base" --candidate "$b/runs/fresh-holdout" --out "$b/runs/fresh-holdout-paired.json" --clip SNGS-027 --clip SNGS-089
```

The evaluation records conditional error on scored anchors, the same error on shared coverage, full-cohort success within 5 m, and the count and baseline error of newly unavailable anchors. An unavailable candidate counts as a miss in the full-cohort success measure. The official GS-HOTA prediction keeps its original labeled-frame denominator. Orientation flips chosen with label evidence are used only for diagnosis.
