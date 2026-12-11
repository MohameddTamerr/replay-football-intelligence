# Experimental Ball Tracking Improvements

## Architecture

`ExperimentalBallTracker` is an opt-in, non-production component. It consumes all detector candidates and uses:

- per-frame image-to-pitch homographies as camera-motion compensation;
- detector confidence;
- bounded pitch-space speed;
- distance from the active temporal branch;
- player proximity as supporting evidence;
- penalty/centre-spot proximity as negative evidence, never an absolute ban;
- short multi-frame support for a stationary ball near a pitch marking.

It does not smooth detector positions. Detector-backed states are `OBSERVED`; a maximum five-frame constant-velocity bridge is `INFERRED`; later gaps are `MISSING`; rejected detector candidates remain visible as `REJECTED_FALSE_POSITIVE` with provenance.

Airborne state is not independently available. Every experimental ground coordinate therefore carries `ground_plane_assumption=true` and `airborne_ground_position_unverified=true`.

## Stationary-ball safeguards

A candidate on a penalty spot can be accepted when player interaction supports it or when a second nearby sample provides temporal support. Ordinary stationary balls away from markings remain valid. This avoids the unsafe rule “near a marking equals false.” If calibration is missing or invalid, marking proximity is not evaluated.

## Occlusion handling

After the last trusted observation, the tracker emits at most five `INFERRED` states with decaying confidence metadata. It then emits `MISSING`. The inference retains `observation_is_detector_backed=false`; it is never converted into an observed sample.

## Operational comparison

| State | Original 10 s | Experimental 10 s |
|---|---:|---:|
| Observed | 204 | 235 |
| Inferred | 14 | 15 |
| Missing | 32 | 0 |
| Rejected alternatives retained | unavailable | 7 |

Availability rises from 87.2% to 100% in this clip. This is **not a recall or accuracy improvement claim**: the additional detector-backed candidates require human validation, and the clip happens not to contain a long enough gap to reach `MISSING` under the experimental policy.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\run_cv_reliability_experiment.py
.\.venv\Scripts\python.exe scripts\cv_reliability_review_tool.py --summary
```

To record an independent decision after inspecting the source frame:

```powershell
.\.venv\Scripts\python.exe scripts\cv_reliability_review_tool.py `
  --set ball-frame-00600 --label FALSE_POSITIVE_MARKING `
  --reviewer "reviewer-name" --notes "Independent source-video review"
```

