# Phase 3D 1.2 — Reconstruction Comparison

## Non-destructive experiment

The experiment compares the byte-traceable original scenario with a separate corrected copy. Production tracking, calibration, and the original scenario are unchanged.

| Metric | Original | Experimental corrected | Delta |
|---|---:|---:|---:|
| Catalog entities | 28 | 27 | −1 duplicate record |
| Entity samples | 5,528 | 5,446 | −82 simultaneous duplicate samples |
| Entity-slot coverage | 78.971% | 80.681% | +1.710 percentage points |
| Movement triggers >12 m/s | 85 | 85 | 0 |
| Confirmed duplicate pairs resolved | 0 | 1 | +1 |

The higher coverage rate uses the corrected 27-entity physical-trajectory denominator. It is not an identity-accuracy metric. The movement count does not improve because no uncertain trajectory point was deleted, smoothed, or reprojected.

## Applied correction

Only `track:31` and `track:32` were reconciled. When both occur in one frame, the corrected copy retains one deterministic observed sample. When only one occurs, it continues the proposed physical trajectory. Original tracker IDs and sample provenance remain available. The contradictory team labels are preserved as `UNKNOWN`.

## Regressions and unresolved risks

- No new overlap or coordinate interpolation was introduced.
- Coordinate axes, timestamps, video mapping, and homographies are unchanged.
- The correction could still be wrong without independent identity ground truth, despite strong duplicate-record evidence.
- Team attribution for the proposed identity becomes intentionally unknown.
- All 85 motion triggers remain for review.
- Three duplicate candidates remain ambiguous and separate.

![Original and experimental trajectories](../outputs/validation/phase3d12/visuals/before_after_track31_32.png)

Artifacts:

- `outputs/validation/phase3d12/original_scenario.json`
- `outputs/validation/phase3d12/experimental_corrected_scenario.json`
- `outputs/validation/phase3d12/comparison.json`
- `outputs/validation/phase3d12/audit_summary.json`

The browser viewer can switch between Original and Experimental corrected scenarios while preserving the synchronized source video and playback controls.
