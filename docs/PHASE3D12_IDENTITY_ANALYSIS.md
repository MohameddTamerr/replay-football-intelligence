# Phase 3D 1.2 — Tracking Identity Analysis

## Evidence and claim boundary

This audit covers the 28 tracker identities in the synchronized 250-frame scenario. It uses source-video pixels, frame-level bounding boxes, team labels, pitch trajectories, and temporal overlap. The scenario export does not contain detection IDs, tracker cost matrices, Re-ID embeddings, or association-history events; those fields are null or empty. Appearance scores below are non-biometric HSV torso-histogram comparisons and cannot establish identity alone.

Tracker IDs remain distinct from proposed physical-player IDs. No production artifact was overwritten.

## Six candidate pairs

| Pair | Temporal evidence | Median box IoU | Median pitch gap | Team labels | Decision |
|---|---:|---:|---:|---|---|
| 31 / 32 | 82 overlapping frames, F122–F244 | 0.9585 | 0.0424 m | B / A conflict | **A — same physical player represented twice**, high confidence |
| 23 / 25 | 229 overlapping frames | 0.0000 | 10.2702 m | B / A | **B — different players**, high confidence |
| 25 / 3 | 243 overlapping frames | 0.0000 | 2.3608 m | A / B | **B — different players**, high confidence |
| 25 / 27 | 7 overlapping frames | 0.4498 | 0.6106 m | A / B | **C — insufficient evidence** |
| 23 / 27 | 7 overlapping frames | 0.4048 | 1.0226 m | B / B | **C — insufficient evidence** |
| 29 / 33 | 2 overlapping frames | 0.8030 | 0.1204 m | referee / referee | **C — insufficient evidence** |

### Track 31 / 32 conclusion

The pair has sustained near-identical image boxes, pitch coordinates, and source pixels. Representative appearance similarity is 1.0, median IoU is 0.9585, and 58.54% of overlap frames satisfy both IoU ≥0.95 and pitch separation ≤0.10 m. Their opposite team labels are therefore contradictory metadata rather than evidence for two people. This confirms a duplicate reconstruction record with high confidence. It does not supply a roster identity.

### Why the other pairs were not merged

Pairs 23/25 and 25/3 coexist for nearly the full clip on separate trajectories. Their brief close approaches triggered the coarse candidate detector, but full-overlap evidence shows different players. The three ambiguous pairs have only 2–7 useful overlap frames or moderate boxes. Spatial proximity and kit similarity are insufficient for merging.

## Experimental identity proposal

The corrected copy replaces simultaneous records 31 and 32 with `proposal:physical:31-32`. Every selected sample retains `original_entity_id`; the entity retains `original_tracker_ids: [31, 32]`, confidence 0.97, and evidence provenance. Because the source team assignments conflict, the proposal's team is `UNKNOWN` rather than guessing.

No disjoint tracklet link passed the conservative link gate requiring non-overlap, ≤120 ms gap, ≤1.5 m displacement, ≥0.85 appearance similarity, and compatible team and role.

![Duplicate-pair source evidence](../outputs/validation/phase3d12/visuals/duplicate_pair_evidence.png)

Machine-readable evidence: `outputs/validation/phase3d12/identity_analysis.json`.
