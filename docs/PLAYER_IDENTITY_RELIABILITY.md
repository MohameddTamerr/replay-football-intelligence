# Player Identity Reliability

## Result

No additional duplicate physical players or identity switches are confirmed in this phase. The only supported correction remains the Phase 3D 1.2 pair `track:31` / `track:32`:

- 82 simultaneous frames;
- median bounding-box IoU 0.9585;
- median pitch separation 0.0424 m;
- high appearance agreement;
- original tracker IDs preserved in entity and per-sample provenance.

The experimental scenario starts from the non-destructive Phase 3D 1.2 copy. It contains 27 proposed physical entities, preserves `[31, 32]` as original IDs, and exposes their team-label conflict as `UNKNOWN`. Production tracking and the original 28-identity scenario remain unchanged.

## Unresolved relationships

Pairs `25/27`, `23/27`, and `29/33` remain unresolved because their overlap evidence is too short or semantically conflicting. Pairs `23/25` and `25/3` are treated as different players. No identity is merged by proximity alone.

The current exports lack complete detector-to-association costs, CMC transforms, jersey-number evidence, and independent physical-player labels. This prevents measuring identity-switch rate, re-entry recovery, or physical-player recall.

## Experimental identity contract

Each proposed entity can retain:

- `source_track_id` and `original_tracker_ids`;
- `proposed_physical_player_id`;
- `identity_confidence`;
- `identity_provenance`;
- per-sample `original_entity_id` and `reconciliation_status`.

Uncertain links remain separate. Identity confidence is evidence confidence, not roster identification confidence.

