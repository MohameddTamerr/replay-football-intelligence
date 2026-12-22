# RE:PLAY CV 4.0 — Persistent Player Identity

## Reusable components

The repository has shot-local tracker IDs in `replay/tracking/`, an experimental `PlayerIdentityManager` and pipeline in `replay/identity/`, team/kit classifiers, temporal jersey-number aggregation, cached appearance features, and an evaluation/review workflow. Existing output keeps the original tracker ID distinct from a proposed identity in the continuous runner.

## Integrity boundaries

- Tracker ID is not a jersey number or a verified match player.
- Similar kit color and generic person Re-ID embeddings are weak identity evidence among teammates.
- Team classification can veto incompatible candidate links but cannot identify a roster player.
- A jersey assignment should contribute only when its temporal evidence is reviewed/strong; existing Stage 5 jersey review remains pending.
- Simultaneous overlapping tracks must not be merged. Camera cuts are not continuity evidence.
- No reviewed roster/identity ground truth is currently available to count independently verified associations.

`PlayerIdentityManager` is experimental and currently contains automatic merge rules based on gaps, appearance, kit, team, jersey, and spatial feasibility. Until its candidate decisions are evaluated against reviewed identities, treat its output as proposed/unverified. Keep ambiguous/unknown states rather than forcing a merge.

## CV 4.0 target output

Preserve `original_tracker_id`, `tracklet_id`, match-scoped proposed `physical_player_id`, team evidence, jersey evidence, status (`VERIFIED`, `HIGH_CONFIDENCE`, `PROVISIONAL`, `AMBIGUOUS`, `UNKNOWN`), confidence provenance, and append-only identity history. Cross-cut candidate associations must never become a continuous trajectory or be labeled verified without independent evidence.

## Current evaluation

Independent physical-player IDF1, re-entry precision/recall, and camera-cut identity accuracy are **unavailable**. Existing descriptive reappearance/recovery counts and appearance similarity are tracker diagnostics, not verified physical identity measures. The existing sample-match metadata reports 192 track IDs in 30 seconds, several suspected jump events, and jersey review pending; none establishes a count of successfully re-identified physical players.
