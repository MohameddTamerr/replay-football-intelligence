# RE:PLAY CV 4.0 — Re-identification Evaluation Status

No independent physical-player identity evaluation can currently be reported. Available identity artifacts include the stage 5B candidate-crop/review preparation, temporal jersey evidence, track attributes, OSNet/kit features, and code-level identity evaluation helpers. There is no complete adjudicated physical-player ground-truth set across re-entry or camera cuts.

The existing stage 4 manual tracking gold file is limited and must not be treated as full-match identity truth. `outputs/sample_match/identity/track_attributes.json` records team/jersey hypotheses and provenance; jersey validation is explicitly pending. Re-ID associations remain proposals unless a reviewer adjudicates them against independent visual/roster evidence.

Required next evaluation: stratify same-team lookalikes, short occlusions, exits/re-entry, cuts, back/side views, hidden/blurred numbers, goalkeeper/referee cases, and simultaneous duplicate tracks. Report candidate precision/recall, IDF1, switches, fragmentation, and re-entry metrics only for reviewed frames with declared ignore/visibility rules. Include confidence intervals by source and keep one match/stadium held out.

Current values for physical-player association precision/recall, verified re-entry count, camera-cut identity accuracy, and jersey OCR improvement: **unavailable**.
