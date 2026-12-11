# Phase 3D 1.2 — Conclusions and Next Steps

## Final answers

1. **How many duplicate IDs were confirmed?** One pair of duplicate reconstruction records was confirmed with high confidence.
2. **Were track 31 and track 32 the same player?** The available frame evidence strongly supports yes: they are two tracker records on the same physical image target. This is not a roster-identity claim.
3. **What caused the 85 movement anomalies?** Four are calibration/projection-dominant candidates, four are localization-related candidates, and 77 are unresolved or potentially physical threshold crossings.
4. **How many were tracking-related?** Four low-confidence localization cases. No identity switch or temporal association failure was independently confirmed from the exported lineage.
5. **How many were calibration-related?** Four medium-confidence candidates.
6. **Did corrections improve continuity?** The physical-entity slot coverage rises by 1.710 percentage points after removing the duplicate denominator/records. The 85 movement triggers are unchanged.
7. **Did corrections introduce new identity errors?** None are observed by the available consistency checks, but independent identity ground truth is absent. The team conflict is deliberately exposed as `UNKNOWN`.
8. **Which problems remain unresolved?** Three ambiguous duplicate pairs, 77 unclassified motion triggers, 17 missing runs, source lineage gaps, rejected projections, and absolute calibration accuracy.
9. **Is the scenario stable enough for an interactive 3D training prototype?** Yes for a clearly labelled diagnostic prototype and human review. No for decision scoring, coaching claims, or VR training content presented as geometrically/identity accurate.
10. **What should be improved next?** Preserve detector IDs, association costs, Re-ID/kit evidence, and CMC transforms in game-state provenance; annotate physical identities and pitch landmarks; validate calibration error independently; then rerun reconciliation and motion attribution.

## Priority work

1. Add immutable per-sample lineage from detector observation through tracker association and projection.
2. Build a small human-reviewed identity benchmark around frames 0–249, including pair 31/32 and ambiguous pairs 25/27, 23/27, and 29/33.
3. Annotate pitch landmarks and player foot points around frames 118–148 to test the four calibration candidates and the largest jumps.
4. Export CMC transforms and tracker match costs so camera-induced image motion can be separated from association error.
5. Gate training scenarios on identity ambiguity, calibration error, missing-run length, and rejected-observation rate.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\run_phase3d12_analysis.py
.\.venv\Scripts\python.exe -m pytest tests\test_phase3d12_reconciliation.py -q

cd viewer\tactical-3d
npm run dev -- --port 4173
```

Open `http://127.0.0.1:4173/`, select **Issues**, and click any duplicate or movement row to jump to its source frame. Use the **Scenario** selector to compare the original and experimental copy.

## Verification record

- Full Python regression suite: **741 passed** (`450` pre-existing NumPy deprecation warnings).
- Viewer production build: **passed** with Vite 7.3.7; the only build notice is the existing >500 kB bundle-size warning.
- Runtime browser check: **passed** for issue counts, duplicate/movement tabs, click-to-frame navigation, cross-view selection, and original/experimental switching; no browser console warnings or errors were observed.
- Dependency audit: **0 vulnerabilities** (`npm audit --omit=dev`).
- Preservation check: `original_scenario.json` has the same SHA-256 as the viewer's source scenario (`A5D34B4E74EFEFD85F427D9F384E7356682EE980DC6E60E391315E0996982E1D`). The experimental output is separate and its viewer copy also matches byte-for-byte.
