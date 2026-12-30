"""Render the locked comparison report from benchmark JSON."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs"
VERSIONS = ("baseline", "phase2a", "phase2b")


def pct(x):
    return "Unavailable" if x is None else f"{x:.2%}"


def error(row):
    return "Unavailable" if row["median_m"] is None else f'{row["median_m"]:.2f} / {row["p90_m"]:.2f} m'


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    results = read(RUN / "comparison.json")
    split = read(HERE / "split.json")
    pilot, locked = (results["aggregates"][key] for key in ("pilot", "locked"))
    final = locked["calibration"]["phase2b"]
    old = locked["calibration"]["phase2a"]
    pass_gate = final["coverage"] >= .95 and final["within_5m_eligible_fraction"] > old["within_5m_eligible_fraction"]
    pass_gate &= all(results["clips"][clip]["calibration"]["phase2b"]["wrong_half"] <=
                     results["clips"][clip]["calibration"]["phase2a"]["wrong_half"] for clip in split["locked"])
    lines = ["# Phase 2B independent calibration verification", "",
             f"**Locked promotion check {'passed' if pass_gate else 'failed'}.** "
             "The Phase 2A and Phase 2B paths remain opt-in. The original default is preserved.", "",
             "## Root cause and repair", "",
             "SNGS-027 mixed up both pitch ends and landmark identities. In frame 469, detector index 17 was assigned "
             "to the right penalty box at X = +36.0 m, while its pixel was at X = -52.30 m under an independent "
             "fit to the official labeled lines. The worker still returned seven inliers and a 3.44 px self-fit. "
             "Across 56 direct fits, 227 of 378 confident correspondences within 10 px of the fitted matrix were "
             "on the wrong half. All 28 direct fits retained by Phase 2A contained a wrong-half correspondence. "
             "[Audit and labeled overlays](audit_027.md)", "",
             "Phase 2B scores candidate poses against independently extracted paint, directional line segments "
             "and visible junctions. It scores prior same-shot estimates with the same tests as raw candidates. "
             "Tied divergent fits and missing evidence produce UNKNOWN. Propagation is short and stays inside "
             "a verified registration chain. The verifier has no reference labels, clip-specific orientation "
             "rules or forced flips. Symmetric paint can still support the wrong absolute orientation when the "
             "hypothesis pool lacks a distinguishable alternative.", "",
             "An initial development-only pass without the prior estimate scored 3.55% GS-HOTA at 24.95% "
             "calibration coverage. Phase 2A was added as a proposal before the locked clips were scored. "
             "[First development pass](runs/comparison-pilot.json) ? [Frozen policy](runs/final-policy-lock.json)", "",
             "## Original five clips", "",
             "| Pipeline | Calibration median / P90 | Wrong-half | Calibration coverage | Within 5 m, all eligible | Localization median / P90 | Localization coverage | Official GS-HOTA |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in VERSIONS:
        a, b = pilot["calibration"][name], pilot["localization"][name]
        lines.append(f'| {name} | {error(a)} | {a["wrong_half"]:,} | {pct(a["coverage"])} | {pct(a["within_5m_eligible_fraction"])} | {error(b)} | {pct(b["coverage"])} | {pct(pilot["official_GS_HOTA"][name])} |')
    lines += ["", "Official GS-HOTA replays Stage 6 with identical cached detections, tracks and identity attributes. "
              "The Phase 2A score is from its controlled fixed-track replay. It uses the same conditions as Phase 2B.", "",
              "## Three-way common reference errors", "",
              "| Cohort | Common n | Baseline median / P90 | Phase 2A median / P90 | Phase 2B median / P90 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, row in (("Pilot calibration", pilot["calibration"]), ("Pilot matched localization", pilot["localization"]),
                      ("Locked calibration", locked["calibration"])):
        lines.append(f'| {name} | {row["shared"]:,} | ' + " | ".join(error(row[k]["common"]) for k in VERSIONS) + " |")
    lines += ["", "Locked full-cohort within-5-metre success, with UNKNOWN counted as a miss, was " +
              " to ".join(pct(locked["calibration"][key]["within_5m_eligible_fraction"]) for key in VERSIONS) + ".", "",
              "## Per-clip calibration", "",
              "Each cell shows median / P90, coverage, and wrong-half count.", "",
              "| Clip | Baseline | Phase 2A | Phase 2B | Verification time |",
              "| --- | --- | --- | --- | ---: |"]
    for clip, entry in results["clips"].items():
        cells = [f'{error(entry["calibration"][key])}, {pct(entry["calibration"][key]["coverage"])}, '
                 f'{entry["calibration"][key]["wrong_half"]:,}' for key in VERSIONS]
        lines.append(f'| {clip} | ' + " | ".join(cells)+f' | {entry["calibration_verification_seconds"]:.1f} s |')
    lines += ["", "GS-HOTA outside the five pilot clips is unavailable. The additional runs use only calibration "
              "artifacts. The locked clips are unseen intervals from matches represented in the pilot, so the check "
              "does not establish unseen-match performance.", "",
              "## Artifacts", "",
              "[Results and per-clip official scores](runs/comparison.json) ? [Three-way overlays](runs/overlays/) ? "
              "[Reproduction commands](README.md) ? [Regression results](runs/final-tests.xml)", ""]
    with (HERE / "REPORT.md").open("x", encoding="utf-8") as output:
        output.write("\n".join(lines))


if __name__ == "__main__":
    main()
