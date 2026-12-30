"""Render the measured benchmark snapshot as Markdown."""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from runner import HERE, load


def pct(value):
    return "NA" if value is None else f"{100 * value:.2f}%"


def number(value):
    return "NA" if value is None else f"{value:.2f}"


def report(results, path):
    clips = results["clips"]
    aggregate = results["aggregate"]
    rows = {"Pooled": aggregate, **clips}
    lines = [
        "# RE:PLAY independent CV benchmark",
        "",
        f"**{results['scope'].replace('_', ' ').capitalize()}** measured on {len(clips)} SoccerNet GSR v1.3 validation clips.",
        f"Frozen RE:PLAY commit `{results['freeze']['commit']}`. "
        f"Official TrackEval commit `{results['freeze']['config']['evaluator_commit']}`.",
        "",
        "The benchmark ran Stage 2–6 using unchanged weights, thresholds, and defaults. "
        "See [protocol and exact commands](README.md) for the split, definitions, and training-provenance limits.",
        "",
        "## Detection, tracking, and game state",
        "",
        "| Clip | mAP50–95 | mAP50 | P50 | R50 | HOTA | DetA | AssA | IDF1 | ID switches | GS-HOTA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in rows.items():
        detection = row["detection"]
        tracking = row["tracking"]
        values = [pct(detection[k]) for k in ("map50_95", "map50", "micro_precision50", "micro_recall50")]
        values.extend(pct(tracking[k]) for k in ("HOTA", "DetA", "AssA", "IDF1"))
        values.extend([str(tracking["IDSW"]), pct(row["gamestate"]["GS-HOTA"])])
        lines.append("| " + " | ".join([label, *values]) + " |")
    counts = aggregate["counts"]
    if "official_trackeval_labeled_frames" in counts:
        lines.extend(["", f'TrackEval used {counts["official_trackeval_labeled_frames"]:,} frames with person, camera, '
                          f'and pitch labels. Detection and 2D attribute checks used {counts["person_labeled_frames"]:,} '
                          'person-labeled frames. See each clip in the JSON for its cohort.'])
    lines.extend([
        "",
        "## Calibration and localization",
        "",
        "| Clip | Calibration median / P90 | Calibration valid coverage | Localization median / P90 | Localization valid coverage |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for label, row in rows.items():
        values = []
        for key in ("calibration", "localization"):
            metric = row[key]
            values.extend([f'{number(metric["median_m"])} / {number(metric["p90_m"])} m',
                           f'{pct(metric["coverage"])} ({metric["scored"]:,}/{metric["reference_count"]:,})'])
        lines.append("| " + " | ".join([label, *values]) + " |")
    count = sum(value["frame_alignment"]["sha256_verified_jpeg_packets"] for value in clips.values())
    axes = aggregate["coordinate_audit"]["median_error_m_if_y_sign_conversion_omitted"]
    lines.extend([
        "",
        f"Verified {count:,} JPEG packet hashes and presentation timestamps across the scored clips. "
        f"The documented axis conversion gives {number(aggregate['calibration']['median_m'])} m median "
        f"calibration error. The same calculation without the Y conversion gives {number(axes)} m. "
        "The conversion is fixed by the two pitch definitions.",
        "",
        "## Identity attributes",
        "",
        "| Attribute | Labeled | Box-matched | Unknown on matches | Correct | Accuracy on matches | End-to-end accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, value in aggregate["attributes"].items():
        counts = value["counts"]
        lines.append(f'| {key.capitalize()} | {counts["labeled"]:,} | {counts["matched"]:,} | '
                     f'{counts["unknown"]:,} ({pct(value["unknown_rate_on_matches"])}) | {counts["correct"]:,} | '
                     f'{pct(value["accuracy_on_matches"])} | {pct(value["end_to_end_accuracy"])} |')
    lines.extend([
        "",
        "## Timing and memory",
        "",
        "| Clip | Detect s | Calibrate s | Track s | Identity s | Game state s | Total s | Peak device VRAM MiB | Peak tree RSS MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, row in clips.items():
        runtime = row["runtime"]
        measurements = [runtime[k] for k in ("detection", "calibration", "tracking", "identity", "gamestate")]
        values = [number(stage["seconds"]) for stage in measurements]
        values += [number(runtime["pipeline_seconds"])]
        for resource in ("peak_device_vram_mib_sampled", "peak_tree_rss_mib_sampled"):
            readings = [stage[resource] for stage in measurements if stage[resource] is not None]
            values.append(number(max(readings, default=None)))
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines.extend([
        "",
        f'Total sequential inference time was {aggregate["pipeline_seconds"] / 60:.1f} minutes, excluding packaging and scoring.',
        "",
        "## Downstream score diagnostics",
        "",
    ])
    for label, key in (("Position only", "position_only"), ("Position plus role", "position_and_role"),
                       ("Position, role, and team", "position_role_and_team"), ("Official", "gamestate")):
        values = aggregate[key]
        estimate = values.get("GS-HOTA", values.get("diagnostic_HOTA"))
        lines.append(f'- {label} **{pct(estimate)}**')
    ball = aggregate["detection"]["classes"].get("ball")
    if ball:
        lines.append(f'- GSR ball boxes have {pct(ball["ap50"])} AP50 and {pct(ball["recall50"])} recall '
                     f'at the frozen operating point on {ball["gt"]:,} labeled boxes.')
    ball_tracking = aggregate.get("ball_tracking_2d", {})
    if ball_tracking:
        lines.append(f'- Stage 4 ball tracking has {pct(ball_tracking["annotated_box_recall_iou50"])} '
                     f'IoU50 recall and {pct(ball_tracking["output_frame_coverage"])} output coverage '
                     'on frames with annotated ball boxes. These are supplemental 2D GSR diagnostics.')
    lines.extend([
        "",
        "The machine-readable results contain per-clip GS-HOTA components, attribute unknowns, calibration modes, "
        "and runtime samples. Diagnostic box overlays and official metric CSVs are next to those results.",
        "",
        "Action spotting mAP and metric 3D ball accuracy are unavailable on these labels.",
        "",
        "## Checks",
        "",
    ])
    for label, file in (("Benchmark tests", "benchmark-tests.xml"), ("Related repository tests", "related-tests.xml")):
        candidate = HERE / "runs" / file
        if candidate.exists():
            suite = ET.parse(candidate).getroot().find("testsuite")
            if suite is not None:
                lines.append(f'- {label} recorded {suite.get("tests")} tests, {suite.get("failures")} failures, '
                             f'{suite.get("errors")} errors, and {suite.get("skipped")} skips.')
    lines.append("")
    with path.open("x", encoding="utf-8") as dest:
        dest.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report(load(args.results), args.report)
