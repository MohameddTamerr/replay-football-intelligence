"""Record independent ball-review decisions without mutating predictions.

The manifest is read-only evidence. Human decisions are stored in a separate
file so no model output can silently become a reference label.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


ALLOWED_DECISIONS = {"CORRECT_BALL", "INCORRECT_BALL", "UNCERTAIN_NOT_VISIBLE"}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def empty_decisions(manifest: Path) -> dict[str, Any]:
    return {
        "schema_version": "replay.ball-human-review.v1",
        "manifest": str(manifest.resolve()),
        "claim_boundary": "Human decisions are independent records and are never copied from predictions.",
        "decisions": [],
    }


def summarize(manifest: dict[str, Any], decisions: dict[str, Any]) -> dict[str, Any]:
    cases = {item["case_id"]: item for item in manifest.get("cases", [])}
    records = decisions.get("decisions", [])
    by_id = {item["case_id"]: item for item in records}
    counts = {name: 0 for name in sorted(ALLOWED_DECISIONS)}
    for record in records:
        counts[record["decision"]] += 1

    observed_reviewed = [
        record for record in records
        if (cases.get(record["case_id"], {}).get("experimental_state") == "OBSERVED")
        and record["decision"] in {"CORRECT_BALL", "INCORRECT_BALL"}
    ]
    correct_observed = sum(record["decision"] == "CORRECT_BALL" for record in observed_reviewed)
    false_positive = sum(record["decision"] == "INCORRECT_BALL" for record in observed_reviewed)
    targeted_precision = (
        correct_observed / len(observed_reviewed) if observed_reviewed else None
    )
    false_negatives = 0
    incorrect_switches = 0
    unresolved: list[str] = [case_id for case_id in cases if case_id not in by_id]
    for record in records:
        case = cases.get(record["case_id"], {})
        if record["decision"] == "UNCERTAIN_NOT_VISIBLE":
            unresolved.append(record["case_id"])
        if (
            record.get("corrected_ball_center_px") is not None
            and case.get("experimental_state") in {None, "UNKNOWN", "MISSING"}
        ):
            false_negatives += 1
        if (
            record["decision"] == "INCORRECT_BALL"
            and "candidate_switch" in case.get("diagnostic_tags", [])
        ):
            incorrect_switches += 1

    return {
        "status": "COMPLETE" if cases and len(by_id) == len(cases) else "PENDING_HUMAN_REVIEW",
        "total_cases": len(cases),
        "reviewed_cases": len(by_id),
        "pending_cases": max(0, len(cases) - len(by_id)),
        "decision_counts": counts,
        "correct_accepted_observations": correct_observed,
        "confirmed_false_positives": false_positive,
        "incorrect_candidate_switches": incorrect_switches,
        "false_negatives_with_supplied_correction": false_negatives,
        "targeted_reviewed_observation_precision": targeted_precision,
        "overall_recall": None,
        "overall_accuracy": None,
        "unresolved_case_ids": unresolved,
        "metric_scope": (
            "Precision, when present, covers only reviewed detector-backed OBSERVED cases in the targeted set; "
            "it is not an estimate of full-match performance."
        ),
    }


def atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--set", dest="case_id")
    parser.add_argument("--decision", choices=sorted(ALLOWED_DECISIONS))
    parser.add_argument("--reviewer")
    parser.add_argument("--x", type=float, help="Optional corrected image x coordinate in source pixels")
    parser.add_argument("--y", type=float, help="Optional corrected image y coordinate in source pixels")
    parser.add_argument("--notes")
    args = parser.parse_args()

    manifest = load(args.manifest)
    decisions = load(args.decisions) if args.decisions.exists() else empty_decisions(args.manifest)
    if args.case_id:
        if not args.decision or not args.reviewer:
            parser.error("--set requires --decision and --reviewer")
        if (args.x is None) != (args.y is None):
            parser.error("--x and --y must be supplied together")
        case_ids = {item["case_id"] for item in manifest.get("cases", [])}
        if args.case_id not in case_ids:
            parser.error(f"unknown case id: {args.case_id}")
        record = {
            "case_id": args.case_id,
            "decision": args.decision,
            "corrected_ball_center_px": [args.x, args.y] if args.x is not None else None,
            "reviewer": args.reviewer,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "notes": args.notes,
        }
        decisions["decisions"] = [
            existing for existing in decisions.get("decisions", [])
            if existing["case_id"] != args.case_id
        ] + [record]
        atomic_write(args.decisions, decisions)
    elif not args.decisions.exists():
        atomic_write(args.decisions, decisions)

    metrics = summarize(manifest, decisions)
    if args.metrics:
        atomic_write(args.metrics, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
