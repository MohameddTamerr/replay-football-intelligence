"""Minimal human-review recorder for the CV reliability queue.

The tool never pre-populates labels from model predictions. Reviewers inspect
the contact sheet/source video, then record an explicit reference decision.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


DEFAULT_QUEUE = Path("outputs/validation/cv_reliability/manual_review_queue.json")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summary(payload: dict) -> dict[str, int]:
    items = payload.get("items", [])
    complete = sum(item.get("human_reference", {}).get("label") is not None for item in items)
    return {"total": len(items), "complete": complete, "pending": len(items) - complete}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--set", dest="review_id")
    parser.add_argument("--label")
    parser.add_argument("--reviewer")
    parser.add_argument("--x", type=float)
    parser.add_argument("--y", type=float)
    parser.add_argument("--occluded", choices=["yes", "no", "unknown"])
    parser.add_argument("--notes")
    args = parser.parse_args()
    payload = load(args.queue)
    if args.summary or not args.review_id:
        print(json.dumps(summary(payload), indent=2))
        return
    if not args.label or not args.reviewer:
        parser.error("--set requires --label and --reviewer")
    match = next((item for item in payload["items"] if item["review_id"] == args.review_id), None)
    if match is None:
        parser.error(f"unknown review id: {args.review_id}")
    if args.label not in match["allowed_labels"]:
        parser.error(f"label must be one of: {', '.join(match['allowed_labels'])}")
    match["human_reference"] = {
        "label": args.label,
        "ball_center_px": [args.x, args.y] if args.x is not None and args.y is not None else None,
        "occluded": {"yes": True, "no": False, "unknown": None}.get(args.occluded),
        "reviewer": args.reviewer,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "notes": args.notes,
    }
    temporary = args.queue.with_suffix(args.queue.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(args.queue)
    print(json.dumps({"updated": args.review_id, **summary(payload)}, indent=2))


if __name__ == "__main__":
    main()
