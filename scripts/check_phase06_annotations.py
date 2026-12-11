from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.evaluation.annotation_quality import validate_annotation_document


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate independent Phase 0.6 annotations.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    result = validate_annotation_document(annotations, manifest)
    destination = Path(args.output); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"valid": result["valid"], "complete": result.get("complete", False), "coverage": result.get("coverage"), "error_count": result.get("error_count", 0),
                      "warning_count": result.get("warning_count", 0), "report": str(destination.resolve())}, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
