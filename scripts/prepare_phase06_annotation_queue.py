from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.evaluation.phase06 import prepare_annotation_queue


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the Phase 0.6 sample_match annotation queue without labels.")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--output-dir", default="outputs/validation/phase06/annotation_queue_v1")
    args = parser.parse_args()
    result = prepare_annotation_queue(args.root, args.output_dir)
    print(json.dumps({"manifest": str(Path(args.output_dir).resolve() / "annotation_manifest.json"),
                      "selected_frames": len(result["selection_manifest"]["frames"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

