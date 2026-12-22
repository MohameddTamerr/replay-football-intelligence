"""CLI for the evidence-first RE:PLAY Phase 0 evaluator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.evaluation import evaluate_phase0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calibration")
    parser.add_argument("--tracks")
    parser.add_argument("--calibration-runtime")
    parser.add_argument("--tracking-runtime")
    parser.add_argument("--calibration-ground-truth")
    parser.add_argument("--tracking-ground-truth")
    parser.add_argument("--teleport-threshold-px", type=float, default=100.0)
    args = parser.parse_args()
    invocation = " ".join(sys.argv)
    report = evaluate_phase0(
        output_dir=args.output_dir,
        calibration_path=args.calibration,
        tracks_path=args.tracks,
        calibration_runtime_path=args.calibration_runtime,
        tracking_runtime_path=args.tracking_runtime,
        calibration_ground_truth_path=args.calibration_ground_truth,
        tracking_ground_truth_path=args.tracking_ground_truth,
        teleport_threshold_px=args.teleport_threshold_px,
        invocation=invocation,
    )
    print(json.dumps({
        "output": str(Path(args.output_dir).resolve() / "evaluation.json"),
        "calibration_success_rate": report.get("calibration", {}).get("calibration_success_rate"),
        "tracking_observations": report.get("tracking", {}).get("observations"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
