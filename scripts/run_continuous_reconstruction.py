from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.continuous import ContinuousMatchRunner, ContinuousRunConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Materialize real RE:PLAY game state as resumable continuous chunks")
    parser.add_argument("--source-video", required=True)
    parser.add_argument("--game-state", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chunk-seconds", type=float, default=10.0)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--camera-cuts")
    parser.add_argument("--identity-map")
    parser.add_argument("--broadcast-segments", help="Optional CV 4.0 JSONL segment manifest; unsuitable/unknown spans are retained as explicit empty source-time gaps")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--stop-after-chunks", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = ContinuousRunConfig(
        source_video=Path(args.source_video),
        game_state=Path(args.game_state),
        output_dir=Path(args.output_dir),
        chunk_seconds=args.chunk_seconds,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        camera_cuts=Path(args.camera_cuts) if args.camera_cuts else None,
        identity_map=Path(args.identity_map) if args.identity_map else None,
        broadcast_segments=Path(args.broadcast_segments) if args.broadcast_segments else None,
        resume=not args.no_resume,
        stop_after_chunks=args.stop_after_chunks,
    )
    manifest = ContinuousMatchRunner(config).run()
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
