from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from replay.scenario import GameStateScenarioAdapter


def main() -> int:
    p=argparse.ArgumentParser(description="Export engine-neutral RE:PLAY tactical scenario JSON")
    p.add_argument("--game-state",default="outputs/validation/combined_best_pipeline/sample_match/gamestate.jsonl")
    p.add_argument("--team-source",default="outputs/sample_match/gamestate/game_state.jsonl")
    p.add_argument("--start-frame",type=int,default=0); p.add_argument("--duration-seconds",type=float,default=10.0)
    p.add_argument("--output",default="viewer/tactical-3d/public/data/sample_match_10s.json")
    p.add_argument("--source-video",default="data/test/sample_match.mp4")
    p.add_argument("--video-metadata",default="outputs/validation/stage_01/video_metadata.json")
    p.add_argument("--viewer-video",default="viewer/tactical-3d/public/data/sample_match_source.mp4")
    p.add_argument("--video-uri",default="/data/sample_match_source.mp4")
    p.add_argument("--scenario-id",default="sample-match-real-10s")
    p.add_argument("--scenario-title",default=None)
    args=p.parse_args(); scenario=GameStateScenarioAdapter().convert(
        args.game_state,args.team_source,args.start_frame,args.duration_seconds,
        scenario_id=args.scenario_id,scenario_title=args.scenario_title,
        video_path=args.source_video,video_uri=args.video_uri,video_metadata_path=args.video_metadata)
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(scenario.model_dump(mode="json"),separators=(",",":")),encoding="utf-8")
    viewer_video=Path(args.viewer_video); viewer_video.parent.mkdir(parents=True,exist_ok=True)
    if Path(args.source_video).resolve() != viewer_video.resolve(): shutil.copy2(args.source_video,viewer_video)
    print(json.dumps({"output":str(output.resolve()),"frames":len(scenario.frames),"duration_ms":scenario.duration_ms,
                      "entities":len(scenario.entities),"validation":scenario.validation},indent=2)); return 0


if __name__=="__main__": raise SystemExit(main())
