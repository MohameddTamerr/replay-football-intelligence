from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from replay.evaluation.phase05 import prepare_benchmark

def main() -> int:
    p=argparse.ArgumentParser(description="Prepare the RE:PLAY Phase 0.5 smoke benchmark without fabricating labels.")
    p.add_argument("--root",default=str(ROOT)); p.add_argument("--output-dir",default="outputs/validation/phase05/benchmark_v1")
    a=p.parse_args(); result=prepare_benchmark(a.root,a.output_dir)
    print(json.dumps({"manifest":str(Path(a.output_dir).resolve()/"benchmark_manifest.json"),"sources":len(result["sources"])},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
