from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from replay.evaluation.phase05 import evaluate_benchmark

def main() -> int:
    p=argparse.ArgumentParser(description="Evaluate calibration only against validated independent annotations.")
    p.add_argument("--manifest",required=True); p.add_argument("--annotations",required=True); p.add_argument("--output-dir",required=True)
    a=p.parse_args(); result=evaluate_benchmark(a.manifest,a.annotations,a.output_dir)
    print(json.dumps({"metrics":str(Path(a.output_dir).resolve()/"calibration_metrics.json"),"coverage":result["coverage"]},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
