import argparse
from pathlib import Path
from runner import HERE, frozen, infer, load, save

parser = argparse.ArgumentParser(description="Run the frozen RE:PLAY baseline sequentially.")
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--clip", action="append")
parser.add_argument("--full", action="store_true")
args = parser.parse_args()
config = load(HERE / "config.json")
dataset = args.dataset.resolve() / "valid"
run = args.run.resolve()
if not run.is_relative_to(HERE / "runs"):
    parser.error("Use a versioned run directory beneath benchmarks/cv-baseline-v1/runs")
if args.full and args.clip:
    parser.error("Choose either --full or --clip")
available = sorted(path.name for path in dataset.glob("SNGS-*") if path.is_dir())
if args.full and len(available) != config["validation_count"]:
    parser.error("Full validation requires all 59 official validation sequences")
clips = available if args.full else args.clip or config["pilot"]
if any(clip not in available for clip in clips):
    parser.error("Requested sequences are missing from the dataset")
freeze = frozen(config)
manifest = run / "freeze.json"
if manifest.exists() and load(manifest) != freeze:
    parser.error("Existing run uses another baseline. Choose a new run directory.")
save(manifest, freeze)
for sequence in clips:
    infer(sequence, dataset / sequence, run / sequence, config, freeze)
