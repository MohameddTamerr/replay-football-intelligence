import sys
sys.path.insert(0, ".")
import json
import logging
from pathlib import Path

from replay.possession.config import PossessionConfig
from replay.possession.runner import run_stage_8

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

cfg = PossessionConfig()
print("Starting canonical run_stage_8...")
result = run_stage_8(config=cfg)
print("run_stage_8 finished successfully!")
print(f"Total segments: {result['possession_metrics']['total_segments_count']}")
print(f"Turnovers: {result['possession_metrics']['number_of_turnovers']}")
