from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from replay.scenario.schema import TacticalScenario


def main() -> int:
    p=argparse.ArgumentParser(); p.add_argument("--scenario",default="viewer/tactical-3d/public/data/sample_match_10s.json")
    p.add_argument("--output",default="outputs/validation/interactive_3d_mvp/validation.json")
    p.add_argument("--expected-duration-seconds",type=float,default=10.0); a=p.parse_args()
    scenario=TacticalScenario.model_validate_json(Path(a.scenario).read_text(encoding="utf-8")); ids={e.entity_id for e in scenario.entities}
    expected_ms=round(a.expected_duration_seconds*1000); tolerance_ms=max(40,round(1000/scenario.nominal_fps))
    checks={"schema_valid":True,"timestamp_monotonic":True,"frame_ids_monotonic":True,"coordinates_finite_and_on_pitch":True,
            "unique_entity_per_frame":True,"missing_sets_exact":True,"inferred_samples_not_given_derived_velocity":True,
            "duration_matches_expected":abs(scenario.duration_ms-expected_ms)<=tolerance_ms,"two_teams_present":{"TEAM_A","TEAM_B"}<={e.team_id for e in scenario.entities}}
    prior_t=prior_f=-1; observed=inferred=missing_slots=0
    for frame in scenario.frames:
        checks["timestamp_monotonic"] &= frame.scenario_time_ms>prior_t; checks["frame_ids_monotonic"] &= frame.frame_id>prior_f
        prior_t,prior_f=frame.scenario_time_ms,frame.frame_id; present=set()
        for sample in frame.entities:
            checks["unique_entity_per_frame"] &= sample.entity_id not in present; present.add(sample.entity_id)
            checks["coordinates_finite_and_on_pitch"] &= (-52.5<=sample.x_m<=52.5 and -34<=sample.y_m<=34)
            if sample.observation_state=="observed": observed+=1
            else:
                inferred+=1; checks["inferred_samples_not_given_derived_velocity"] &= sample.velocity_x_mps is None and sample.velocity_y_mps is None
        checks["missing_sets_exact"] &= set(frame.missing_entity_ids)==ids-present; missing_slots+=len(frame.missing_entity_ids)
    report={"schema_version":"replay.interactive-3d-validation.v1","scenario":str(Path(a.scenario).resolve()),"passed":all(checks.values()),
            "checks":checks,"metrics":{"frames":len(scenario.frames),"entities":len(ids),"observed_samples":observed,
            "inferred_samples":inferred,"missing_entity_slots":missing_slots,"duration_ms":scenario.duration_ms,
            "expected_duration_ms":expected_ms,"duration_tolerance_ms":tolerance_ms},
            "limitations":["reconstructed CV positions are not independent ground truth","tracker IDs are not verified roster identities",
                           "105x68m pitch dimensions are source-unverified","ball z is a ground-plane approximation"]}
    output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2)); return 0 if report["passed"] else 1


if __name__=="__main__": raise SystemExit(main())
