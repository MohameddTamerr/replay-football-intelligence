import sys
sys.path.insert(0, ".")
import json
from outputs.validation.stage_08.audit_scratch import (
    frames, trajs, actions, cfg, infer_possession_states_tested, apply_temporal_hysteresis
)

raw_states = infer_possession_states_tested(frames, trajs, actions, cfg)
smoothed = apply_temporal_hysteresis(raw_states, cfg, actions)

for f in [678, 679, 680, 681, 682, 683, 742, 743]:
    s = smoothed[f]
    print(f"F{f}: state={s.state_type.value}, team={s.team_label}, player={s.player_track_id}, rel_valid={s.evidence.relative_motion_valid}, uncert={s.uncertainty_reasons}")
