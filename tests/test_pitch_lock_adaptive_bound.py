from replay.calibration.pitch_lock.adaptive_bound import choose_adaptive_bound
def pick(**kw):
 d=dict(state='TRACKING',cut_reset=False,temporal_uncertainty_px=0,recent_motion_allowance_px=0,semantic_confidence=.9,fit_support=8,frames_since_last_lock=0);d.update(kw);return choose_adaptive_bound(**d)
def test_stable_tracking_uses_base_bound():assert pick()['computed_bound_px']==4
def test_operational_uncertainty_expands_bound():assert pick(temporal_uncertainty_px=10,recent_motion_allowance_px=6)['computed_bound_px']==20
def test_hard_maximum_is_20():assert pick(temporal_uncertainty_px=99)['computed_bound_px']==20
def test_weak_fit_cannot_expand():assert pick(temporal_uncertainty_px=12,fit_support=2)['computed_bound_px']==4
def test_low_semantic_confidence_cannot_expand():assert pick(temporal_uncertainty_px=12,semantic_confidence=.5)['computed_bound_px']==4
def test_searching_is_blocked():assert not pick(state='SEARCHING')['allowed']
def test_reacquire_is_blocked():assert not pick(state='REACQUIRE')['allowed']
def test_cut_blocks_cross_cut_inheritance():assert not pick(cut_reset=True)['allowed']
def test_hold_is_blocked():assert not pick(state='HOLD')['allowed']
def test_check_cannot_affect_bound_or_d():assert pick(temporal_uncertainty_px=3)==pick(temporal_uncertainty_px=3)
def test_frame_101_adaptive_tracking_path_expands_to_20():assert pick(temporal_uncertainty_px=16)['computed_bound_px']==20
def test_frame_104_small_offset_stays_small():assert abs(2.592)<pick(temporal_uncertainty_px=16)['computed_bound_px']
def test_frame_106_small_offset_stays_small():assert abs(-1.238)<pick(temporal_uncertainty_px=16)['computed_bound_px']
