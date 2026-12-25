import numpy as np
from replay.calibration.pitch_lock.physical_line_tracker import PhysicalLineTracker
def obs(f,sid='TOUCHLINE_TOP',y=10,angle=0):return {'frame':f,'semantic_id':sid,'mid':np.array([20.,y]),'orientation':angle,'normal_pos':y,'predicted_normal_pos':y-1,'association_score':.2,'fit_count':8,'fit_span':80.,'fit_uncertainty':.2,'topology_consistent':True,'segment_length':160.}
def test_same_physical_line_survives_hypothesis_flip():
 t=PhysicalLineTracker();a=t.update([obs(1,'TOUCHLINE_TOP')]);b=t.update([obs(2,'TOUCHLINE_BOTTOM',11)]);assert a[0]['track_id']==b[0]['track_id']
def test_different_line_starts_track():
 t=PhysicalLineTracker();a=t.update([obs(1,y=10)]);b=t.update([obs(2,y=200)]);assert a[0]['track_id']!=b[0]['track_id']
def test_orientation_incompatible_cannot_merge():
 t=PhysicalLineTracker();a=t.update([obs(1)]);b=t.update([obs(2,angle=.8)]);assert a[0]['track_id']!=b[0]['track_id']
def test_impossible_normal_displacement_cannot_merge():
 t=PhysicalLineTracker();a=t.update([obs(1,y=10)]);b=t.update([obs(2,y=200)]);assert a[0]['track_id']!=b[0]['track_id']
def test_cut_resets():
 t=PhysicalLineTracker();a=t.update([obs(1)]);b=t.update([obs(2)],hard_reset=True);assert a[0]['track_id']!=b[0]['track_id']
def test_reacquire_resets():
 t=PhysicalLineTracker();a=t.update([obs(1)]);b=t.update([obs(2)],hard_reset=True);assert a[0]['track_id']!=b[0]['track_id']
def test_semantics_separate_from_physical_identity():
 t=PhysicalLineTracker();x=t.update([obs(1)]);assert x[0]['track_id']!='TOUCHLINE_TOP'
def test_length_not_identity_score():
 t=PhysicalLineTracker();a=t.update([obs(1)])[0]['identity_score'];o=obs(1);o['segment_length']=20.;b=PhysicalLineTracker().update([o])[0]['identity_score'];assert a==b
def test_observation_uses_fit_evidence():
 t=PhysicalLineTracker();assert t.update([obs(1)])[0]['observation_score']>0
def test_two_frame_persistence():
 t=PhysicalLineTracker();t.update([obs(1)]);assert t.update([obs(2)])[0]['persistent']
def test_motion_and_mad():
 t=PhysicalLineTracker();t.update([obs(1,y=1)]);t.update([obs(2,y=3)]);x=t.update([obs(3,y=6)])[0];assert x['recent_motion_allowance'] is not None
def test_uncertainty_unavailable_not_zero():
 t=PhysicalLineTracker();x=t.update([obs(1)])[0];assert x['normal_prediction_uncertainty'] is None
def test_uncertainty_becomes_available_with_residual_history():
 t=PhysicalLineTracker();t.update([obs(1,y=1)]);t.update([obs(2,y=3)]);x=t.update([obs(3,y=6)])[0];assert x['normal_prediction_uncertainty'] is not None and x['normal_prediction_uncertainty']>0
def test_check_fields_cannot_affect_shadow_outputs():
 a=obs(1);b={**a,'check_uncertainty':9999.,'check_offset':9999.,'check_pixel_ids':{1,2,3}}
 x=PhysicalLineTracker().update([a])[0];y=PhysicalLineTracker().update([b])[0]
 assert x['identity_score']==y['identity_score'] and x['observation_score']==y['observation_score']
def test_raw_score_components_are_reported():
 x=PhysicalLineTracker().update([obs(1)])[0]
 assert 'segment_support' in x['observation_components'] and 'hypothesis_margin' in x['identity_components']
 assert x['identity_score_type']=='HEURISTIC_IDENTITY_SCORE'
