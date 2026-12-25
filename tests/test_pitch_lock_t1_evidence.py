import numpy as np,cv2
from replay.calibration.pitch_lock.t1 import refine_t1
from replay.calibration.pitch_lock.t1_evidence import spatial_fit_check_evidence
def frame():
 im=np.full((120,240,3),(45,130,45),np.uint8);cv2.rectangle(im,(0,54),(239,60),(235,235,235),-1);return im
def evidence():return spatial_fit_check_evidence(frame(),np.array([[0.,55.],[239.,55.]]),np.array([[0.,50.],[239.,50.]]))
def d(e):return refine_t1([],np.array([e['fit_offset']]),[0,0],[1,0],bound_px=12)['d']
def test_operational_uses_spatial_fit_only():assert evidence()['measurement_source']=='SPATIAL_FIT_CENTERLINE'
def test_fit_check_pixel_ids_are_disjoint():assert evidence()['pixel_leakage_count']==0
def test_check_cannot_change_d():
 e=evidence();v=d(e);e['check_offset']+=99;assert d(e)==v
def test_fit_changes_d():
 e=evidence();v=d(e);e['fit_offset']+=2;assert d(e)!=v
def test_fit_centerline_not_edge():assert abs(evidence()['fit_offset']-7)<1
def test_whole_hough_midpoint_is_not_operational_measurement():assert abs(evidence()['fit_offset']-5)>1
def test_bound_stays_12():assert abs(d(evidence()))<=12
def test_frame_101_current_bound_clips():assert abs(refine_t1([],np.array([20.058]),[0,0],[1,0],12)['d']+12)<1e-5
def test_unsupported_parameters_frozen():assert all(v==0 for v in refine_t1([],np.array([20.]),[0,0],[1,0],12)['frozen_parameters'].values())
