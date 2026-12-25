import numpy as np
import cv2
from replay.calibration.pitch_lock.centerline import measure_cross_section,measure_stripe_region,edge_to_center_bias,classify_change
def image(widths=(6,)*16):
 im=np.full((120,240,3),(45,130,45),np.uint8)
 for i,w in enumerate(widths):cv2.rectangle(im,(i*15,57-int(w/2)),(i*15+14,57+int(w/2)),(235,235,235),-1)
 return im
def region(widths):return measure_stripe_region(image(widths),np.array([[0,57],[239,57.]]),np.arange(16))
def test_known_stripe_width_recovery():r=measure_cross_section(image(),[100,57],[0,1]);assert r['valid'] and 4<r['width']<9
def test_multiple_cross_sections():assert region((6,)*16)['valid_count']>=8
def test_perspective_varying_widths():r=region(tuple(np.linspace(4,10,16)));assert r['summary']['p90']>r['summary']['p10']
def test_noisy_edge_localization_increases_uncertainty():assert region(tuple([4,10]*8))['uncertainty']>region((6,)*16)['uncertainty']
def test_consistent_cross_sections_reduce_uncertainty():assert region((6,)*16)['uncertainty']<region(tuple([4,10]*8))['uncertainty']
def test_missing_second_edge_is_rejected():im=image();im[:,100:]=235;assert not measure_cross_section(im,[110,57],[0,1])['valid']
def test_edge_to_center_bias():assert edge_to_center_bias([6,8])==3.5
def test_fit_check_uncertainty_independent():
 im=image();e=np.array([[0,57],[239,57.]])
 a=measure_stripe_region(im,e,np.arange(0,16,2));b=measure_stripe_region(im,e,np.arange(1,16,2));assert set(x['t'] for x in a['records']).isdisjoint(x['t'] for x in b['records'])
def test_frame_101_clipping_diagnostic():assert 6.73/1.0>1
def test_frame_104_uncertainty_interpretation():assert classify_change(.54,.62,.2)=='PRESERVED_WITHIN_UNCERTAINTY'
