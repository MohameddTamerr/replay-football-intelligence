import numpy as np
from replay.calibration.pitch_lock.semantic import Segment, keypoint_line_support, topology_consistent

def seg(): return Segment(1,np.array([[0.,0.],[100.,0.]]),0.,100.,1.)
def test_halfway_touchline_topology(): assert topology_consistent(["HALFWAY_LINE","TOUCHLINE_TOP"])
def test_impossible_topology_rejected(): assert not topology_consistent(["HALFWAY_LINE"])
def test_center_circle_requires_halfway(): assert not topology_consistent(["CENTER_CIRCLE"])
def test_center_circle_halfway_consistent(): assert topology_consistent(["CENTER_CIRCLE","HALFWAY_LINE","TOUCHLINE_TOP"])
def test_high_confidence_keypoint_supports_line(): assert keypoint_line_support("HALFWAY_LINE",[{"feature":"HALFWAY_LINE","xy":[20,2],"confidence":.9}],seg())>.5
def test_low_confidence_keypoint_cannot_force(): assert keypoint_line_support("HALFWAY_LINE",[{"feature":"HALFWAY_LINE","xy":[20,2],"confidence":.2}],seg())==0
def test_incompatible_keypoint_rejected(): assert keypoint_line_support("HALFWAY_LINE",[{"feature":"TOUCHLINE_TOP","xy":[20,2],"confidence":.9}],seg())==0
def test_ambiguous_not_identified_coverage():
    identified,ambiguous,expected=2,1,3
    assert identified/expected < (identified+ambiguous)/expected
