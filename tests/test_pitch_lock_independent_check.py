import numpy as np
from replay.calibration.pitch_lock.independent_check import split_support,normal_position
def test_disjoint_split():
 f,c,_=split_support(np.c_[np.arange(20),np.zeros(20)],[1,0]);assert not set(f)&set(c)
def test_same_line_has_check():
 f,c,_=split_support(np.c_[np.arange(20),np.zeros(20)],[1,0]);assert len(f) and len(c)
def test_check_model_only_check_points():
 p=np.c_[np.arange(20),np.zeros(20)];_,c,_=split_support(p,[1,0]);assert normal_position(p[c],[0,1])==0
def test_missing_support_none():
 f,c,_=split_support(np.empty((0,2)),[1,0]);assert len(f)==len(c)==0
