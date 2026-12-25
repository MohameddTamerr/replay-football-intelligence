import numpy as np
from replay.calibration.pitch_lock.t1 import refine_t1
def test_horizontal_normal(): assert refine_t1([],np.full(8,6.),[0,0],[10,0])["post"]<.01
def test_slanted_normal(): assert refine_t1([],np.full(8,6.),[0,0],[10,10])["post"]<.01
def test_parallel_joint(): assert refine_t1([],np.array([6,6,6,6]),[0,0],[10,0])["post"]<.01
def test_bound(): assert np.isclose(abs(refine_t1([],np.full(4,50.),[0,0],[10,0],3)["d"]),3)
def test_frozen(): assert all(v==0 for v in refine_t1([],np.ones(2),[0,0],[1,0])["frozen_parameters"].values())
