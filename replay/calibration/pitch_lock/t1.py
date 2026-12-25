"""Observability-aware one-dimensional line-normal registration."""
import numpy as np
from scipy.optimize import least_squares

def normal_from_line(a,b):
 d=np.asarray(b,float)-np.asarray(a,float);t=d/np.linalg.norm(d);return np.array([-t[1],t[0]])
def refine_t1(points, observed_normal_offsets, line_a, line_b, bound_px=12.):
 """Fit one normal displacement; tangent, scale, rotation stay exactly zero."""
 n=normal_from_line(line_a,line_b);r=np.asarray(observed_normal_offsets,float)
 sol=least_squares(lambda x:r+x[0], [0.], bounds=([-bound_px],[bound_px]), loss='soft_l1')
 d=float(sol.x[0]);return {"mode":"T1_NORMAL_TRANSLATION","normal":n,"d":d,"pre":float(np.median(abs(r))),"post":float(np.median(abs(r+d))),"translation":d*n,"frozen_parameters":{"tangent":0.,"log_sx":0.,"log_sy":0.,"rotation":0.}}
