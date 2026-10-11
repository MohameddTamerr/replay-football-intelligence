"""Spatially disjoint FIT/CHECK support for semantic-line validation."""
import numpy as np
def split_support(points, tangent, blocks=4):
 p=np.asarray(points,float);t=np.asarray(tangent,float);t=t/np.linalg.norm(t);u=p@t;order=np.argsort(u);groups=np.array_split(order,blocks);fit=np.concatenate(groups[::2]);check=np.concatenate(groups[1::2]);
 gap=float(min(abs(u[i]-u[j]) for i in fit for j in check)) if len(fit) and len(check) else float('inf')
 return fit,check,gap
def normal_position(points, normal): return float(np.median(np.asarray(points)@np.asarray(normal)))
