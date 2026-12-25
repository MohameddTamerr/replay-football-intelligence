"""Provenance-preserving T1 FIT/CHECK evidence construction."""
import numpy as np
from .centerline import measure_stripe_region

def spatial_fit_check_evidence(frame, endpoints, projected_endpoints, samples=16, *, collect_check=True):
    """Return FIT-only optimization evidence and withheld CHECK diagnostics."""
    endpoints=np.asarray(endpoints,float);projected=np.asarray(projected_endpoints,float)
    tangent=endpoints[1]-endpoints[0];tangent=tangent/np.linalg.norm(tangent);normal=np.array([-tangent[1],tangent[0]])
    fit=measure_stripe_region(frame,endpoints,np.arange(0,samples//2),samples=samples)
    # Shadow physical-line tracking explicitly opts out: withheld CHECK pixels
    # are not even sampled on that path.
    check=measure_stripe_region(frame,endpoints,np.arange(samples//2,samples),samples=samples) if collect_check else {}
    if 'center' not in fit:return None
    origin=endpoints.mean(0);target=projected.mean(0)
    fit_offset=float((origin+fit['center']*normal-target)@normal)
    check_offset=float((origin+check['center']*normal-target)@normal) if 'center' in check else float('nan')
    return {'measurement_source':'SPATIAL_FIT_CENTERLINE','normal':normal,'fit_offset':fit_offset,'check_offset':check_offset,'fit_uncertainty':fit['uncertainty'],'check_uncertainty':check.get('uncertainty',float('nan')),'operational_T1_pixel_ids':fit['pixel_ids'],'check_pixel_ids':check.get('pixel_ids',set()),'pixel_leakage_count':len(fit['pixel_ids']&check.get('pixel_ids',set())),'fit':fit,'check':check}
