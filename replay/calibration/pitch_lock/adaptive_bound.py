"""Operational-only adaptive trust-bound policy for T1."""
from math import ceil

BASE_BOUND_PX = 4.0
HARD_MAX_PX = 20.0

def choose_adaptive_bound(*, state, cut_reset, temporal_uncertainty_px, recent_motion_allowance_px, semantic_confidence, fit_support, frames_since_last_lock):
    """Return a safe, auditable bound without any withheld CHECK input.

    The two allowances are operational estimates in image pixels.  Low-quality
    evidence never expands the base bound; non-TRACKING and reset paths reject
    the update entirely.
    """
    temporal=max(0.0,float(temporal_uncertainty_px));motion=max(0.0,float(recent_motion_allowance_px))
    quality=semantic_confidence >= .60 and fit_support >= 3
    allowed=state == 'TRACKING' and not cut_reset and quality
    bound=min(HARD_MAX_PX,max(BASE_BOUND_PX,BASE_BOUND_PX+ceil(temporal+motion))) if allowed else BASE_BOUND_PX
    return {'allowed':allowed,'base_bound_px':BASE_BOUND_PX,'hard_max_px':HARD_MAX_PX,'computed_bound_px':float(bound),'temporal_uncertainty_px':temporal,'recent_motion_allowance_px':motion,'semantic_confidence':float(semantic_confidence),'fit_support':int(fit_support),'frames_since_last_lock':int(frames_since_last_lock)}
