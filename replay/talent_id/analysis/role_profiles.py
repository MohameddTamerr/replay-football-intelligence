"""Compatibility exports for role-aware Talent ID profiles."""

from replay.talent_id.role_profiles import (
    ROLE_PROFILES,
    RoleProfile,
    best_fitting_role,
    get_profile,
)

__all__ = ["ROLE_PROFILES", "RoleProfile", "best_fitting_role", "get_profile"]
