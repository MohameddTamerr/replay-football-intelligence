"""Non-destructive experimental tracklet reconciliation for scenario payloads."""

from __future__ import annotations

import copy
from typing import Any


def bbox_iou(a: dict[str, float] | None, b: dict[str, float] | None) -> float:
    if not a or not b:
        return 0.0
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


def duplicate_link_is_safe(evidence: dict[str, Any]) -> bool:
    """Conservative gate for overlapping duplicate records, not generic proximity merging."""
    return bool(
        evidence.get("overlap_frames", 0) >= 10
        and evidence.get("median_bbox_iou", 0.0) >= 0.90
        and evidence.get("median_pitch_distance_m", 99.0) <= 0.10
        and evidence.get("appearance_similarity", 0.0) >= 0.90
        and evidence.get("same_source_pixels_ratio", 0.0) >= 0.50
    )


def disjoint_tracklet_link_is_safe(evidence: dict[str, Any]) -> bool:
    """Require non-overlap, compatible semantics, short gap, motion, and appearance evidence."""
    return bool(
        evidence.get("temporal_overlap_frames", 1) == 0
        and 0 <= evidence.get("gap_ms", 10_000) <= 120
        and evidence.get("spatial_gap_m", 99.0) <= 1.5
        and evidence.get("appearance_similarity", 0.0) >= .85
        and evidence.get("team_compatible", False)
        and evidence.get("role_compatible", False)
    )


def movement_is_suspicious(distance_m: float, delta_ms: int, threshold_mps: float = 12.0) -> bool:
    return delta_ms > 0 and distance_m / (delta_ms / 1000.0) > threshold_mps


def classify_movement_evidence(event: dict[str, Any]) -> tuple[str, str]:
    """Classify diagnostic evidence without claiming ground-truth causality."""
    gap = event.get("gap_ms", 0)
    normalized = event.get("normalized_image_displacement_box_heights")
    image_component = event.get("image_motion_component_m")
    calibration_component = event.get("homography_change_component_m")
    similarity = event.get("appearance_similarity")
    if gap > 120:
        return "missing-observation artifact", "high"
    if calibration_component is not None and image_component is not None and calibration_component > .45 and calibration_component > 1.25 * max(image_component, .05):
        return "calibration/projection instability", "medium"
    if normalized is not None and normalized > 1.5 and similarity is not None and similarity < .60:
        return "identity switch", "low"
    if normalized is not None and normalized > .75:
        return "temporal association error", "medium"
    if normalized is not None and normalized > .25:
        return "detection localization error", "low"
    return "unknown", "low"


def reconcile_confirmed_duplicate(
    scenario: dict[str, Any], entity_a: str, entity_b: str, *,
    proposed_id: str, confidence: float, provenance: str,
) -> dict[str, Any]:
    """Merge a confirmed duplicate in a deep copy while retaining original tracker keys."""
    corrected = copy.deepcopy(scenario)
    entity_lookup = {entity["entity_id"]: entity for entity in corrected["entities"]}
    if entity_a not in entity_lookup or entity_b not in entity_lookup:
        raise ValueError("both entity IDs must exist")
    source_a, source_b = entity_lookup[entity_a], entity_lookup[entity_b]
    merged = copy.deepcopy(source_a)
    merged["entity_id"] = proposed_id
    merged["display_name"] = f"PROPOSED {source_a['display_name']}+{source_b['display_name']}"
    merged["team_id"] = source_a["team_id"] if source_a["team_id"] == source_b["team_id"] else "UNKNOWN"
    merged["team_provenance"] = "conflict_preserved_as_unknown" if source_a["team_id"] != source_b["team_id"] else source_a["team_provenance"]
    merged["original_tracker_ids"] = sorted({source_a["source_track_id"], source_b["source_track_id"]})
    merged["proposed_physical_player_id"] = proposed_id
    merged["identity_confidence"] = confidence
    merged["identity_provenance"] = provenance
    corrected["entities"] = [entity for entity in corrected["entities"] if entity["entity_id"] not in {entity_a, entity_b}] + [merged]

    for frame in corrected["frames"]:
        by_id = {sample["entity_id"]: sample for sample in frame["entities"]}
        candidates = [by_id[key] for key in (entity_a, entity_b) if key in by_id]
        frame["entities"] = [sample for sample in frame["entities"] if sample["entity_id"] not in {entity_a, entity_b}]
        if candidates:
            # Prefer direct observation; otherwise retain the first source deterministically.
            candidates.sort(key=lambda sample: (sample["observation_state"] != "observed", sample["source_frame_id"], sample["entity_id"]))
            selected = copy.deepcopy(candidates[0])
            selected["original_entity_id"] = selected["entity_id"]
            selected["entity_id"] = proposed_id
            selected["reconciliation_status"] = "confirmed_duplicate_record_selected"
            frame["entities"].append(selected)
        present = {sample["entity_id"] for sample in frame["entities"]}
        catalog = {entity["entity_id"] for entity in corrected["entities"]}
        frame["missing_entity_ids"] = sorted(catalog - present)
    corrected["source"] = copy.deepcopy(corrected["source"])
    corrected["source"]["experimental_reconciliation"] = {
        "non_destructive": True, "input_scenario_id": scenario["scenario_id"],
        "merged_duplicate_records": [entity_a, entity_b], "proposed_physical_player_id": proposed_id,
        "confidence": confidence, "provenance": provenance,
    }
    corrected["scenario_id"] = f"{scenario['scenario_id']}-phase3d12-experimental"
    corrected["title"] = f"{scenario['title']} — experimental reconciliation"
    corrected["validation"] = copy.deepcopy(corrected.get("validation", {}))
    corrected["validation"]["identity_note"] = "experimental proposed identities; original tracker keys preserved in entity/sample provenance"
    corrected["validation"]["unique_track_ids"] = len(corrected["entities"])
    corrected["validation"]["experimental_only"] = True
    return corrected
