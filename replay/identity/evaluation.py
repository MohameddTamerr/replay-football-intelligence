"""Human-ground-truth annotation and conservative metrics for Stage 5/5b.

Predictions are never promoted to labels. Metrics are unavailable until a human
marks records as verified and supplies the relevant jersey/player field.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


class IdentityGroundTruthRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video_id: str = Field(min_length=1)
    frame_id: int = Field(ge=0)
    timestamp_ms: Optional[int] = Field(None, ge=0)
    track_id: int = Field(ge=1)
    team: Optional[str] = None
    visible_jersey_number: Optional[int] = Field(None, ge=1, le=99)
    verified_player_id: Optional[str] = None
    jersey_visibility: str = "not_visible"  # readable, partial, unreadable, not_visible
    identity_certainty: str = "unverified"  # verified, uncertain, unverified
    camera_cut_boundary: bool = False
    notes: Optional[str] = None
    # Human-only fields.  They intentionally default to unknown.
    verified_team: Optional[str] = None
    occlusion_status: str = "unknown"  # none, partial, severe, unknown
    annotation_uncertainty: str = "unknown"  # certain, uncertain, unknown
    # Read-only review context; excluded from all ground-truth metric logic.
    model_team: Optional[str] = None
    review_crop_path: Optional[str] = None
    model_candidate_number: Optional[int] = Field(None, ge=1, le=99)
    model_ocr_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    model_crop_quality: Optional[float] = Field(None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_label_semantics(self) -> "IdentityGroundTruthRecord":
        if self.identity_certainty == "verified" and not self.verified_player_id:
            raise ValueError("verified identity requires verified_player_id")
        if self.jersey_visibility == "readable" and self.visible_jersey_number is None:
            raise ValueError("readable jersey requires visible_jersey_number")
        if self.jersey_visibility not in {"readable", "partial", "unreadable", "not_visible"}:
            raise ValueError("invalid jersey_visibility")
        if self.occlusion_status not in {"none", "partial", "severe", "unknown"}:
            raise ValueError("invalid occlusion_status")
        if self.annotation_uncertainty not in {"certain", "uncertain", "unknown"}:
            raise ValueError("invalid annotation_uncertainty")
        return self


def annotation_template(video_id: str, candidates: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Create unlabelled human-review records from OCR evidence candidates."""
    records = []
    for item in candidates:
        records.append({
            "video_id": video_id, "frame_id": item["frame_id"], "timestamp_ms": item.get("timestamp_ms"),
            "track_id": item["track_id"], "team": None,
            "visible_jersey_number": None, "verified_player_id": None,
            "jersey_visibility": "not_visible", "identity_certainty": "unverified",
            "camera_cut_boundary": False, "notes": None, "verified_team": None,
            "occlusion_status": "unknown", "annotation_uncertainty": "unknown",
            "review_crop_path": item.get("crop_path"),
            "model_team": item.get("team"),
            "model_candidate_number": item.get("normalized_number"),
            "model_ocr_confidence": item.get("ocr_confidence"),
            "model_crop_quality": item.get("crop_quality"),
        })
    return {
        "schema_version": "stage5b_ground_truth.1", "video_id": video_id,
        "disclaimer": "All label fields are null/default. Model values are review aids, not ground truth.",
        "records": records,
    }


def validate_annotation_records(
    records: Iterable[Dict[str, Any]],
    allowed_references: Optional[Dict[str, Set[Tuple[int, int]]]] = None,
) -> Dict[str, Any]:
    """Validate reviewer JSON without treating any model context as a label.

    ``allowed_references`` maps each video to reviewed ``(frame_id, track_id)``
    pairs.  Passing it rejects typos and cross-video/track associations.
    """
    errors: List[Dict[str, Any]] = []
    parsed: List[IdentityGroundTruthRecord] = []
    seen: Dict[Tuple[str, int, int], IdentityGroundTruthRecord] = {}
    for index, raw in enumerate(records):
        try:
            row = IdentityGroundTruthRecord.model_validate(raw)
        except Exception as exc:  # pydantic supplies the field-level details
            errors.append({"index": index, "kind": "schema", "detail": str(exc)})
            continue
        key = (row.video_id, row.frame_id, row.track_id)
        if allowed_references is not None:
            if row.video_id not in allowed_references:
                errors.append({"index": index, "kind": "video_reference", "detail": row.video_id})
            elif (row.frame_id, row.track_id) not in allowed_references[row.video_id]:
                errors.append({"index": index, "kind": "frame_track_reference", "detail": list(key)})
        prior = seen.get(key)
        if prior is not None:
            if prior.model_dump(exclude={"notes"}) != row.model_dump(exclude={"notes"}):
                errors.append({"index": index, "kind": "conflicting_annotation", "detail": list(key)})
            else:
                errors.append({"index": index, "kind": "duplicate_annotation", "detail": list(key)})
        else:
            seen[key] = row
            parsed.append(row)
    return {"valid": not errors, "records": parsed, "errors": errors,
            "valid_record_count": len(parsed)}


def evaluate_identity_labels(
    annotations: Iterable[IdentityGroundTruthRecord],
    stage5_tracks: Dict[int, Dict[str, Any]],
    stage5b_assignments: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Calculate only labels whose human annotation establishes the denominator."""
    rows = list(annotations)
    readable = [r for r in rows if r.jersey_visibility == "readable" and r.visible_jersey_number is not None]
    verified = [r for r in rows if r.identity_certainty == "verified" and r.verified_player_id]
    out: Dict[str, Any] = {
        "annotation_records": len(rows), "readable_jersey_labels": len(readable),
        "verified_identity_labels": len(verified), "metrics_are_ground_truth_based": bool(readable or verified),
    }
    if readable:
        correct = 0
        predicted = 0
        for label in readable:
            value = (stage5_tracks.get(label.track_id, {}).get("jersey") or {}).get("number")
            predicted += value is not None
            correct += value == label.visible_jersey_number
        out["jersey_recognition_accuracy"] = correct / len(readable)
        out["jersey_prediction_coverage"] = predicted / len(readable)
    else:
        out["jersey_recognition_accuracy"] = None
        out["jersey_prediction_coverage"] = None
    if verified:
        confirmed = [r for r in verified if stage5b_assignments.get(r.track_id, {}).get("identity_state") == "CONFIRMED"]
        correct_confirmed = sum(stage5b_assignments[r.track_id].get("player_id") == r.verified_player_id for r in confirmed)
        out["identity_confirmed_precision"] = correct_confirmed / len(confirmed) if confirmed else None
        out["identity_confirmed_recall"] = correct_confirmed / len(verified)
        out["incorrect_confirmed_assignments"] = len(confirmed) - correct_confirmed
    else:
        out.update({"identity_confirmed_precision": None, "identity_confirmed_recall": None,
                    "incorrect_confirmed_assignments": None})
    out["identity_consistency"] = None
    out["idf1"] = None
    out["unavailable_reason"] = "Requires frame-level multi-track ground truth" if not verified else "Track association labels insufficient for IDF1"
    return out
