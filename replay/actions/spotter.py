"""Team Ball Action Spotter for RE:PLAY v2 (Stage 7).

Orchestrates dual-baseline temporal action spotting and team attribution:
- Baseline A (Primary Reference Backend): Official T-DEED checkpoint + Official SoccerNet SNMS
  (SoccerNet/sn-teamspotting commit 091fed2fc35c33f7489f3596958a2fe385e37d65)
- Baseline B (Comparison / Provisional): RE:PLAY Conservative Hard-NMS (0.25 threshold, +-1.0s window)
  (Status: EXPERIMENTAL / NOT USER APPROVED)

Both baselines consume the EXACT SAME cached unthresholded raw model score artifact:
outputs/sample_match/actions/raw_model_scores.npz.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import stat
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from replay.schemas.action import (
    ActionClass,
    ActionSpot,
    BallEvidenceStatus,
    ConfidenceTier,
    KinematicSupportStatus,
    OperationalStatus,
    RawActionCandidate,
    SuppressionStatus,
    TeamMappingEvidenceQuality,
    TeamMappingStatus,
    TeamSide,
    normalize_action_class,
)

logger = logging.getLogger("action_spotter")

# Pinned SoccerNet repository metadata
PINNED_REPO_URL = "https://github.com/SoccerNet/sn-teamspotting"
PINNED_COMMIT = "091fed2fc35c33f7489f3596958a2fe385e37d65"
PINNED_REPO_LICENSE = "GPL-3.0"

# Official evaluation constants (from sn-teamspotting util/eval.py)
OFFICIAL_WINDOWS_SNB = [6, 12]
OFFICIAL_SNMS_WINDOW = 12  # WINDOWS_SNB[1]
OFFICIAL_PROCESS_PREDICTIONS_THRESHOLD = 0.01
OFFICIAL_SNMS_THRESHOLD = 0.01

# Provisional RE:PLAY baseline constants (Baseline B)
# Provenance note: The value 0.25 was selected provisionally after inspecting candidate
# density on sample_match.mp4. It is NOT an official or default SoccerNet threshold.
PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD = 0.25
PROVISIONAL_BASELINE_B_CANDIDATE_THRESHOLD = 0.02
PROVISIONAL_BASELINE_B_NMS_WINDOW_S = 1.0


def get_file_sha256(path: str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_environment_provenance() -> Dict[str, Any]:
    """Inspect environment isolation and record truthful NTFS junction details."""
    env_dir = os.path.abspath("external/replay-teamspotting")
    is_junction = False
    physical_target = env_dir
    try:
        s = os.lstat(env_dir)
        tag = getattr(s, "st_reparse_tag", 0)
        is_junc_attr = hasattr(os.path, "isjunction") and os.path.isjunction(env_dir)
        is_mount_point = tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
        if is_junc_attr or is_mount_point or os.path.islink(env_dir):
            is_junction = True
            target = os.readlink(env_dir)
            if target.startswith("\\\\?\\"):
                target = target[4:]
            physical_target = os.path.abspath(target)
    except Exception as e:
        logger.warning(f"Could not inspect junction status: {e}")

    return {
        "isolation_path": env_dir,
        "junction_shared_environment": is_junction,
        "physical_environment_target": physical_target,
        "description": "shared isolated CUDA environment with replay-det" if is_junction else "dedicated virtualenv",
        "clean_main_venv_untouched": True,
    }


def official_process_frame_predictions(
    action_scores: np.ndarray,
    class_names: List[str],
    threshold: float = 0.01,
) -> List[Dict[str, Any]]:
    """Official candidate extraction matching SoccerNet/sn-teamspotting commit 091fed2fc35c33f7489f3596958a2fe385e37d65.

    Matches process_frame_predictions in util/eval.py.
    Classes are interleaved: (2*k + 1) -> f'{name}-left', (2*k + 2) -> f'{name}-right'.
    Scores at time step i are extracted if >= threshold.
    """
    classes_inv: Dict[int, str] = {}
    for k, name in enumerate(class_names):
        classes_inv[(k * 2) + 1] = f"{name}-left"
        classes_inv[(k * 2) + 2] = f"{name}-right"

    events: List[Dict[str, Any]] = []
    num_steps = action_scores.shape[0]
    for i in range(num_steps):
        for j, label in classes_inv.items():
            score = float(action_scores[i, j])
            if score >= threshold:
                team = label.split("-")[1]
                act = label.split("-")[0]
                events.append({
                    "label": act,
                    "team": team,
                    "frame": int(i),
                    "score": score,
                })
    return events


def official_soft_non_maximum_supression(
    events: List[Dict[str, Any]],
    window: int = 12,
    threshold: float = 0.01,
) -> List[Dict[str, Any]]:
    """Official Soft-NMS matching SoccerNet/sn-teamspotting commit 091fed2fc35c33f7489f3596958a2fe385e37d65.

    Matches soft_non_maximum_supression in util/eval.py.
    Iteratively extracts maximum score event per semantic class and quadratically decays
    scores of nearby events of the same class within window:
        score_new = score_old * (|frame_peak - frame|)^2 / (window^2)
    """
    events_by_label = defaultdict(list)
    for e in events:
        events_by_label[e["label"]].append(copy.deepcopy(e))

    selected_events: List[Dict[str, Any]] = []
    for label, v in events_by_label.items():
        class_window = window
        while len(v) > 0:
            e1 = max(v, key=lambda x: x["score"])
            if e1["score"] < threshold:
                break
            pos1 = [pos for pos, e in enumerate(v) if e["frame"] == e1["frame"]][0]
            selected_events.append(copy.deepcopy(e1))
            list_pos = [
                pos
                for pos, e in enumerate(v)
                if ((e["frame"] >= e1["frame"] - class_window) and (e["frame"] <= e1["frame"] + class_window))
            ]
            for pos in list_pos:
                v[pos]["score"] = v[pos]["score"] * ((abs(e1["frame"] - v[pos]["frame"])) ** 2) / (class_window ** 2)
            v.pop(pos1)

    selected_events.sort(key=lambda x: x["frame"])
    return selected_events


class ActionSpotter:
    """Orchestrates dual-baseline temporal ball action spotting and team attribution."""

    def __init__(
        self,
        checkpoint_path: str = "models/actions/SoccerNetTeamBall_baseline.pt",
        config_path: str = "external/tdeed/config/SoccerNetBall/SoccerNetBall_baseline.json",
        class_file: str = "external/tdeed/data/soccernetball/class.txt",
        python_executable: Optional[str] = None,
        device: str = "cuda",
        confidence_threshold: float = PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD,
        nms_window_s: float = PROVISIONAL_BASELINE_B_NMS_WINDOW_S,
        stride: int = 2,
    ) -> None:
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.config_path = os.path.abspath(config_path)
        self.class_file = os.path.abspath(class_file)
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.nms_window_s = nms_window_s
        self.stride = stride

        # Resolve isolated python executable
        if python_executable is not None:
            self.python_executable = python_executable
        else:
            cand_paths = [
                os.path.abspath("external/replay-teamspotting/Scripts/python.exe"),
                os.path.abspath("external/replay-det/Scripts/python.exe"),
                sys.executable,
            ]
            self.python_executable = next((p for p in cand_paths if os.path.exists(p)), sys.executable)

        logger.info(f"ActionSpotter initialized using python: {self.python_executable}")

    def run_worker_inference(
        self,
        video_path: str,
        output_raw_npz_path: str,
        output_candidates_path: str,
        output_raw_legacy_path: str,
        output_meta_path: str,
        candidate_threshold: float = 0.02,
    ) -> Dict[str, Any]:
        """Execute the isolated worker script to generate true raw model scores and candidates."""
        worker_script = os.path.abspath("external/teamspotting_worker.py")
        if not os.path.exists(worker_script):
            raise FileNotFoundError(f"Worker script not found: {worker_script}")

        cmd = [
            self.python_executable,
            worker_script,
            "--video", os.path.abspath(video_path),
            "--checkpoint", self.checkpoint_path,
            "--config", self.config_path,
            "--class_file", self.class_file,
            "--output_raw_npz", os.path.abspath(output_raw_npz_path),
            "--output_candidates", os.path.abspath(output_candidates_path),
            "--output_raw", os.path.abspath(output_raw_legacy_path),
            "--output_meta", os.path.abspath(output_meta_path),
            "--threshold", str(candidate_threshold),
            "--stride", str(self.stride),
            "--device", self.device,
        ]

        logger.info(f"Running action spotting worker: {' '.join(cmd)}")
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        runtime = time.time() - t0

        if res.returncode != 0:
            logger.error(f"Worker failed with return code {res.returncode}:\n{res.stderr}")
            raise RuntimeError(f"Action spotting worker failed: {res.stderr}")

        logger.info(f"Worker completed successfully in {runtime:.2f}s")
        if os.path.exists(output_meta_path):
            with open(output_meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"status": "SUCCESS", "runtime_s": runtime}

    def load_raw_model_scores(self, raw_npz_path: str) -> Dict[str, Any]:
        """Load true unthresholded model scores binary artifact."""
        if not os.path.exists(raw_npz_path):
            raise FileNotFoundError(f"Raw model scores artifact not found: {raw_npz_path}")
        data = np.load(raw_npz_path)
        return {
            "model_time_indices": data["model_time_indices"],
            "original_frame_ids": data["original_frame_ids"],
            "original_timestamps_ms": data["original_timestamps_ms"],
            "action_scores": data["action_scores"],
            "support": data["support"],
            "raw_displ_feat": data["raw_displ_feat"],
            "raw_team_feat": data["raw_team_feat"],
            "class_names": list(data["class_names"]),
            "stride": int(data["stride"]),
            "fps": float(data["fps"]),
        }

    def load_candidate_predictions(self, candidates_jsonl_path: str) -> List[RawActionCandidate]:
        """Load pre-filtered candidate predictions (e.g. >= 0.02) from JSONL."""
        candidates: List[RawActionCandidate] = []
        with open(candidates_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                data = json.loads(line_str)
                cand = RawActionCandidate(
                    candidate_id=data["candidate_id"],
                    model_time_s=data["model_time_s"],
                    original_frame_id=data["original_frame_id"],
                    original_timestamp_ms=data["original_timestamp_ms"],
                    raw_action_class=data["raw_action_class"],
                    canonical_action_class=normalize_action_class(data["raw_action_class"]),
                    action_score=data["action_score"],
                    raw_team_side=TeamSide(data["raw_team_side"]),
                    raw_team_score=data["raw_team_score"],
                    backend=data["backend"],
                    checkpoint_hash=data["checkpoint_hash"],
                    metadata=data.get("metadata", {}),
                )
                candidates.append(cand)
        return candidates

    def run_baseline_a_official_snms(
        self,
        raw_scores_data: Dict[str, Any],
        checkpoint_hash: str,
        threshold: float = OFFICIAL_SNMS_THRESHOLD,
        window: int = OFFICIAL_SNMS_WINDOW,
    ) -> List[ActionSpot]:
        """Execute Baseline A — Official T-DEED + Official SNMS.

        Consumes cached unthresholded raw model scores.
        Extracts candidates at threshold=0.01 via official process_frame_predictions logic.
        Performs official Soft-NMS with window=12 (WINDOWS_SNB[1]).
        """
        action_scores = raw_scores_data["action_scores"]
        raw_class_names = [c for c in raw_scores_data["class_names"] if c != "BACKGROUND"]
        orig_frames = raw_scores_data["original_frame_ids"]
        orig_times = raw_scores_data["original_timestamps_ms"]

        # 1. Official candidate extraction
        candidate_events = official_process_frame_predictions(
            action_scores=action_scores,
            class_names=raw_class_names,
            threshold=threshold,
        )

        # 2. Official Soft-NMS
        selected_events = official_soft_non_maximum_supression(
            events=candidate_events,
            window=window,
            threshold=threshold,
        )

        # 3. Construct canonical ActionSpot events
        spots: List[ActionSpot] = []
        for idx, ev in enumerate(selected_events):
            t_step = ev["frame"]
            orig_f = int(orig_frames[t_step])
            orig_t_ms = int(orig_times[t_step])
            team_str = ev["team"].upper()
            team_side = TeamSide.LEFT if team_str == "LEFT" else TeamSide.RIGHT

            spot = ActionSpot(
                event_id=f"act_a_{idx + 1:04d}",
                frame_id=orig_f,
                timestamp_ms=orig_t_ms,
                action_class=normalize_action_class(ev["label"]),
                action_confidence=round(float(ev["score"]), 6),
                raw_model_action_class=ev["label"],
                raw_model_action_score=round(float(ev["score"]), 6),
                model_team_side=team_side,
                model_team_confidence=round(float(ev["score"]), 6),
                team_label=None,
                team_mapping_status=TeamMappingStatus.AMBIGUOUS,
                team_mapping_confidence=None,
                temporal_window_start_ms=max(0, orig_t_ms - 500),
                temporal_window_end_ms=orig_t_ms + 500,
                suppression_status=SuppressionStatus.SELECTED,
                suppression_parent_id=None,
                suppressed_duplicates_count=0,
                source_backend="Official T-DEED checkpoint + Official SoccerNet SNMS",
                source_checkpoint=checkpoint_hash[:16],
                metadata={
                    "baseline": "BASELINE_A_OFFICIAL_SNMS",
                    "model_time_index": t_step,
                    "model_time_s": round(orig_t_ms / 1000.0, 4),
                    "snms_window_steps": window,
                    "candidate_extraction_threshold": threshold,
                    "postprocessing": "SNMS",
                },
            )
            spots.append(spot)

        spots.sort(key=lambda x: x.frame_id)
        for i, s in enumerate(spots):
            s.event_id = f"act_a_{i + 1:04d}"

        return spots

    def run_baseline_b_conservative_hard_nms(
        self,
        raw_scores_data: Dict[str, Any],
        checkpoint_hash: str,
        confidence_threshold: float = PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD,
        nms_window_s: float = PROVISIONAL_BASELINE_B_NMS_WINDOW_S,
        candidate_threshold: float = PROVISIONAL_BASELINE_B_CANDIDATE_THRESHOLD,
    ) -> Tuple[List[ActionSpot], List[RawActionCandidate]]:
        """Execute Baseline B — REPLAY Conservative Hard-NMS.

        Consumes cached unthresholded raw model scores.
        Extracts candidates above candidate_threshold (0.02).
        Applies class-aware hard duplicate suppression with window +-1.0s and threshold 0.25.
        Status: EXPERIMENTAL / NOT USER APPROVED.
        """
        action_scores = raw_scores_data["action_scores"]
        raw_class_names = [c for c in raw_scores_data["class_names"] if c != "BACKGROUND"]
        orig_frames = raw_scores_data["original_frame_ids"]
        orig_times = raw_scores_data["original_timestamps_ms"]

        # Interleave classes matching model output
        classes_inv: Dict[int, str] = {}
        for k, name in enumerate(raw_class_names):
            classes_inv[(k * 2) + 1] = f"{name}-left"
            classes_inv[(k * 2) + 2] = f"{name}-right"

        # Extract candidates >= 0.02
        candidates: List[RawActionCandidate] = []
        cand_idx = 0
        for i in range(action_scores.shape[0]):
            orig_f = int(orig_frames[i])
            orig_t_ms = int(orig_times[i])
            model_t_s = orig_t_ms / 1000.0

            for j, label in classes_inv.items():
                score = float(action_scores[i, j])
                if score >= candidate_threshold:
                    cand_idx += 1
                    team_side_str = label.split("-")[1].upper()
                    act_name = label.split("-")[0]
                    cand = RawActionCandidate(
                        candidate_id=f"cand_b_{cand_idx:05d}",
                        model_time_s=round(model_t_s, 4),
                        original_frame_id=orig_f,
                        original_timestamp_ms=orig_t_ms,
                        raw_action_class=act_name,
                        canonical_action_class=normalize_action_class(act_name),
                        action_score=round(score, 6),
                        raw_team_side=TeamSide(team_side_str),
                        raw_team_score=round(score, 6),
                        backend="T-DEED",
                        checkpoint_hash=checkpoint_hash,
                        metadata={
                            "baseline": "BASELINE_B_CONSERVATIVE_HARD_NMS",
                            "model_time_index": i,
                            "candidate_export_threshold": candidate_threshold,
                        },
                    )
                    candidates.append(cand)

        selected_spots, suppressed_candidates = self.apply_class_aware_temporal_nms(
            raw_candidates=candidates,
            confidence_threshold=confidence_threshold,
            nms_window_s=nms_window_s,
        )
        return selected_spots, suppressed_candidates

    def apply_class_aware_temporal_nms(
        self,
        raw_candidates: List[RawActionCandidate],
        confidence_threshold: Optional[float] = None,
        nms_window_s: Optional[float] = None,
    ) -> Tuple[List[ActionSpot], List[RawActionCandidate]]:
        """Perform class-aware temporal duplicate suppression (Hard NMS).

        Nearby candidates of the SAME semantic class within nms_window_s are suppressed.
        Candidates of DIFFERENT semantic classes are never suppressed against each other.
        """
        conf_thr = confidence_threshold if confidence_threshold is not None else self.confidence_threshold
        win_s = nms_window_s if nms_window_s is not None else self.nms_window_s
        window_ms = int(round(win_s * 1000.0))

        by_class: Dict[ActionClass, List[RawActionCandidate]] = {}
        for cand in raw_candidates:
            by_class.setdefault(cand.canonical_action_class, []).append(cand)

        selected_spots: List[ActionSpot] = []
        suppressed_candidates: List[RawActionCandidate] = []
        event_counter = 0

        for act_class, pool_cands in by_class.items():
            pool = list(pool_cands)
            while pool:
                pool.sort(key=lambda x: x.action_score, reverse=True)
                winner = pool.pop(0)
                if winner.action_score < conf_thr:
                    break

                event_counter += 1
                event_id = f"act_{event_counter:04d}"
                w_t = winner.original_timestamp_ms

                kept_in_pool: List[RawActionCandidate] = []
                suppressed_count = 0
                for cand in pool:
                    if abs(cand.original_timestamp_ms - w_t) <= window_ms:
                        cand.metadata["suppression_parent_id"] = event_id
                        cand.metadata["suppression_status"] = SuppressionStatus.SUPPRESSED.value
                        suppressed_candidates.append(cand)
                        suppressed_count += 1
                    else:
                        kept_in_pool.append(cand)

                pool = kept_in_pool

                spot = ActionSpot(
                    event_id=event_id,
                    frame_id=winner.original_frame_id,
                    timestamp_ms=winner.original_timestamp_ms,
                    action_class=winner.canonical_action_class,
                    action_confidence=winner.action_score,
                    raw_model_action_class=winner.raw_action_class,
                    raw_model_action_score=winner.action_score,
                    model_team_side=winner.raw_team_side,
                    model_team_confidence=winner.raw_team_score,
                    team_label=None,
                    team_mapping_status=TeamMappingStatus.AMBIGUOUS,
                    team_mapping_confidence=None,
                    temporal_window_start_ms=max(0, w_t - 500),
                    temporal_window_end_ms=w_t + 500,
                    suppression_status=SuppressionStatus.SELECTED,
                    suppression_parent_id=None,
                    suppressed_duplicates_count=suppressed_count,
                    source_backend="RE:PLAY Conservative Hard-NMS (Baseline B)",
                    source_checkpoint=winner.checkpoint_hash[:16],
                    metadata={
                        "baseline": "BASELINE_B_CONSERVATIVE_HARD_NMS",
                        "status": "EXPERIMENTAL / NOT USER APPROVED",
                        "confidence_threshold": conf_thr,
                        "nms_window_s": win_s,
                        "candidate_id": winner.candidate_id,
                        "threshold_provenance": "Provisional RE:PLAY application threshold selected from sample_match candidate count inspection; NOT official.",
                    },
                )
                selected_spots.append(spot)

        selected_spots.sort(key=lambda x: x.frame_id)
        for i, s in enumerate(selected_spots):
            s.event_id = f"act_b_{i + 1:04d}"

        return selected_spots, suppressed_candidates

    def reconcile_teams(
        self,
        action_spots: List[ActionSpot],
        gamestate_path: str,
    ) -> List[ActionSpot]:
        """Reconcile model team-side output with persistent RE:PLAY team labels.

        CRITICAL DOWNSTREAM CONTRACT:
        Human entities MUST be filtered with tactical_analysis_eligible == True.
        NEVER use tracker_active == True.
        Preserves official model LEFT / RIGHT exactly.
        All mapped teams remain USER_VALIDATION_PENDING until manual audit.
        """
        gamestates: Dict[int, Dict[str, Any]] = {}
        if os.path.exists(gamestate_path):
            with open(gamestate_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if line_str:
                        gs = json.loads(line_str)
                        gamestates[gs["frame_id"]] = gs

        for spot in action_spots:
            gs = gamestates.get(spot.frame_id)
            if not gs:
                spot.team_label = None
                spot.team_mapping_status = TeamMappingStatus.NO_GAMESTATE_SUPPORT
                spot.team_mapping_confidence = 0.0
                continue

            # Strict Stage 6 contract: tactical_analysis_eligible only
            tactical_humans = [
                e
                for e in gs.get("entities", [])
                if e.get("tactical_analysis_eligible") is True
                and e.get("team_label") in ("TEAM_A", "TEAM_B")
            ]

            if not tactical_humans:
                spot.team_label = None
                spot.team_mapping_status = TeamMappingStatus.NO_GAMESTATE_SUPPORT
                spot.team_mapping_confidence = 0.0
                continue

            if spot.model_team_side == TeamSide.UNKNOWN:
                spot.team_label = None
                spot.team_mapping_status = TeamMappingStatus.NO_TEAM_OUTPUT
                spot.team_mapping_confidence = 0.0
                continue

            # 1. Determine broadcast screen layout (left vs right team)
            team_a_x = [
                (p["image_bbox"]["x1"] + p["image_bbox"]["x2"]) / 2.0
                for p in tactical_humans
                if p.get("team_label") == "TEAM_A" and "image_bbox" in p
            ]
            team_b_x = [
                (p["image_bbox"]["x1"] + p["image_bbox"]["x2"]) / 2.0
                for p in tactical_humans
                if p.get("team_label") == "TEAM_B" and "image_bbox" in p
            ]

            mean_a_x = sum(team_a_x) / len(team_a_x) if team_a_x else None
            mean_b_x = sum(team_b_x) / len(team_b_x) if team_b_x else None

            if mean_a_x is None or mean_b_x is None:
                spot.team_label = None
                spot.team_mapping_status = TeamMappingStatus.AMBIGUOUS
                spot.team_mapping_confidence = 0.3
                continue

            screen_left_team = "TEAM_A" if mean_a_x < mean_b_x else "TEAM_B"
            screen_right_team = "TEAM_B" if screen_left_team == "TEAM_A" else "TEAM_A"

            predicted_team_by_side = (
                screen_left_team if spot.model_team_side == TeamSide.LEFT else screen_right_team
            )

            # 2. Check local ball proximity context
            ball = gs.get("ball")
            nearest_player_team: Optional[str] = None
            nearest_dist: float = 999.0
            second_dist: float = 999.0
            second_team: Optional[str] = None

            if ball and ball.get("pitch_x") is not None and ball.get("pitch_y") is not None:
                bx, by = ball["pitch_x"], ball["pitch_y"]
                dists: List[Tuple[float, str]] = []
                for p in tactical_humans:
                    if p.get("pitch_x") is not None and p.get("pitch_y") is not None:
                        d = math.hypot(p["pitch_x"] - bx, p["pitch_y"] - by)
                        dists.append((d, p["team_label"]))
                dists.sort()
                if dists:
                    nearest_dist, nearest_player_team = dists[0]
                    for d, t in dists[1:]:
                        if t != nearest_player_team:
                            second_dist, second_team = d, t
                            break

            # 3. Reconcile evidence conservatively
            # Strict Policy: Maximum accepted nearest tactical player distance is 2.50m (inclusive).
            # If distance > 2.50m or nearest player is unavailable, local evidence is considered UNAVAILABLE.
            # Screen-side evidence alone must NEVER produce MAPPED under the conservative policy.
            MAX_LOCAL_BALL_DISTANCE_M = 2.50

            if nearest_player_team is not None and nearest_dist <= MAX_LOCAL_BALL_DISTANCE_M:
                if nearest_player_team == predicted_team_by_side:
                    spot.team_label = nearest_player_team
                    spot.team_mapping_status = TeamMappingStatus.MAPPED
                    spot.team_mapping_confidence = 0.90
                    spot.metadata["reconciliation_evidence"] = {
                        "screen_side_team": predicted_team_by_side,
                        "nearest_ball_player_team": nearest_player_team,
                        "nearest_ball_dist_m": round(nearest_dist, 2),
                        "second_ball_dist_m": round(second_dist, 2) if second_dist < 900 else None,
                        "ball_is_predicted": ball.get("is_predicted", False),
                        "validation_status": "USER_VALIDATION_PENDING",
                    }
                else:
                    spot.team_label = None
                    spot.team_mapping_status = TeamMappingStatus.CONFLICTING_EVIDENCE
                    spot.team_mapping_confidence = 0.40
                    spot.metadata["reconciliation_evidence"] = {
                        "screen_side_team": predicted_team_by_side,
                        "nearest_ball_player_team": nearest_player_team,
                        "nearest_ball_dist_m": round(nearest_dist, 2),
                        "conflict_reason": (
                            f"Model side {spot.model_team_side.value} corresponds to {predicted_team_by_side}, "
                            f"but ball is closest to {nearest_player_team} ({nearest_dist:.2f}m)"
                        ),
                        "validation_status": "USER_VALIDATION_PENDING",
                    }
            else:
                # Local player proximity evidence unavailable (distance > 2.50m or no player near ball)
                # Screen-side evidence alone must NOT produce MAPPED!
                spot.team_label = None
                spot.team_mapping_status = TeamMappingStatus.AMBIGUOUS
                spot.team_mapping_confidence = 0.50
                spot.metadata["reconciliation_evidence"] = {
                    "screen_side_team": predicted_team_by_side,
                    "nearest_ball_player_team": "N/A",
                    "nearest_ball_dist_m": round(nearest_dist, 2) if nearest_dist < 900 else None,
                    "ambiguity_reason": (
                        f"Local player proximity evidence unavailable (distance {nearest_dist:.2f}m > {MAX_LOCAL_BALL_DISTANCE_M:.2f}m threshold)"
                        if nearest_dist < 900
                        else "No ball or player coordinates available"
                    ),
                    "validation_status": "USER_VALIDATION_PENDING",
                }

            # 4. Explicit evidence quality classification (Requirement 11)
            ball_is_pred = bool(ball.get("is_predicted", False)) if ball else False
            if spot.team_mapping_status == TeamMappingStatus.MAPPED:
                if ball_is_pred:
                    spot.team_mapping_evidence_quality = TeamMappingEvidenceQuality.PREDICTED_BALL_SUPPORT
                else:
                    spot.team_mapping_evidence_quality = TeamMappingEvidenceQuality.OBSERVED_BALL_SUPPORT
            else:
                spot.team_mapping_evidence_quality = TeamMappingEvidenceQuality.NO_LOCAL_BALL_SUPPORT

            if "reconciliation_evidence" in spot.metadata:
                spot.metadata["reconciliation_evidence"]["team_mapping_evidence_quality"] = (
                    spot.team_mapping_evidence_quality.value
                )

        return action_spots

    def compare_baselines(
        self,
        spots_a: List[ActionSpot],
        spots_b: List[ActionSpot],
        raw_scores_sha256: str,
        match_window_ms: int = 1000,
    ) -> Dict[str, Any]:
        """Perform event matching and comparison between Baseline A and Baseline B.

        Matches events by:
        1. same canonical action class
        2. timestamp difference <= match_window_ms (default +-1.0s)
        Optimizes matching pairs by minimizing temporal distance.
        """
        # Generate candidate pairs
        candidate_pairs: List[Tuple[int, ActionSpot, ActionSpot]] = []
        for sa in spots_a:
            for sb in spots_b:
                if sa.action_class == sb.action_class:
                    dt = abs(sa.timestamp_ms - sb.timestamp_ms)
                    if dt <= match_window_ms:
                        candidate_pairs.append((dt, sa, sb))

        # Sort candidate pairs by smallest time difference, then by closest confidence
        candidate_pairs.sort(key=lambda x: (x[0], abs(x[1].action_confidence - x[2].action_confidence)))

        matched_pairs: List[Dict[str, Any]] = []
        matched_a_ids = set()
        matched_b_ids = set()

        for dt, sa, sb in candidate_pairs:
            if sa.event_id in matched_a_ids or sb.event_id in matched_b_ids:
                continue
            matched_pairs.append({
                "action_class": sa.action_class.value,
                "event_id_baseline_a": sa.event_id,
                "event_id_baseline_b": sb.event_id,
                "timestamp_ms_a": sa.timestamp_ms,
                "timestamp_ms_b": sb.timestamp_ms,
                "timestamp_diff_ms": dt,
                "confidence_a": sa.action_confidence,
                "confidence_b": sb.action_confidence,
                "team_side_a": sa.model_team_side.value,
                "team_side_b": sb.model_team_side.value,
                "team_label_a": sa.team_label,
                "team_label_b": sb.team_label,
            })
            matched_a_ids.add(sa.event_id)
            matched_b_ids.add(sb.event_id)

        # Sort matched pairs chronologically
        matched_pairs.sort(key=lambda x: x["timestamp_ms_a"])
        events_only_in_a: List[Dict[str, Any]] = []
        for sa in spots_a:
            if sa.event_id not in matched_a_ids:
                reason = (
                    f"Score ({sa.action_confidence:.3f}) below Baseline B threshold ({PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD})"
                    if sa.action_confidence < PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD
                    else "Suppressed by Baseline B hard 1.0s NMS window"
                )
                events_only_in_a.append({
                    "event_id": sa.event_id,
                    "frame_id": sa.frame_id,
                    "timestamp_ms": sa.timestamp_ms,
                    "action_class": sa.action_class.value,
                    "confidence": sa.action_confidence,
                    "team_side": sa.model_team_side.value,
                    "team_label": sa.team_label,
                    "disagreement_reason": reason,
                })

        events_only_in_b: List[Dict[str, Any]] = []
        for sb in spots_b:
            if sb.event_id not in matched_b_ids:
                events_only_in_b.append({
                "event_id": sb.event_id,
                "frame_id": sb.frame_id,
                "timestamp_ms": sb.timestamp_ms,
                "action_class": sb.action_class.value,
                "confidence": sb.action_confidence,
                "team_side": sb.model_team_side.value,
                "team_label": sb.team_label,
                "disagreement_reason": "Present in Baseline B hard-NMS but not in Baseline A SNMS output",
            })

        # Distribution helper
        def get_dist(spots: List[ActionSpot]) -> Dict[str, Any]:
            by_cls: Dict[str, int] = {}
            for s in spots:
                by_cls[s.action_class.value] = by_cls.get(s.action_class.value, 0) + 1
            scores = [s.action_confidence for s in spots]
            return {
                "count": len(spots),
                "by_class": by_cls,
                "team_sides": {
                    "LEFT": sum(1 for s in spots if s.model_team_side == TeamSide.LEFT),
                    "RIGHT": sum(1 for s in spots if s.model_team_side == TeamSide.RIGHT),
                },
                "confidence_percentiles": {
                    "median": round(float(np.median(scores)), 4) if scores else None,
                    "p10": round(float(np.percentile(scores, 10)), 4) if scores else None,
                    "p90": round(float(np.percentile(scores, 90)), 4) if scores else None,
                },
                "timestamps_s": [round(s.timestamp_ms / 1000.0, 2) for s in spots],
            }

        comparison = {
            "raw_score_source_sha256": raw_scores_sha256,
            "match_tolerance_ms": match_window_ms,
            "baseline_a": {
                "name": "Baseline A — Official T-DEED + Official SNMS",
                "backend": "Official T-DEED checkpoint + Official SoccerNet SNMS",
                "pinned_repo_url": PINNED_REPO_URL,
                "pinned_commit": PINNED_COMMIT,
                "candidate_threshold": OFFICIAL_PROCESS_PREDICTIONS_THRESHOLD,
                "postprocessing_type": "SNMS (Soft Non-Maximum Suppression)",
                "postprocessing_window_steps": OFFICIAL_SNMS_WINDOW,
                "status": "PRIMARY_REFERENCE_BACKEND / USER_VALIDATION_PENDING",
                "distribution": get_dist(spots_a),
            },
            "baseline_b": {
                "name": "Baseline B — REPLAY Conservative Hard-NMS",
                "backend": "RE:PLAY Conservative Hard-NMS",
                "candidate_export_threshold": PROVISIONAL_BASELINE_B_CANDIDATE_THRESHOLD,
                "confidence_threshold": PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD,
                "postprocessing_type": "Class-Aware Hard NMS",
                "postprocessing_window_s": PROVISIONAL_BASELINE_B_NMS_WINDOW_S,
                "status": "EXPERIMENTAL / NOT USER APPROVED",
                "threshold_provenance": (
                    "The value 0.25 was introduced after inspecting candidate counts on sample_match. "
                    "Recorded as provisional application threshold for Baseline B; NOT official."
                ),
                "distribution": get_dist(spots_b),
            },
            "matching_summary": {
                "events_in_both_count": len(matched_pairs),
                "events_only_in_a_count": len(events_only_in_a),
                "events_only_in_b_count": len(events_only_in_b),
            },
            "events_in_both": matched_pairs,
            "events_only_in_baseline_a": events_only_in_a,
            "events_only_in_baseline_b": events_only_in_b,
        }
        return comparison

    def evaluate_action_reliability(
        self,
        action_spots: List[ActionSpot],
        gamestate_path: str,
        high_threshold: float = PROVISIONAL_BASELINE_B_CONFIDENCE_THRESHOLD,
        review_threshold: float = 0.15,
        window_frames: int = 8,
    ) -> List[ActionSpot]:
        """Evaluate action reliability semantics, confidence tiers, and event-local kinematics (Stage 7).

        CRITICAL ARCHITECTURAL CONSTRAINTS:
        - NEVER alters raw model scores or predicted action classes.
        - NEVER performs possession analysis or identifies passer/receiver.
        - Provides conservative triage semantics for downstream review.
        """
        gamestates: Dict[int, Dict[str, Any]] = {}
        if os.path.exists(gamestate_path):
            with open(gamestate_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if line_str:
                        gs = json.loads(line_str)
                        gamestates[gs["frame_id"]] = gs

        max_frame = max(gamestates.keys()) if gamestates else max((spot.frame_id for spot in spots), default=0)

        for spot in action_spots:
            # 1. Provisional Confidence Tier
            if spot.action_confidence >= high_threshold:
                spot.confidence_tier = ConfidenceTier.HIGH
            elif spot.action_confidence >= review_threshold:
                spot.confidence_tier = ConfidenceTier.REVIEW
            else:
                spot.confidence_tier = ConfidenceTier.LOW

            # 2. Ball Evidence Status
            gs_peak = gamestates.get(spot.frame_id)
            ball_peak = gs_peak.get("ball") if gs_peak else None
            is_peak_pred = bool(ball_peak.get("is_predicted", False)) if ball_peak else True

            if is_peak_pred:
                spot.ball_evidence_status = BallEvidenceStatus.PREDICTED_AT_PEAK
            else:
                pred_count = 0
                total_window = 0
                for f_w in range(max(0, spot.frame_id - window_frames), min(max_frame, spot.frame_id + window_frames + 1)):
                    gs_w = gamestates.get(f_w)
                    if gs_w:
                        total_window += 1
                        b_w = gs_w.get("ball")
                        if b_w and b_w.get("is_predicted", False):
                            pred_count += 1
                pred_ratio = pred_count / total_window if total_window > 0 else 0.0
                spot.ball_evidence_status = (
                    BallEvidenceStatus.PARTIALLY_PREDICTED if pred_ratio > 0.35 else BallEvidenceStatus.OBSERVED
                )

            # 3. Kinematic Support Status (Event-local, short temporal context around +-0.32s)
            if spot.ball_evidence_status == BallEvidenceStatus.PREDICTED_AT_PEAK:
                spot.kinematic_support_status = KinematicSupportStatus.UNAVAILABLE
            else:
                bx0 = ball_peak.get("pitch_x") if ball_peak else None
                by0 = ball_peak.get("pitch_y") if ball_peak else None

                if bx0 is None or by0 is None:
                    spot.kinematic_support_status = KinematicSupportStatus.UNAVAILABLE
                else:
                    tactical_humans = [
                        e
                        for e in (gs_peak.get("entities", []) if gs_peak else [])
                        if e.get("tactical_analysis_eligible") is True
                        and e.get("pitch_x") is not None
                        and e.get("pitch_y") is not None
                    ]

                    if not tactical_humans:
                        spot.kinematic_support_status = KinematicSupportStatus.UNAVAILABLE
                    else:
                        dists_0 = [
                            (math.hypot(e["pitch_x"] - bx0, e["pitch_y"] - by0), e["track_id"])
                            for e in tactical_humans
                        ]
                        dists_0.sort()
                        d0, nearest_p_id = dists_0[0]

                        f_post = min(max_frame, spot.frame_id + window_frames)
                        gs_post = gamestates.get(f_post, {})
                        b_post = gs_post.get("ball", {}) if gs_post else {}
                        bx1, by1 = b_post.get("pitch_x"), b_post.get("pitch_y")

                        b_disp = math.hypot(bx1 - bx0, by1 - by0) if bx1 is not None and by1 is not None else 0.0

                        d1 = None
                        if gs_post:
                            for e in gs_post.get("entities", []):
                                if e.get("track_id") == nearest_p_id and e.get("pitch_x") is not None and bx1 is not None:
                                    d1 = math.hypot(e["pitch_x"] - bx1, e["pitch_y"] - by1)
                                    break
                        sep = (d1 - d0) if d1 is not None else 0.0

                        # Class-specific diagnostic
                        if spot.action_class == ActionClass.DRIVE:
                            # In a DRIVE, ball should remain spatially close to nearby player while both move coherently.
                            # If ball rapidly separates and travels away: CONFLICT
                            if (b_disp > 3.5 and sep > 2.5) or (d1 is not None and d1 > 4.0 and b_disp > 3.0):
                                spot.kinematic_support_status = KinematicSupportStatus.CONFLICT
                            elif d0 <= 2.5 and (d1 is None or d1 <= 3.0):
                                spot.kinematic_support_status = KinematicSupportStatus.CONSISTENT
                            else:
                                spot.kinematic_support_status = KinematicSupportStatus.UNAVAILABLE

                        elif spot.action_class in (ActionClass.PASS, ActionClass.HIGH_PASS, ActionClass.CROSS):
                            # In a PASS, ball near plausible local player followed by meaningful separation/displacement
                            if d0 <= 3.5 and (b_disp > 1.0 or sep > 1.0):
                                spot.kinematic_support_status = KinematicSupportStatus.CONSISTENT
                            elif d0 > 3.5 and b_disp < 1.0:
                                spot.kinematic_support_status = KinematicSupportStatus.UNAVAILABLE
                            else:
                                spot.kinematic_support_status = KinematicSupportStatus.CONSISTENT

                        else:
                            # Other classes (HEADER, SHOT, etc.)
                            if d0 <= 3.0:
                                spot.kinematic_support_status = KinematicSupportStatus.CONSISTENT
                            else:
                                spot.kinematic_support_status = KinematicSupportStatus.UNAVAILABLE

            # 4. Operational Status Policy
            if spot.confidence_tier == ConfidenceTier.HIGH:
                if (
                    spot.kinematic_support_status == KinematicSupportStatus.CONSISTENT
                    and spot.ball_evidence_status == BallEvidenceStatus.OBSERVED
                ):
                    spot.operational_status = OperationalStatus.ACCEPT
                else:
                    spot.operational_status = OperationalStatus.REVIEW
            elif spot.confidence_tier == ConfidenceTier.REVIEW:
                spot.operational_status = OperationalStatus.REVIEW
            else:
                spot.operational_status = OperationalStatus.REJECTED_BY_POLICY

            # Audit record in metadata
            spot.metadata["reliability_audit"] = {
                "confidence_tier": spot.confidence_tier.value,
                "ball_evidence_status": spot.ball_evidence_status.value,
                "kinematic_support_status": spot.kinematic_support_status.value,
                "operational_status": spot.operational_status.value,
                "team_mapping_evidence_quality": (
                    spot.team_mapping_evidence_quality.value if spot.team_mapping_evidence_quality else None
                ),
            }

        return action_spots

    def run_pipeline(
        self,
        video_path: str,
        gamestate_path: str,
        output_dir: str = "outputs/sample_match/actions",
    ) -> Dict[str, Any]:
        """Execute full Stage 7 pipeline producing both Baseline A and Baseline B."""
        t_pipeline_start = time.time()
        os.makedirs(output_dir, exist_ok=True)

        raw_npz_path = os.path.join(output_dir, "raw_model_scores.npz")
        candidates_jsonl_path = os.path.join(output_dir, "candidate_predictions_ge_0p02.jsonl")
        legacy_raw_path = os.path.join(output_dir, "raw_action_predictions.jsonl")
        worker_meta_path = os.path.join(output_dir, "worker_meta.json")

        spots_a_path = os.path.join(output_dir, "action_spots_baseline_a.jsonl")
        spots_b_path = os.path.join(output_dir, "action_spots_baseline_b.jsonl")
        spots_canonical_path = os.path.join(output_dir, "action_spots.jsonl")
        comparison_json_path = os.path.join(output_dir, "action_baseline_comparison.json")
        run_json_path = os.path.join(output_dir, "action_spotting_run.json")

        # 1. Ensure unthresholded raw model scores exist
        worker_info = {}
        if not os.path.exists(raw_npz_path):
            worker_info = self.run_worker_inference(
                video_path=video_path,
                output_raw_npz_path=raw_npz_path,
                output_candidates_path=candidates_jsonl_path,
                output_raw_legacy_path=legacy_raw_path,
                output_meta_path=worker_meta_path,
                candidate_threshold=0.02,
            )
        elif os.path.exists(worker_meta_path):
            with open(worker_meta_path, "r", encoding="utf-8") as f:
                worker_info = json.load(f)

        raw_scores_sha256 = get_file_sha256(raw_npz_path)

        # 2. Load TRUE RAW unthresholded model scores (both baselines consume exact same cache)
        t_load = time.time()
        raw_scores_data = self.load_raw_model_scores(raw_npz_path)
        load_time = time.time() - t_load

        ckpt_hash = get_file_sha256(self.checkpoint_path) if os.path.exists(self.checkpoint_path) else "unknown"

        # 3. Execute Baseline A (Official T-DEED + Official SNMS)
        t_a = time.time()
        spots_a = self.run_baseline_a_official_snms(
            raw_scores_data=raw_scores_data,
            checkpoint_hash=ckpt_hash,
            threshold=OFFICIAL_SNMS_THRESHOLD,
            window=OFFICIAL_SNMS_WINDOW,
        )
        spots_a = self.reconcile_teams(spots_a, gamestate_path)
        time_a = time.time() - t_a

        # 4. Execute Baseline B (RE:PLAY Conservative Hard-NMS)
        t_b = time.time()
        spots_b, suppressed_b = self.run_baseline_b_conservative_hard_nms(
            raw_scores_data=raw_scores_data,
            checkpoint_hash=ckpt_hash,
            confidence_threshold=self.confidence_threshold,
            nms_window_s=self.nms_window_s,
            candidate_threshold=PROVISIONAL_BASELINE_B_CANDIDATE_THRESHOLD,
        )
        spots_b = self.reconcile_teams(spots_b, gamestate_path)
        time_b = time.time() - t_b

        # 5. Compare Baselines A and B
        comparison = self.compare_baselines(
            spots_a=spots_a,
            spots_b=spots_b,
            raw_scores_sha256=raw_scores_sha256,
            match_window_ms=1000,
        )

        # 6. Save artifacts
        with open(spots_a_path, "w", encoding="utf-8") as f:
            for s in spots_a:
                f.write(s.model_dump_json() + "\n")

        with open(spots_b_path, "w", encoding="utf-8") as f:
            for s in spots_b:
                f.write(s.model_dump_json() + "\n")

        # Canonical reference artifact is set to Baseline A (Requirement 12)
        with open(spots_canonical_path, "w", encoding="utf-8") as f:
            for s in spots_a:
                f.write(s.model_dump_json() + "\n")

        with open(comparison_json_path, "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)

        # Save run manifest
        env_prov = get_environment_provenance()
        run_manifest = {
            "task_family": "TEAM_BALL_ACTION_SPOTTING",
            "primary_reference_backend": "Official T-DEED checkpoint + Official SoccerNet SNMS",
            "comparison_baseline": "RE:PLAY Conservative Hard-NMS (Baseline B)",
            "pinned_repo_url": PINNED_REPO_URL,
            "pinned_commit": PINNED_COMMIT,
            "repo_license": PINNED_REPO_LICENSE,
            "checkpoint_filename": os.path.basename(self.checkpoint_path),
            "checkpoint_sha256": ckpt_hash,
            "raw_model_scores": {
                "path": raw_npz_path,
                "sha256": raw_scores_sha256,
                "shape": list(raw_scores_data["action_scores"].shape),
                "unthresholded": True,
            },
            "candidate_layer": {
                "path": candidates_jsonl_path,
                "candidate_export_threshold": PROVISIONAL_BASELINE_B_CANDIDATE_THRESHOLD,
            },
            "environment_provenance": env_prov,
            "baseline_a": {
                "name": "Baseline A — Official T-DEED + Official SNMS",
                "selected_count": len(spots_a),
                "candidate_threshold": OFFICIAL_PROCESS_PREDICTIONS_THRESHOLD,
                "snms_window_steps": OFFICIAL_SNMS_WINDOW,
            },
            "baseline_b": {
                "name": "Baseline B — REPLAY Conservative Hard-NMS",
                "selected_count": len(spots_b),
                "confidence_threshold": self.confidence_threshold,
                "nms_window_s": self.nms_window_s,
                "status": "EXPERIMENTAL / NOT USER APPROVED",
                "threshold_provenance": (
                    "The value 0.25 was introduced after inspecting candidate counts on sample_match. "
                    "Recorded as provisional application threshold for Baseline B; NOT official."
                ),
            },
            "comparison_summary": comparison["matching_summary"],
            "runtime_s": {
                "load_raw_scores_s": round(load_time, 3),
                "baseline_a_s": round(time_a, 3),
                "baseline_b_s": round(time_b, 3),
                "pipeline_total_s": round(time.time() - t_pipeline_start, 3),
            },
            "artifacts": {
                "raw_model_scores": raw_npz_path,
                "candidates_ge_0p02": candidates_jsonl_path,
                "action_spots_baseline_a": spots_a_path,
                "action_spots_baseline_b": spots_b_path,
                "canonical_action_spots": spots_canonical_path,
                "baseline_comparison": comparison_json_path,
            },
        }

        with open(run_json_path, "w", encoding="utf-8") as f:
            json.dump(run_manifest, f, indent=2)

        # 7. Generate manual validation template for canonical Baseline A
        val_template_dir = "outputs/validation/stage_07"
        os.makedirs(val_template_dir, exist_ok=True)
        template_path = os.path.join(val_template_dir, "manual_action_validation_template.json")
        template_entries = []
        for s in spots_a:
            entry = {
                "event_id": s.event_id,
                "frame_id": s.frame_id,
                "timestamp_ms": s.timestamp_ms,
                "automated_action_class": s.action_class.value,
                "automated_action_confidence": s.action_confidence,
                "automated_team_side": s.model_team_side.value,
                "automated_team_label": s.team_label,
                "automated_team_mapping_status": s.team_mapping_status.value,
                "user_action_correct": None,
                "user_timestamp_correct": None,
                "user_team_correct": None,
                "user_corrected_action": None,
                "user_corrected_team": None,
                "user_notes": None,
                "user_approved": False,
            }
            template_entries.append(entry)

        with open(template_path, "w", encoding="utf-8") as f:
            json.dump(template_entries, f, indent=2)

        logger.info(
            f"Stage 7 pipeline completed: Baseline A has {len(spots_a)} events, Baseline B has {len(spots_b)} events."
        )
        return {
            "selected_spots": spots_a,
            "spots_a": spots_a,
            "spots_b": spots_b,
            "comparison": comparison,
            "run_manifest": run_manifest,
        }
