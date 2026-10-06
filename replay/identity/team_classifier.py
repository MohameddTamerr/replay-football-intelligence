"""Stage 5 Team Affiliation Classifier.

Performs robust track-level team clustering using aggregated torso kit appearance descriptors.
- Baseline A: Torso color histogram (HSV/LAB with grass filtering) + deterministic KMeans(k=2).
- Deterministic cluster orientation (canonical TEAM_A / TEAM_B mapping).
- Strict referee isolation (labeled REFEREE, never assigned to TEAM_A / TEAM_B).
- Specialized goalkeeper spatial/defensive affiliation (never clustered with outfield kits).
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from replay.schemas.identity import TeamAffiliation


class TorsoKitFeatureExtractor:
    """Extracts turf-filtered color histograms from detected person torso crops."""

    def __init__(
        self,
        h_bins: int = 16,
        s_bins: int = 8,
        v_bins: int = 8,
        torso_y1_ratio: float = 0.15,
        torso_y2_ratio: float = 0.65,
        torso_x1_ratio: float = 0.15,
        torso_x2_ratio: float = 0.85,
    ):
        self.h_bins = h_bins
        self.s_bins = s_bins
        self.v_bins = v_bins
        self.torso_y1_ratio = torso_y1_ratio
        self.torso_y2_ratio = torso_y2_ratio
        self.torso_x1_ratio = torso_x1_ratio
        self.torso_x2_ratio = torso_x2_ratio

    def extract_descriptor(self, crop_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Extract a normalized color descriptor excluding grass/turf pixels.
        
        Args:
            crop_bgr: BGR image crop of a detected person (H, W, 3).
            
        Returns:
            Tuple of (descriptor_vector, quality_score).
            Vector is 1D float32 array normalized to sum to 1.0 (length = h_bins + s_bins + v_bins).
        """
        total_bins = self.h_bins + self.s_bins + self.v_bins
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 12 or crop_bgr.shape[1] < 8:
            return np.zeros(total_bins, dtype=np.float32), 0.0

        h, w = crop_bgr.shape[:2]
        y1 = int(round(h * self.torso_y1_ratio))
        y2 = int(round(h * self.torso_y2_ratio))
        x1 = int(round(w * self.torso_x1_ratio))
        x2 = int(round(w * self.torso_x2_ratio))

        torso = crop_bgr[y1:y2, x1:x2]
        if torso.size == 0:
            torso = crop_bgr

        # Convert to HSV (OpenCV H: 0-179, S: 0-255, V: 0-255)
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

        # Exclude grass pixels: green hue range ~35 to 85 with medium/high saturation
        # This prevents pitch background from contaminating player kit color
        lower_grass = np.array([35, 45, 45], dtype=np.uint8)
        upper_grass = np.array([85, 255, 255], dtype=np.uint8)
        grass_mask = cv2.inRange(hsv, lower_grass, upper_grass)
        kit_mask = cv2.bitwise_not(grass_mask)

        # Check if enough non-grass pixels remain; if not, use unmasked torso
        non_grass_count = int(cv2.countNonZero(kit_mask))
        total_pixels = torso.shape[0] * torso.shape[1]
        active_mask = kit_mask if non_grass_count > int(0.15 * total_pixels) else None

        # Compute 1D histograms
        h_hist = cv2.calcHist([hsv], [0], active_mask, [self.h_bins], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], active_mask, [self.s_bins], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], active_mask, [self.v_bins], [0, 256]).flatten()

        h_sum = max(1e-6, float(np.sum(h_hist)))
        s_sum = max(1e-6, float(np.sum(s_hist)))
        v_sum = max(1e-6, float(np.sum(v_hist)))

        h_norm = h_hist / h_sum
        s_norm = s_hist / s_sum
        v_norm = v_hist / v_sum

        desc = np.concatenate([h_norm, s_norm, v_norm]).astype(np.float32)
        total_sum = max(1e-6, float(np.sum(desc)))
        normalized_desc = desc / total_sum

        # Calculate crop quality based on resolution and non-grass ratio
        res_quality = min(1.0, float(h * w) / (80.0 * 40.0))
        quality = 0.5 * res_quality + 0.5 * (non_grass_count / max(1.0, float(total_pixels)))
        return normalized_desc, float(np.clip(quality, 0.0, 1.0))


class TeamClassifier:
    """Classifies player tracklets into canonical TEAM_A and TEAM_B clusters."""

    def __init__(
        self,
        min_evidence_count: int = 3,
        confidence_margin_threshold: float = 0.08,
    ):
        self.extractor = TorsoKitFeatureExtractor()
        self.min_evidence_count = min_evidence_count
        self.confidence_margin_threshold = confidence_margin_threshold
        self.centroids: Optional[np.ndarray] = None
        self.raw_to_canonical_map: Dict[int, str] = {}

    def fit_and_predict(
        self,
        track_features: Dict[int, np.ndarray],
        track_metadata: Dict[int, Dict[str, Any]],
    ) -> Dict[int, TeamAffiliation]:
        """Cluster player tracks into canonical TEAM_A and TEAM_B.
        
        Args:
            track_features: Mapping of track_id -> aggregated feature vector.
            track_metadata: Mapping of track_id -> dict containing:
                - class_name: 'player', 'goalkeeper', 'referee', etc.
                - evidence_count: int
                - feature_quality: float
                - pitch_positions: Optional list of (pitch_x, pitch_y)
                
        Returns:
            Mapping of track_id -> TeamAffiliation object.
        """
        results: Dict[int, TeamAffiliation] = {}

        # 1. Separate outfield players, goalkeepers, referees
        player_track_ids = [
            tid for tid, meta in track_metadata.items()
            if meta.get("class_name") == "player" and tid in track_features
        ]
        gk_track_ids = [
            tid for tid, meta in track_metadata.items()
            if meta.get("class_name") == "goalkeeper"
        ]
        referee_track_ids = [
            tid for tid, meta in track_metadata.items()
            if meta.get("class_name") == "referee"
        ]
        other_track_ids = [
            tid for tid, meta in track_metadata.items()
            if meta.get("class_name") not in ("player", "goalkeeper", "referee")
        ]

        # 2. Strict referee handling: never assign to a football team
        for tid in referee_track_ids:
            results[tid] = TeamAffiliation(
                label="REFEREE",
                confidence=1.0,
                method="referee_isolation",
                evidence_count=track_metadata[tid].get("evidence_count", 0),
                raw_cluster_id=None,
                feature_quality=track_metadata[tid].get("feature_quality", 1.0),
                metadata={"role": "match_official"}
            )

        # 3. Other entities (ball, other_person)
        for tid in other_track_ids:
            results[tid] = TeamAffiliation(
                label="UNKNOWN",
                confidence=0.0,
                method="non_player_entity",
                evidence_count=track_metadata[tid].get("evidence_count", 0),
                raw_cluster_id=None,
                feature_quality=0.0,
                metadata={"role": "non_team_entity"}
            )

        # 4. Outfield player clustering
        if len(player_track_ids) >= 2:
            data_matrix = np.array([track_features[tid] for tid in player_track_ids], dtype=np.float32)
            
            # Deterministic KMeans with fixed seed and PP_CENTERS
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
            flags = cv2.KMEANS_PP_CENTERS
            compactness, labels, centroids = cv2.kmeans(
                data_matrix,
                K=2,
                bestLabels=None,
                criteria=criteria,
                attempts=10,
                flags=flags
            )
            self.centroids = centroids

            # Deterministic Canonical Mapping:
            # Centroid 0 vs Centroid 1: we sort them by dominant hue / green kit characteristic
            # Green hue is in bins 3-7 (out of 16). The centroid with higher green hue share is canonically mapped to TEAM_B (or TEAM_A).
            green_score_0 = float(np.sum(centroids[0, 3:7]))
            green_score_1 = float(np.sum(centroids[1, 3:7]))

            # Deterministic rule: The kit with lower green score (white/light kit) is TEAM_A; higher green is TEAM_B
            if green_score_0 < green_score_1:
                self.raw_to_canonical_map = {0: "TEAM_A", 1: "TEAM_B"}
            else:
                self.raw_to_canonical_map = {1: "TEAM_A", 0: "TEAM_B"}

            for i, tid in enumerate(player_track_ids):
                raw_cid = int(labels[i][0])
                canonical_label = self.raw_to_canonical_map[raw_cid]
                feat = data_matrix[i]

                # Pairwise distance to both centroids
                dist_assigned = float(np.linalg.norm(feat - centroids[raw_cid]))
                dist_other = float(np.linalg.norm(feat - centroids[1 - raw_cid]))
                total_dist = dist_assigned + dist_other

                # Confidence metric based on relative separation
                if total_dist > 1e-6:
                    margin = (dist_other - dist_assigned) / total_dist
                    conf = max(0.0, min(1.0, 0.5 + 0.5 * margin))
                else:
                    margin = 0.0
                    conf = 0.5

                meta = track_metadata[tid]
                ev_count = meta.get("evidence_count", 0)
                feat_qual = meta.get("feature_quality", 1.0)

                # Honest unknown assignment if ambiguous or insufficient evidence
                if ev_count < self.min_evidence_count or margin < self.confidence_margin_threshold:
                    final_label = "UNKNOWN"
                    final_conf = max(0.1, round(conf, 3))
                else:
                    final_label = canonical_label
                    final_conf = round(conf, 3)

                results[tid] = TeamAffiliation(
                    label=final_label,
                    confidence=final_conf,
                    method="kmeans_torso_hsv",
                    evidence_count=ev_count,
                    raw_cluster_id=raw_cid,
                    feature_quality=round(feat_qual, 3),
                    metadata={
                        "dist_assigned": round(dist_assigned, 4),
                        "dist_other": round(dist_other, 4),
                        "cluster_margin": round(margin, 4),
                        "canonical_team": canonical_label,
                    }
                )
        else:
            # Too few players for clustering
            for tid in player_track_ids:
                results[tid] = TeamAffiliation(
                    label="UNKNOWN",
                    confidence=0.0,
                    method="insufficient_player_tracks",
                    evidence_count=track_metadata[tid].get("evidence_count", 0),
                    raw_cluster_id=None,
                    feature_quality=0.0,
                    metadata={}
                )

        # 5. Specialized Goalkeeper Affiliation (pitch side and defensive spatial proximity)
        for tid in gk_track_ids:
            gk_meta = track_metadata[tid]
            gk_pitch_positions = gk_meta.get("pitch_positions", [])

            gk_team_label = "UNKNOWN"
            gk_confidence = 0.5
            method_desc = "gk_spatial_side_heuristic"

            if gk_pitch_positions:
                valid_xs = [pos[0] for pos in gk_pitch_positions if pos is not None and len(pos) >= 2 and pos[0] is not None]
                if valid_xs:
                    mean_x = float(np.mean(valid_xs))
                    # Determine which team defends on this pitch side
                    # Find player tracks on the same pitch side (|x| > 20) and check dominant team
                    nearby_teams = []
                    for p_tid, p_aff in results.items():
                        if p_aff.label in ("TEAM_A", "TEAM_B"):
                            p_meta = track_metadata.get(p_tid, {})
                            p_positions = p_meta.get("pitch_positions", [])
                            p_xs = [pos[0] for pos in p_positions if pos is not None and len(pos) >= 2 and pos[0] is not None]
                            if p_xs:
                                p_mean_x = float(np.mean(p_xs))
                                # Same defensive half
                                if (mean_x < 0 and p_mean_x < -15) or (mean_x > 0 and p_mean_x > 15):
                                    nearby_teams.append(p_aff.label)

                    if nearby_teams:
                        count_a = nearby_teams.count("TEAM_A")
                        count_b = nearby_teams.count("TEAM_B")
                        total_nearby = count_a + count_b
                        if total_nearby >= 2:
                            if count_a > count_b:
                                gk_team_label = "TEAM_A"
                                gk_confidence = round(count_a / total_nearby, 2)
                                method_desc = "gk_defensive_cluster_proximity"
                            elif count_b > count_a:
                                gk_team_label = "TEAM_B"
                                gk_confidence = round(count_b / total_nearby, 2)
                                method_desc = "gk_defensive_cluster_proximity"
                    elif abs(mean_x) > 30.0:
                        # Clear half position
                        # If X > 30 (right side goal) vs X < -30 (left side goal)
                        method_desc = "gk_pitch_goal_side"
                        gk_confidence = 0.65

            results[tid] = TeamAffiliation(
                label=gk_team_label,
                confidence=round(gk_confidence, 2),
                method=method_desc,
                evidence_count=gk_meta.get("evidence_count", 0),
                raw_cluster_id=None,
                feature_quality=gk_meta.get("feature_quality", 1.0),
                metadata={"role": "goalkeeper", "inferred_side": "right" if gk_pitch_positions and valid_xs and np.mean(valid_xs) > 0 else "left"}
            )

        return results
