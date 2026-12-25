"""Kit color appearance descriptor for extracting torso color histograms and enforcing kit consistency."""

from __future__ import annotations
import math
from typing import List, Optional, Tuple
import cv2
import numpy as np


class KitDescriptorExtractor:
    """Extracts lightweight color descriptors from player torso crops.
    
    CRITICAL ARCHITECTURAL BOUNDARY:
    This module extracts appearance consistency descriptors for tracking association.
    It does NOT perform Stage 5 team classification or assign team labels (Team A / Team B).
    """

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

    def extract_descriptor(self, crop: np.ndarray, is_bgr: bool = True) -> np.ndarray:
        """Extract a normalized 32-bin concatenated HSV color descriptor from the torso region.
        
        Args:
            crop: BGR or RGB image crop of a detected person (H, W, 3).
            is_bgr: True if input crop is in BGR format (default).
            
        Returns:
            1D float32 array normalized to sum to 1.0 (length = h_bins + s_bins + v_bins).
        """
        if crop is None or crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 6:
            # Fallback zero vector
            return np.zeros(self.h_bins + self.s_bins + self.v_bins, dtype=np.float32)

        h, w = crop.shape[:2]
        y1 = int(round(h * self.torso_y1_ratio))
        y2 = int(round(h * self.torso_y2_ratio))
        x1 = int(round(w * self.torso_x1_ratio))
        x2 = int(round(w * self.torso_x2_ratio))

        torso = crop[y1:y2, x1:x2]
        if torso.size == 0:
            torso = crop

        conv = cv2.COLOR_BGR2HSV if is_bgr else cv2.COLOR_RGB2HSV
        hsv = cv2.cvtColor(torso, conv)

        # Compute 1D histograms for H, S, V independently to prevent sparsity
        h_hist = cv2.calcHist([hsv], [0], None, [self.h_bins], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [self.s_bins], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [self.v_bins], [0, 256]).flatten()

        # Normalize each sub-histogram to sum to 1.0
        h_norm = h_hist / max(1e-6, np.sum(h_hist))
        s_norm = s_hist / max(1e-6, np.sum(s_hist))
        v_norm = v_hist / max(1e-6, np.sum(v_hist))

        # Concatenate and normalize total descriptor
        desc = np.concatenate([h_norm, s_norm, v_norm]).astype(np.float32)
        return desc / max(1e-6, np.sum(desc))


def bhattacharyya_distance(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """Compute Bhattacharyya distance between two normalized probability distributions.
    
    Returns:
        Float in [0.0, 1.0] where 0.0 is identical and 1.0 is completely disjoint.
    """
    if hist1 is None or hist2 is None or len(hist1) != len(hist2):
        return 1.0
    bc = float(np.sum(np.sqrt(np.maximum(0.0, hist1) * np.maximum(0.0, hist2))))
    bc = max(0.0, min(1.0, bc))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def compute_kit_distance_matrix(
    descriptors_tracks: List[np.ndarray],
    descriptors_detections: List[np.ndarray],
) -> np.ndarray:
    """Compute pairwise Bhattacharyya distance matrix between tracks and detections."""
    n_t = len(descriptors_tracks)
    n_d = len(descriptors_detections)
    dist_mat = np.ones((n_t, n_d), dtype=np.float32)

    for i in range(n_t):
        d1 = descriptors_tracks[i]
        if d1 is None or np.sum(d1) == 0:
            continue
        for j in range(n_d):
            d2 = descriptors_detections[j]
            if d2 is None or np.sum(d2) == 0:
                continue
            dist_mat[i, j] = bhattacharyya_distance(d1, d2)

    return dist_mat
