"""Spatial and appearance matching utilities for multi-object association."""

from __future__ import annotations
from typing import List, Tuple
import numpy as np



def box_iou(box1: list[float] | tuple[float, float, float, float], box2: list[float] | tuple[float, float, float, float]) -> float:
    """Compute Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0.0:
        return 0.0
    return float(inter_area / union_area)


def box_iou_matrix(
    boxes_a: list[list[float]] | np.ndarray,
    boxes_b: list[list[float]] | np.ndarray,
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (N, M)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    # a: (N, 4), b: (M, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return np.where(union > 0.0, inter / np.maximum(1e-7, union), 0.0).astype(np.float32)


def cosine_distance_matrix(
    feats_a: np.ndarray,
    feats_b: np.ndarray,
) -> np.ndarray:
    """Compute pairwise cosine distance matrix (1 - cosine_similarity) in [0, 2].
    
    Expects normalized or unnormalized feature arrays (N, D) and (M, D).
    """
    if len(feats_a) == 0 or len(feats_b) == 0:
        return np.zeros((len(feats_a), len(feats_b)), dtype=np.float32)

    # Normalize vectors
    norm_a = np.linalg.norm(feats_a, axis=1, keepdims=True) + 1e-7
    norm_b = np.linalg.norm(feats_b, axis=1, keepdims=True) + 1e-7
    a_norm = feats_a / norm_a
    b_norm = feats_b / norm_b

    similarity = np.dot(a_norm, b_norm.T)
    # Cosine distance = 1 - similarity (clipped to [0, 2])
    dist = 1.0 - similarity
    return np.clip(dist, 0.0, 2.0).astype(np.float32)


def _greedy_assignment(cost_matrix: np.ndarray) -> Tuple[List[int], List[int]]:
    """Fast pure-NumPy greedy minimum-cost assignment."""
    rows, cols = cost_matrix.shape
    row_ind: List[int] = []
    col_ind: List[int] = []

    # Flatten and sort indices by cost
    flat_indices = np.argsort(cost_matrix, axis=None)
    used_rows = set()
    used_cols = set()

    for idx in flat_indices:
        r = int(idx // cols)
        c = int(idx % cols)
        if r not in used_rows and c not in used_cols:
            used_rows.add(r)
            used_cols.add(c)
            row_ind.append(r)
            col_ind.append(c)
            if len(used_rows) == min(rows, cols):
                break

    return row_ind, col_ind


def linear_assignment(cost_matrix: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Solve linear assignment problem with cost threshold gating.
    
    Uses scipy.optimize.linear_sum_assignment if installed, otherwise pure-NumPy greedy matching.
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    except ImportError:
        row_ind, col_ind = _greedy_assignment(cost_matrix)

    matches: List[Tuple[int, int]] = []
    unmatched_rows = list(range(cost_matrix.shape[0]))
    unmatched_cols = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= thresh:
            matches.append((r, c))
            if r in unmatched_rows:
                unmatched_rows.remove(r)
            if c in unmatched_cols:
                unmatched_cols.remove(c)

    return matches, unmatched_rows, unmatched_cols


def is_class_compatible(class_a: str, class_b: str) -> bool:
    """Check class compatibility for association.
    
    - 'ball' can ONLY match 'ball'.
    - 'player' and 'goalkeeper' are compatible to tolerate classifier role flicker.
    - 'sports_person' is compatible with any human class ('player', 'goalkeeper', 'referee').
    - 'referee' is strictly isolated from 'player' and 'goalkeeper' unless either is 'sports_person'.
    """
    ca = class_a.lower().strip()
    cb = class_b.lower().strip()

    if ca == cb:
        return True

    # Ball is never compatible with humans
    if ca == "ball" or cb == "ball":
        return False

    # Generic sports_person compatible with any human
    if "sports_person" in (ca, cb) or "unknown" in (ca, cb):
        return True

    # Player <-> Goalkeeper classifier flicker tolerance
    if {ca, cb} == {"player", "goalkeeper"}:
        return True

    return False
