"""Temporal sequence alignment using Dynamic Time Warping (DTW).

Matches multi-frame visual embedding sequences across different playback speeds
and variable segment durations (e.g., standard play vs slow-motion replay).
Distinguishes genuine multi-frame sequence matches from isolated accidental frame similarities
and generic background scene similarity.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger("broadcast.temporal_matcher")


def compute_cosine_similarity_matrix(
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray,
) -> np.ndarray:
    """Compute pairwise cosine similarity matrix between two embedding sequences."""
    # Ensure float32
    a = embeddings_a.astype(np.float32)
    b = embeddings_b.astype(np.float32)

    # Normalize vectors
    norm_a = np.linalg.norm(a, axis=1, keepdims=True)
    norm_b = np.linalg.norm(b, axis=1, keepdims=True)
    norm_a = np.where(norm_a == 0, 1e-12, norm_a)
    norm_b = np.where(norm_b == 0, 1e-12, norm_b)

    a_norm = a / norm_a
    b_norm = b / norm_b

    # Dot product yields cosine similarity in [-1.0, 1.0]
    sim = np.matmul(a_norm, b_norm.T)
    # Clip to valid range [0.0, 1.0] for non-negative metric evaluation
    sim = np.clip(sim, 0.0, 1.0)
    return sim


def align_embedding_sequences(
    embeddings_candidate: np.ndarray,
    embeddings_source: np.ndarray,
    similarity_threshold: float = 0.82,
) -> Dict[str, Any]:
    """Align two embedding sequences via Dynamic Time Warping.

    Handles variable lengths and speeds (e.g. 3-second live vs 8-second slow-motion).
    Guards against generic scene similarity where all pairs are uniformly similar.

    Returns:
        {
            "visual_similarity": float,
            "temporal_alignment_score": float,
            "combined_score": float,
            "warping_path": List[Tuple[int, int]],
            "matched_frame_pairs": List[Tuple[int, int]],
            "relative_speed": float,
            "similarity_matrix": np.ndarray,
            "sequence_salience": float,
        }
    """
    m = len(embeddings_candidate)
    n = len(embeddings_source)

    if m == 0 or n == 0:
        return {
            "visual_similarity": 0.0,
            "temporal_alignment_score": 0.0,
            "combined_score": 0.0,
            "warping_path": [],
            "matched_frame_pairs": [],
            "relative_speed": 1.0,
            "similarity_matrix": np.zeros((0, 0)),
            "sequence_salience": 0.0,
        }

    # 1. Compute similarity and distance matrices
    sim_matrix = compute_cosine_similarity_matrix(embeddings_candidate, embeddings_source)
    dist_matrix = 1.0 - sim_matrix  # Distance in [0.0, 1.0]

    # 2. Dynamic Time Warping dynamic programming table
    cost_matrix = np.full((m, n), np.inf, dtype=np.float32)
    cost_matrix[0, 0] = dist_matrix[0, 0]

    for i in range(1, m):
        cost_matrix[i, 0] = cost_matrix[i - 1, 0] + dist_matrix[i, 0]
    for j in range(1, n):
        cost_matrix[0, j] = cost_matrix[0, j - 1] + dist_matrix[0, j]

    for i in range(1, m):
        for j in range(1, n):
            cost_matrix[i, j] = dist_matrix[i, j] + min(
                cost_matrix[i - 1, j],      # Insertion (candidate stretch)
                cost_matrix[i, j - 1],      # Deletion (source stretch)
                cost_matrix[i - 1, j - 1],  # Match
            )

    # 3. Backtrack to find optimal warping path
    i = m - 1
    j = n - 1
    path = [(i, j)]

    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            steps = [
                (cost_matrix[i - 1, j - 1], (i - 1, j - 1)),
                (cost_matrix[i - 1, j], (i - 1, j)),
                (cost_matrix[i, j - 1], (i, j - 1)),
            ]
            steps.sort(key=lambda x: x[0])
            i, j = steps[0][1]
        path.append((i, j))

    path.reverse()

    # 4. Compute metrics along optimal warping path
    path_sims = [float(sim_matrix[pi, pj]) for pi, pj in path]
    path_dists = [float(dist_matrix[pi, pj]) for pi, pj in path]

    mean_visual_sim = float(np.mean(path_sims))
    mean_dist = float(np.mean(path_dists))
    matrix_mean_sim = float(np.mean(sim_matrix))

    # Normalized alignment score [0.0, 1.0]
    alignment_score = max(0.0, 1.0 - mean_dist)

    # Salience / Contrast: how much the path stands out above generic matrix background
    # Genuine event replays show high contrast along path; uniform stadium grass does not
    salience = max(0.0, mean_visual_sim - matrix_mean_sim)

    # Count distinct candidate frames that matched source with high similarity
    matched_pairs = []
    seen_candidate_indices = set()
    for pi, pj in path:
        if sim_matrix[pi, pj] >= similarity_threshold and pi not in seen_candidate_indices:
            matched_pairs.append((pi, pj))
            seen_candidate_indices.add(pi)

    # Multi-frame sequence progression requirement:
    # Source frames must advance over time, not collapse into a single frame
    unique_sources = len(set(pj for _, pj in matched_pairs))
    if unique_sources <= 1 and len(matched_pairs) > 1:
        # Collapse into single source frame is penalized
        effective_pairs_count = min(1, unique_sources)
    else:
        effective_pairs_count = len(matched_pairs)

    # Relative speed: live progression / candidate progression
    rel_speed = round(float(n) / float(max(1, m)), 2)

    # Composite replay score: combines visual similarity and temporal consistency
    # Requires multiple matching frames with temporal progression; single-frame coincidence is penalised
    match_ratio = effective_pairs_count / float(max(1, min(m, n)))

    combined_score = round(
        0.5 * mean_visual_sim + 0.5 * alignment_score * min(1.0, match_ratio + 0.2),
        3,
    )

    return {
        "visual_similarity": round(mean_visual_sim, 4),
        "temporal_alignment_score": round(alignment_score, 4),
        "combined_score": round(combined_score, 4),
        "warping_path": path,
        "matched_frame_pairs": matched_pairs,
        "relative_speed": rel_speed,
        "similarity_matrix": sim_matrix,
        "sequence_salience": round(salience, 4),
    }
