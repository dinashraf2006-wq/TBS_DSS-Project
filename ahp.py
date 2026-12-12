"""Analytic Hierarchy Process (AHP) calculation engine for TBS Site Selection DSS."""

from typing import Dict, Any
import numpy as np
from data import SAATY_RI


def enforce_reciprocity(upper_matrix: np.ndarray) -> np.ndarray:
    """Ensure diagonal = 1 and lower triangle is reciprocal (a_ji = 1 / a_ij)."""
    mat = np.array(upper_matrix, dtype=float).copy()
    n = mat.shape[0]
    for i in range(n):
        mat[i, i] = 1.0
        for j in range(i + 1, n):
            val = mat[i, j]
            if val <= 0:
                raise ValueError(f"Pairwise value at ({i + 1}, {j + 1}) must be > 0.")
            mat[j, i] = 1.0 / val
    return mat


def calculate_ahp(pairwise_matrix: np.ndarray) -> Dict[str, Any]:
    """Run full AHP: column normalization, priority weights, lambda_max, CI, and CR."""
    A = enforce_reciprocity(pairwise_matrix)
    n = A.shape[0]

    col_sums = A.sum(axis=0)
    normalized_matrix = A / col_sums
    weights = normalized_matrix.mean(axis=1)

    weighted_sum = A @ weights
    consistency_vector = weighted_sum / weights
    lambda_max = float(np.mean(consistency_vector))

    if n <= 2:
        ci, ri, cr = 0.0, 0.0, 0.0
    else:
        ci = (lambda_max - n) / (n - 1)
        ri = SAATY_RI.get(n, 1.49)
        cr = ci / ri if ri > 0 else 0.0

    return {
        "pairwise_matrix": A,
        "col_sums": col_sums,
        "normalized_matrix": normalized_matrix,
        "weights": weights,
        "weighted_sum": weighted_sum,
        "consistency_vector": consistency_vector,
        "lambda_max": lambda_max,
        "ci": float(ci),
        "ri": float(ri),
        "cr": float(cr),
        "is_consistent": bool(cr < 0.10),
    }