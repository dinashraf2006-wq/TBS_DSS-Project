"""Validated Analytic Hierarchy Process calculations."""
import numpy as np
from data import SAATY_RI

def enforce_reciprocity(matrix):
    a = np.asarray(matrix, dtype=float).copy()
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("The pairwise comparison matrix must be square.")
    n = a.shape[0]
    if n < 1:
        raise ValueError("At least one criterion is required.")
    if not np.isfinite(a).all():
        raise ValueError("All pairwise values must be finite numbers.")
    for i in range(n):
        a[i, i] = 1.0
        for j in range(i + 1, n):
            value = a[i, j]
            if value <= 0:
                raise ValueError(f"Comparison ({i+1}, {j+1}) must be greater than zero.")
            if value < 1/9 - 1e-9 or value > 9 + 1e-9:
                raise ValueError("Pairwise comparisons must be between 1/9 and 9.")
            a[j, i] = 1.0 / value
    return a

def calculate_ahp(pairwise_matrix):
    a = enforce_reciprocity(pairwise_matrix)
    n = a.shape[0]
    if n > 10:
        raise ValueError("Saaty RI values are supported for up to 10 criteria.")
    col_sums = a.sum(axis=0)
    normalized = a / col_sums
    weights = normalized.mean(axis=1)
    weights = weights / weights.sum()
    weighted_sum = a @ weights
    consistency_vector = weighted_sum / weights
    lambda_max = float(consistency_vector.mean())
    if n <= 2:
        ci = ri = cr = 0.0
    else:
        ri = SAATY_RI[n]
        ci = max(0.0, (lambda_max - n) / (n - 1))
        cr = ci / ri if ri else 0.0
    return {
        "pairwise_matrix": a, "col_sums": col_sums,
        "normalized_matrix": normalized, "weights": weights,
        "weighted_sum": weighted_sum, "consistency_vector": consistency_vector,
        "lambda_max": lambda_max, "ci": float(ci), "ri": float(ri),
        "cr": float(cr), "is_consistent": bool(cr < 0.10),
    }
