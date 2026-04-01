# -----------------------------------------------------------------------------
# Script:      diversity.py
# Description: Computes diversity indicators for DSE candidate sets.
# -----------------------------------------------------------------------------

import numpy as np
from typing import Optional, Tuple, Dict


def normalize_points(X: np.ndarray, min_vals: np.ndarray, max_vals: np.ndarray) -> np.ndarray:
    """Normalizes points to the [0, 1] range based on provided bounds."""
    rng = max_vals - min_vals
    rng[rng == 0] = 1.0
    return (X - min_vals) / rng


def compute_reference_vectors(num_refs: int, m: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Simple generator of reference directions on the positive orthant.
    For m=2 it returns evenly spaced unit vectors; for m>2 uses Dirichlet sampling.
    """
    if m == 2:
        thetas = np.linspace(0, np.pi / 2, num_refs)
        refs = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
    else:
        rng = rng or np.random.default_rng(0)
        refs = rng.dirichlet(np.ones(m), size=num_refs)
    # Normalize to unit vectors
    return refs / np.linalg.norm(refs, axis=1, keepdims=True)


def dir_indicator(
    pareto: np.ndarray,
    reference_vectors: Optional[np.ndarray] = None,
    num_refs: int = 128,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    tau: float = 0.02,
) -> Dict[str, float]:
    """
    Compute reference-vector based diversity indicators.

    Inputs:
      pareto: (n_points, m) array of Pareto objective vectors.
      reference_vectors: optionally precomputed (n_refs, m) unit vectors.
      num_refs: used if reference_vectors is None.
      bounds: optional (min_vals, max_vals) to normalize pareto to [0,1]^m.
      tau: coverage threshold for DIR_coverage.

    Returns:
      {
        'DIR_continuous': value in [0,1] (higher better),
        'DIR_coverage': fraction in [0,1] of covered reference vectors,
        'mean_perp_dist': raw mean perpendicular distance (unnormalized)
      }
    """
    pareto = np.asarray(pareto, dtype=float)
    if pareto.ndim != 2 or pareto.shape[0] == 0:
        return {'DIR_continuous': 0.0, 'DIR_coverage': 0.0, 'mean_perp_dist': float('inf')}

    n, m = pareto.shape

    # normalize if bounds provided
    if bounds is not None:
        min_vals, max_vals = np.asarray(bounds[0]), np.asarray(bounds[1])
        pareto_norm = normalize_points(pareto, min_vals, max_vals)
    else:
        pareto_norm = pareto

    # build reference vectors if not provided
    if reference_vectors is None:
        reference_vectors = compute_reference_vectors(num_refs, m)
    refs = np.asarray(reference_vectors, dtype=float)
    refs = refs / np.linalg.norm(refs, axis=1, keepdims=True)

    # compute perpendicular distances: for each ref r, d_k = min_p ||p - (p·r) r||_2
    dks = []
    for r in refs:
        projs = pareto_norm.dot(r)[:, None] * r[None, :]  # (n,m)
        perp = pareto_norm - projs
        d = np.linalg.norm(perp, axis=1).min()
        dks.append(d)
    dks = np.array(dks)

    # normalization constant: max possible perp distance in unit hypercube <= sqrt(m)
    d_max = np.sqrt(m)
    mean_perp = float(dks.mean())
    dir_cont = max(0.0, 1.0 - (mean_perp / d_max))  # 1 = ideal (zero perp distances)

    dir_cov = float((dks <= tau).sum() / len(dks))

    return {'DIR_continuous': dir_cont, 'DIR_coverage': dir_cov, 'mean_perp_dist': mean_perp}
