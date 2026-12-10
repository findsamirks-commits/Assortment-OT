"""Log-domain stabilized Sinkhorn solvers for balanced and unbalanced Optimal Transport.

Implements:
- Balanced Sinkhorn (Cuturi 2013) in stabilized log-domain.
- Unbalanced Sinkhorn with KL marginal penalties (Chizat et al. 2018) in stabilized log-domain.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import logsumexp


@dataclass
class SinkhornResult:
    """Container for transport plan matrix and solver convergence metadata."""

    plan: np.ndarray
    cost: float
    iterations: int
    marginal_error: float
    unbalanced: bool


def _validate_inputs(
    a: np.ndarray,
    b: np.ndarray,
    cost_matrix: np.ndarray,
    reg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    c_arr = np.asarray(cost_matrix, dtype=np.float64)

    if c_arr.ndim != 2:
        raise ValueError(f"cost_matrix must be 2D, got shape {c_arr.shape}")
    if a_arr.shape != (c_arr.shape[0],):
        raise ValueError(f"a shape {a_arr.shape} does not match rows {c_arr.shape[0]}")
    if b_arr.shape != (c_arr.shape[1],):
        raise ValueError(f"b shape {b_arr.shape} does not match cols {c_arr.shape[1]}")
    if reg <= 0.0:
        raise ValueError(f"reg must be positive, got {reg}")
    if np.any(a_arr < 0) or np.any(b_arr < 0):
        raise ValueError("Source and target marginals must be non-negative")

    return a_arr, b_arr, c_arr


def sinkhorn_balanced_log(
    a: np.ndarray,
    b: np.ndarray,
    cost_matrix: np.ndarray,
    reg: float = 0.08,
    max_iter: int = 600,
    tol: float = 1e-9,
) -> SinkhornResult:
    """Computes balanced entropic optimal transport plan in the log domain.

    Finds P = argmin <P, C> - reg * H(P) subject to P 1 = a and P^T 1 = b.
    Automatically normalizes marginals so sum(a) == sum(b), then rescales P
    to the target total mass sum(b).
    """
    a_arr, b_arr, c_arr = _validate_inputs(a, b, cost_matrix, reg)
    total_mass = float(b_arr.sum())
    if total_mass <= 0.0 or a_arr.sum() <= 0.0:
        zeros = np.zeros_like(c_arr, dtype=np.float64)
        return SinkhornResult(zeros, 0.0, 0, 0.0, unbalanced=False)

    a_norm = np.maximum(a_arr / a_arr.sum(), 1e-16)
    b_norm = np.maximum(b_arr / b_arr.sum(), 1e-16)
    log_a = np.log(a_norm)
    log_b = np.log(b_norm)

    n, m = c_arr.shape
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)
    k_log = -c_arr / reg

    iterations = 0
    err = float("inf")
    for it in range(1, max_iter + 1):
        f_prev = f.copy()
        # Update dual variables in log space: P_ij = exp(f_i/reg + k_log_ij + g_j/reg)
        f = reg * (log_a - logsumexp(k_log + g[None, :] / reg, axis=1))
        g = reg * (log_b - logsumexp(f[:, None] / reg + k_log, axis=0))
        iterations = it

        if it % 10 == 0 or it == max_iter:
            log_p = f[:, None] / reg + k_log + g[None, :] / reg
            p_curr = np.exp(log_p)
            row_err = np.max(np.abs(p_curr.sum(axis=1) - a_norm))
            col_err = np.max(np.abs(p_curr.sum(axis=0) - b_norm))
            err = float(max(row_err, col_err))
            if err < tol and np.max(np.abs(f - f_prev)) < tol:
                break

    log_p = f[:, None] / reg + k_log + g[None, :] / reg
    plan = np.exp(log_p) * total_mass
    transport_cost = float(np.sum(plan * c_arr))

    return SinkhornResult(
        plan=plan,
        cost=transport_cost,
        iterations=iterations,
        marginal_error=err,
        unbalanced=False,
    )


def sinkhorn_unbalanced_log(
    a: np.ndarray,
    b: np.ndarray,
    cost_matrix: np.ndarray,
    reg: float = 0.08,
    tau: float = 0.65,
    tau_target: Optional[float] = None,
    max_iter: int = 600,
    tol: float = 1e-9,
) -> SinkhornResult:
    """Computes unbalanced entropic OT with KL marginal relaxation in log domain.

    Solves Chizat et al. (2018) objective:
        min_P <P, C> + reg * KL(P || a x b) + tau * KL(P 1 || a) + tau_target * KL(P^T 1 || b)

    When tau -> inf, converges to balanced Sinkhorn.
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    tau_b = tau if tau_target is None else float(tau_target)
    if tau_b <= 0.0:
        raise ValueError(f"tau_target must be positive, got {tau_b}")

    a_arr, b_arr, c_arr = _validate_inputs(a, b, cost_matrix, reg)
    total_mass = float(b_arr.sum())
    if total_mass <= 0.0 or a_arr.sum() <= 0.0:
        zeros = np.zeros_like(c_arr, dtype=np.float64)
        return SinkhornResult(zeros, 0.0, 0, 0.0, unbalanced=True)

    # Work on normalized distributions to keep reg & tau scale-consistent, then rescale
    a_norm = np.maximum(a_arr / a_arr.sum(), 1e-16)
    b_norm = np.maximum(b_arr / b_arr.sum(), 1e-16)
    log_a = np.log(a_norm)
    log_b = np.log(b_norm)

    rho_a = tau / (tau + reg)
    rho_b = tau_b / (tau_b + reg)

    n, m = c_arr.shape
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)
    k_log = -c_arr / reg

    iterations = 0
    err = float("inf")
    for it in range(1, max_iter + 1):
        f_prev = f.copy()
        g_prev = g.copy()

        f = rho_a * (reg * log_a - reg * logsumexp(k_log + g[None, :] / reg, axis=1))
        g = rho_b * (reg * log_b - reg * logsumexp(f[:, None] / reg + k_log, axis=0))
        iterations = it

        if it % 10 == 0 or it == max_iter:
            delta = float(max(np.max(np.abs(f - f_prev)), np.max(np.abs(g - g_prev))))
            err = delta
            if delta < tol:
                break

    log_p = f[:, None] / reg + k_log + g[None, :] / reg
    plan = np.exp(log_p) * total_mass

    # Re-normalize softly only if numerical collapse, preserving unbalanced relative masses
    transport_cost = float(np.sum(plan * c_arr))
    col_diff = float(np.max(np.abs(plan.sum(axis=0) - b_arr)))

    return SinkhornResult(
        plan=plan,
        cost=transport_cost,
        iterations=iterations,
        marginal_error=col_diff,
        unbalanced=True,
    )


def solve_transport(
    a: np.ndarray,
    b: np.ndarray,
    cost_matrix: np.ndarray,
    reg: float = 0.08,
    tau: Optional[float] = 0.65,
    max_iter: int = 600,
    tol: float = 1e-9,
) -> SinkhornResult:
    """Dispatches to unbalanced Sinkhorn when tau is set, else balanced Sinkhorn."""
    if tau is None:
        return sinkhorn_balanced_log(a, b, cost_matrix, reg=reg, max_iter=max_iter, tol=tol)
    return sinkhorn_unbalanced_log(a, b, cost_matrix, reg=reg, tau=tau, max_iter=max_iter, tol=tol)
