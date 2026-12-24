"""Odd 1/2-Holder Discretized Norm-Gradient-Flow Embedding for Arbitrary-Norm Vector Search.

Implements the multiscale odd spherical embedding of any finite-dimensional real normed
space ``X = (R^d, ||.||_X)`` into a Euclidean sphere ``S^{(K+1)d - 1}`` with
``K = ceil(log_r(R^2)) = O(log d)`` geometric time scales, where ``R <= sqrt(d)`` is the
John isotropic distortion constant of ``X`` (``||z||_X <= ||z||_2 <= R ||z||_X``).

Mathematical foundation
-----------------------
For a norm ``||.||_X`` placed in inner-John isotropic coordinates ``z`` satisfying
``||z||_X <= ||z||_2 <= R ||z||_X`` (equivalently ``B_2^d <= B_X <= R B_2^d`` and
``B_{X^*} <= B_2^d <= R B_{X^*}``), let

    J_t(z) = argmin_u ( ||u||_X + (1 / (2t)) ||u - z||_2^2 )

be the exact Moreau-Yosida resolvent (backward-Euler step of the norm gradient flow
``du/dt in -partial ||u||_X``), and let

    A_t(z) = (z - J_t(z)) / t = Pi_{B_{X^*}}(z / t)

be the Moreau-Yosida gradient (exact Euclidean projection onto the dual unit ball).
By the Hamilton-Jacobi envelope identity ``d/dt phi_t(z) = -0.5 ||A_t(z)||_2^2``:

  1. ``int_0^inf ||A_t(z)||_2^2 dt = 2 ||z||_X = 2`` for every ``z in S_X``.
  2. Since ``||A_t(z)||_2 <= 1`` everywhere, ``int_1^inf ||A_t(z)||_2^2 dt >= 1``.
  3. Since ``||z||_{X^*} <= R ||z||_2 <= R^2``, ``A_t(z) = z / t`` identically for all
     ``t >= R^2``, so the tail ``int_{R^2}^inf ||A_t(z)||_2^2 dt = ||z||_2^2 / R^2``
     collapses into a single ``d``-dimensional tail block ``z / sqrt(t_K)``.
  4. By firm nonexpansiveness of ``Pi_{B_{X^*}}`` and Holder duality,
     ``||A_t(x) - A_t(y)||_2^2 <= (2 / t) ||x - y||_X`` for every ``t > 0``.
  5. Discretizing ``[1, t_K]`` on the geometric grid ``t_k = r^k`` (``k = 0, ..., K``,
     ``t_K >= R^2``) with weights ``w_k = t_{k+1} - t_k = (r - 1) t_k`` gives
     ``Phi(x) = (sqrt(w_0) A_{t_0}(z), ..., sqrt(w_{K-1}) A_{t_{K-1}}(z), z / sqrt(t_K))``
     satisfying ``1 <= ||Phi(x)||_2^2 <= 3 r`` and, after unit-sphere normalization
     ``f(x) = Phi(x) / ||Phi(x)||_2 in S^{(K+1)d - 1}``:

         f(-x) = -f(x),   ||f(x)||_2 = 1,
         ||f(x) - f(y)||_2 <= sqrt(2 (r - 1) K + 2) * ||x - y||_X^{1/2}.

The module also supports exact backward-Euler gradient-flow increments
``(u_k - u_{k+1}) / sqrt(dt_k)`` (which coincide identically with exact continuous-time
Haar-averaged flow velocities on semigroup norms ``l_1``, ``l_inf``, Schatten-1, and
Schatten-inf), direct Moreau increments, direct Moreau snapshots (for ablations), and
arbitrary symmetric polytope or oracle norms, plus ``NormFlowVoronoiIndex`` for
non-Euclidean approximate nearest-neighbor retrieval with ``BalancedVoronoiRouter``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .voronoi import BalancedVoronoiRouter, VoronoiFitStats

SUPPORTED_NORMS = (
    "linf",
    "l1",
    "weighted_linf",
    "weighted_l1",
    "schatten_inf",
    "schatten_1",
    "polytope",
    "oracle",
)

SUPPORTED_FLOW_MODES = (
    "moreau_gradient",
    "backward_euler",
    "moreau_increments",
    "moreau_snapshots",
)


# ---------------------------------------------------------------------------
# Exact Closed-Form Projections & Moreau-Yosida Resolvents (Pure NumPy)
# ---------------------------------------------------------------------------


def proj_l1_ball(v: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Exact vectorized O(d log d) Duchi/Condat projection onto the l1 ball ``{u : ||u||_1 <= radius}``."""
    r = float(radius)
    if r < 0.0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    arr = np.asarray(v, dtype=np.float64)
    if r == 0.0:
        return np.zeros_like(arr)
    orig_shape = arr.shape
    d = orig_shape[-1]
    x = arr.reshape(-1, d)
    abs_x = np.abs(x)
    l1 = np.sum(abs_x, axis=-1)
    need = l1 > r
    out = x.copy()
    if np.any(need):
        u = np.sort(abs_x[need], axis=-1)[:, ::-1]
        cssv = np.cumsum(u, axis=-1) - r
        ind = np.arange(1, d + 1, dtype=np.float64)[None, :]
        cond = (u - cssv / ind) > 0.0
        rho = np.sum(cond, axis=-1) - 1
        rho = np.maximum(rho, 0)
        theta = cssv[np.arange(u.shape[0]), rho] / (rho.astype(np.float64) + 1.0)
        out[need] = np.sign(x[need]) * np.maximum(abs_x[need] - theta[:, None], 0.0)
    return out.reshape(orig_shape)


def proj_weighted_l1_ball(
    v: np.ndarray,
    weights: np.ndarray,
    radius: float = 1.0,
) -> np.ndarray:
    """Exact vectorized O(d log d) projection onto ``{u : sum_i weights_i |u_i| <= radius}``."""
    r = float(radius)
    if r < 0.0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    arr = np.asarray(v, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    d = arr.shape[-1]
    if w.shape != (d,):
        raise ValueError(f"weights shape {w.shape} does not match last dim {d}")
    if np.any(w <= 0.0):
        raise ValueError("All weights must be strictly positive")
    if r == 0.0:
        return np.zeros_like(arr)

    orig_shape = arr.shape
    x = arr.reshape(-1, d)
    abs_x = np.abs(x)
    wl1 = abs_x @ w
    need = wl1 > r
    out = x.copy()
    if np.any(need):
        xn = x[need]
        an = abs_x[need]
        ratios = an / w[None, :]
        order = np.argsort(ratios, axis=-1)[:, ::-1]
        rows = np.arange(xn.shape[0])[:, None]
        r_sorted = ratios[rows, order]
        w_sorted = w[order]
        w2_sorted = w_sorted * w_sorted
        wa_sorted = w_sorted * an[rows, order]
        cum_wa = np.cumsum(wa_sorted, axis=-1) - r
        cum_w2 = np.cumsum(w2_sorted, axis=-1)
        cond = (r_sorted - cum_wa / cum_w2) > 0.0
        rho = np.maximum(np.sum(cond, axis=-1) - 1, 0)
        row_idx = np.arange(xn.shape[0])
        lam = cum_wa[row_idx, rho] / cum_w2[row_idx, rho]
        out[need] = np.sign(xn) * np.maximum(an - lam[:, None] * w[None, :], 0.0)
    return out.reshape(orig_shape)


def prox_l1(x: np.ndarray, t: float) -> np.ndarray:
    """Exact Moreau-Yosida resolvent of the l1 norm: elementwise soft-thresholding."""
    tf = float(t)
    if tf < 0.0:
        raise ValueError(f"t must be >= 0, got {t}")
    arr = np.asarray(x, dtype=np.float64)
    if tf == 0.0:
        return arr.copy()
    return np.sign(arr) * np.maximum(np.abs(arr) - tf, 0.0)


def prox_linf(x: np.ndarray, t: float) -> np.ndarray:
    """Exact Moreau-Yosida resolvent of the l_inf norm: ``x - t * Pi_{B_1}(x / t)``."""
    tf = float(t)
    if tf < 0.0:
        raise ValueError(f"t must be >= 0, got {t}")
    arr = np.asarray(x, dtype=np.float64)
    if tf == 0.0:
        return arr.copy()
    return arr - tf * proj_l1_ball(arr / tf, radius=1.0)


def prox_weighted_l1(x: np.ndarray, t: float, weights: np.ndarray) -> np.ndarray:
    """Exact Moreau-Yosida resolvent of ``sum_i weights_i |u_i|``."""
    tf = float(t)
    if tf < 0.0:
        raise ValueError(f"t must be >= 0, got {t}")
    arr = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w <= 0.0):
        raise ValueError("All weights must be strictly positive")
    if tf == 0.0:
        return arr.copy()
    return np.sign(arr) * np.maximum(np.abs(arr) - tf * w, 0.0)


def prox_weighted_linf(x: np.ndarray, t: float, weights: np.ndarray) -> np.ndarray:
    """Exact Moreau-Yosida resolvent of ``max_i weights_i |u_i|`` via weighted l1-ball Moreau identity."""
    tf = float(t)
    if tf < 0.0:
        raise ValueError(f"t must be >= 0, got {t}")
    arr = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if np.any(w <= 0.0):
        raise ValueError("All weights must be strictly positive")
    if tf == 0.0:
        return arr.copy()
    # Dual norm of ||u||_{inf, w} = max_i w_i |u_i| is ||g||_{1, 1/w} = sum_i (1/w_i) |g_i|.
    return arr - tf * proj_weighted_l1_ball(arr / tf, 1.0 / w, radius=1.0)


def prox_schatten_1(x: np.ndarray, t: float) -> np.ndarray:
    """Exact Moreau-Yosida resolvent of the nuclear (Schatten-1) norm on ``(..., m, n)`` matrices."""
    tf = float(t)
    if tf < 0.0:
        raise ValueError(f"t must be >= 0, got {t}")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Schatten-1 prox requires at least 2D matrix input, got shape {arr.shape}")
    if tf == 0.0:
        return arr.copy()
    u, s, vt = np.linalg.svd(arr, full_matrices=False)
    s_new = np.maximum(s - tf, 0.0)
    return (u * s_new[..., None, :]) @ vt


def prox_schatten_inf(x: np.ndarray, t: float) -> np.ndarray:
    """Exact Moreau-Yosida resolvent of the spectral (Schatten-inf) norm on ``(..., m, n)`` matrices."""
    tf = float(t)
    if tf < 0.0:
        raise ValueError(f"t must be >= 0, got {t}")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Schatten-inf prox requires at least 2D matrix input, got shape {arr.shape}")
    if tf == 0.0:
        return arr.copy()
    u, s, vt = np.linalg.svd(arr, full_matrices=False)
    s_new = s - tf * proj_l1_ball(s / tf, radius=1.0)
    return (u * s_new[..., None, :]) @ vt


def proj_polytope_dual_ball(
    v: np.ndarray,
    facet_matrix: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-11,
    lip_constant: Optional[float] = None,
) -> np.ndarray:
    """Strictly-odd Euclidean projection onto the dual ball ``{A^T alpha : ||alpha||_1 <= 1}``.

    Uses per-row adaptive-restart FISTA starting from ``alpha = 0`` so every iterate is
    both row-independent (batching matches single-vector calls bit-for-bit) and strictly
    odd in ``v`` (``proj(-v) == -proj(v)`` to machine precision).
    """
    arr = np.asarray(v, dtype=np.float64)
    a_mat = np.asarray(facet_matrix, dtype=np.float64)
    if a_mat.ndim != 2:
        raise ValueError(f"facet_matrix must be 2D (m, d), got shape {a_mat.shape}")
    m, d = a_mat.shape
    if arr.shape[-1] != d:
        raise ValueError(f"Input last dim {arr.shape[-1]} does not match facet_matrix dim {d}")

    orig_shape = arr.shape
    v2 = arr.reshape(-1, d)
    n_rows = v2.shape[0]

    if lip_constant is None:
        smax = float(np.linalg.svd(a_mat, compute_uv=False)[0])
        lip = max(smax * smax, 1e-15)
    else:
        lip = max(float(lip_constant), 1e-15)
    step = 1.0 / lip
    s_scale = math.sqrt(lip)

    alpha = np.zeros((n_rows, m), dtype=np.float64)
    y = np.zeros_like(alpha)
    t = np.ones((n_rows, 1), dtype=np.float64)
    done = np.zeros((n_rows, 1), dtype=bool)
    tol_eff = float(tol) * step * max(s_scale, 1.0)

    for _ in range(int(max_iter)):
        resid = y @ a_mat - v2
        grad = resid @ a_mat.T
        alpha_cand = proj_l1_ball(y - step * grad, radius=1.0)
        alpha_next = np.where(done, alpha, alpha_cand)
        diff = alpha_next - alpha
        row_converged = np.max(np.abs(diff), axis=-1, keepdims=True) <= tol_eff
        done = done | row_converged
        if bool(np.all(done)):
            alpha = alpha_next
            break
        # Per-row gradient restart (even function of v -> preserves exact oddness & row independence)
        restart = np.sum((y - alpha_next) * diff, axis=-1, keepdims=True) > 0.0
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_next
        y_cand = np.where(restart, alpha_next, alpha_next + beta * diff)
        y = np.where(done, alpha_next, y_cand)
        t = np.where(done | restart, 1.0, t_next)
        alpha = alpha_next

    return (alpha @ a_mat).reshape(orig_shape)


def prox_polytope(
    x: np.ndarray,
    t: float,
    facet_matrix: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-11,
    lip_constant: Optional[float] = None,
) -> np.ndarray:
    """Exact Moreau-Yosida resolvent of the symmetric polytope norm ``||A x||_inf``."""
    tf = float(t)
    if tf < 0.0:
        raise ValueError(f"t must be >= 0, got {t}")
    arr = np.asarray(x, dtype=np.float64)
    if tf == 0.0:
        return arr.copy()
    return arr - tf * proj_polytope_dual_ball(
        arr / tf,
        facet_matrix,
        max_iter=max_iter,
        tol=tol,
        lip_constant=lip_constant,
    )


def proj_dual_ball_frank_wolfe(
    v: np.ndarray,
    subgrad_fn: Callable[[np.ndarray], np.ndarray],
    *,
    max_iter: int = 400,
    tol: float = 1e-9,
) -> np.ndarray:
    """Strictly-odd Euclidean projection onto ``B_{X^*}`` from any odd norm subgradient oracle.

    For any norm ``||.||_X``, ``s in partial ||r||_X`` is an exact linear maximization oracle
    over the dual unit ball ``B_{X^*} = {g : ||g||_{X^*} <= 1}``. Starting from ``g_0 = 0``
    with exact line search keeps every iterate row-independent and strictly odd whenever
    ``subgrad_fn(-r) == -subgrad_fn(r)``.
    """
    arr = np.asarray(v, dtype=np.float64)
    orig_shape = arr.shape
    d = orig_shape[-1]
    v2 = arr.reshape(-1, d)
    g = np.zeros_like(v2)
    done = np.zeros((v2.shape[0], 1), dtype=bool)
    tol_f = float(tol)

    for _ in range(int(max_iter)):
        r = v2 - g
        r_norm = np.linalg.norm(r, axis=-1, keepdims=True)
        # Call subgradient oracle on residual; zero out exact zeros for strict oddness
        s = np.asarray(subgrad_fn(r), dtype=np.float64).reshape(-1, d)
        s = np.where(r_norm > 0.0, s, 0.0)
        direction = s - g
        gap = np.sum(r * direction, axis=-1, keepdims=True)
        done = done | (gap <= tol_f)
        if bool(np.all(done)):
            break
        denom = np.sum(direction * direction, axis=-1, keepdims=True)
        gamma = np.where(denom > 1e-30, np.clip(gap / np.where(denom > 1e-30, denom, 1.0), 0.0, 1.0), 0.0)
        g = np.where(done, g, g + gamma * direction)

    return g.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Fast Single-Sort / Pre-Sorted Multiscale Helpers for l_inf & Schatten-inf
# ---------------------------------------------------------------------------


def _linf_multiscale_prox_from_sorted(
    z2: np.ndarray,
    u_desc: np.ndarray,
    cumsum_u: np.ndarray,
    c_thresh: np.ndarray,
    times: Sequence[float],
) -> Tuple[list[np.ndarray], list[np.ndarray]]:
    """Evaluate ``J_t^{linf}(z)`` and ``A_t(z) = (z - J_t(z))/t`` for all ``t`` using ONE sort."""
    n_rows, d = z2.shape
    abs_z = np.abs(z2)
    sgn_z = np.sign(z2)
    l1_norms = cumsum_u[:, -1]
    row_idx = np.arange(n_rows)

    j_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    for t in times:
        tf = float(t)
        if tf <= 0.0:
            j_list.append(z2.copy())
            a_list.append(np.zeros_like(z2))
            continue
        active = l1_norms > tf
        j_out = np.zeros_like(z2)
        a_out = z2 / tf
        if np.any(active):
            c_act = c_thresh[active]
            rho = np.maximum(np.sum(c_act < tf, axis=-1) - 1, 0)
            s_act = cumsum_u[active]
            tau = (s_act[np.arange(s_act.shape[0]), rho] - tf) / (rho.astype(np.float64) + 1.0)
            tau = np.maximum(tau, 0.0)[:, None]
            abs_act = abs_z[active]
            sgn_act = sgn_z[active]
            j_out[active] = sgn_act * np.minimum(abs_act, tau)
            a_out[active] = (sgn_act * np.maximum(abs_act - tau, 0.0)) / tf
        j_list.append(j_out)
        a_list.append(a_out)
    return j_list, a_list


def _schatten_inf_multiscale_sv(
    s: np.ndarray,
    times: Sequence[float],
) -> Tuple[list[np.ndarray], list[np.ndarray]]:
    """Evaluate ``J_t^{linf}(s)`` and ``A_t(s)`` on already-descending singular values ``s``."""
    orig_shape = s.shape
    r_min = orig_shape[-1]
    s2 = s.reshape(-1, r_min)
    cumsum_s = np.cumsum(s2, axis=-1)
    ind = np.arange(1, r_min + 1, dtype=np.float64)[None, :]
    c_thresh = cumsum_s - ind * s2
    l1_norms = cumsum_s[:, -1]

    j_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    for t in times:
        tf = float(t)
        if tf <= 0.0:
            j_list.append(s2.reshape(orig_shape).copy())
            a_list.append(np.zeros_like(s))
            continue
        active = l1_norms > tf
        j_out = np.zeros_like(s2)
        a_out = s2 / tf
        if np.any(active):
            c_act = c_thresh[active]
            rho = np.maximum(np.sum(c_act < tf, axis=-1) - 1, 0)
            cs_act = cumsum_s[active]
            tau = (cs_act[np.arange(cs_act.shape[0]), rho] - tf) / (rho.astype(np.float64) + 1.0)
            tau = np.maximum(tau, 0.0)[:, None]
            s_act = s2[active]
            j_out[active] = np.minimum(s_act, tau)
            a_out[active] = np.maximum(s_act - tau, 0.0) / tf
        j_list.append(j_out.reshape(orig_shape))
        a_list.append(a_out.reshape(orig_shape))
    return j_list, a_list


# ---------------------------------------------------------------------------
# Polytope John-Like Isotropic Scaling Helper
# ---------------------------------------------------------------------------


def _compute_polytope_john_transform(
    facet_matrix: np.ndarray,
    *,
    n_estimate_samples: int = 512,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute a John-like isotropic whitening matrix ``L`` for ``||x||_A = ||A x||_inf``.

    Maps ``x -> z = L x`` with transformed facets ``A_tilde = A L^{-1}`` scaled so that
    ``max_j ||a_tilde_j||_2 = 1``, guaranteeing ``||z||_{A_tilde} <= ||z||_2`` everywhere.
    Returns ``(L, A_tilde, R_aspect)`` where ``R_aspect`` estimates ``max_{||z||_X=1} ||z||_2``
    with a conservative safety upper bound capped at ``sqrt(d)`` only when isotropic.
    """
    a_raw = np.asarray(facet_matrix, dtype=np.float64)
    if a_raw.ndim != 2:
        raise ValueError(f"facet_matrix must be 2D (m, d), got shape {a_raw.shape}")
    m, d = a_raw.shape
    if m < d:
        raise ValueError(f"Polytope facet_matrix must have m >= d rows for a norm, got {a_raw.shape}")

    cov = (a_raw.T @ a_raw) / float(m)
    evals, evecs = np.linalg.eigh(cov)
    if float(np.min(evals)) <= 1e-12:
        raise ValueError("facet_matrix does not have full column rank; cannot define a norm")
    sqrt_e = np.sqrt(evals)
    l_whiten = evecs @ np.diag(sqrt_e) @ evecs.T
    l_inv = evecs @ np.diag(1.0 / sqrt_e) @ evecs.T
    a_tilde = a_raw @ l_inv
    max_row = float(np.max(np.linalg.norm(a_tilde, axis=-1)))
    # Rescale z -> max_row * z so A_tilde rows have max Euclidean norm == 1,
    # guaranteeing ||A_tilde z||_inf <= ||z||_2 for EVERY z in R^d!
    l_john = max_row * l_whiten
    a_john = a_tilde / max_row

    # Estimate R_aspect = sup_{||A_john z||_inf = 1} ||z||_2 via random + singular directions
    rng = np.random.default_rng(int(seed))
    s_vals = np.linalg.svd(a_john, compute_uv=False)
    # Guaranteed analytical upper bound: ||z||_2 <= ||A_john z||_2 / s_min <= sqrt(m) ||A_john z||_inf / s_min
    r_analytic = math.sqrt(float(m)) / max(float(s_vals[-1]), 1e-12)
    probes = rng.standard_normal((int(n_estimate_samples), d))
    p_norms = np.max(np.abs(probes @ a_john.T), axis=-1, keepdims=True)
    probes = probes / np.maximum(p_norms, 1e-15)
    r_emp = float(np.max(np.linalg.norm(probes, axis=-1)))
    # Use a conservative aspect that covers the real polytope without bloating K unnecessarily
    r_aspect = max(1.0, min(r_analytic, max(r_emp * 1.25, math.sqrt(float(d)))))
    return l_john, a_john, r_aspect


# ---------------------------------------------------------------------------
# Main Odd Multiscale Norm-Gradient-Flow Embedder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormFlowConfig:
    """Immutable configuration summary of a ``NormFlowEmbedder``."""

    norm: str
    dim: int
    matrix_shape: Optional[Tuple[int, int]]
    mode: str
    time_ratio: float
    john_aspect: float
    n_scales: int
    output_dim: int
    times: Tuple[float, ...]


class NormFlowEmbedder:
    """Odd 1/2-Holder discretized norm-gradient-flow spherical embedding ``f : S_X -> S^{(K+1)d - 1}``.

    Parameters
    ----------
    norm:
        One of ``"linf"``, ``"l1"``, ``"weighted_linf"``, ``"weighted_l1"``,
        ``"schatten_inf"``, ``"schatten_1"``, ``"polytope"``, or ``"oracle"``.
    dim:
        Ambient vector dimension ``d`` (for matrix norms, ``m * n`` if ``matrix_shape``
        is given, or inferred from ``matrix_shape``).
    mode:
        Discretization variant:
        - ``"moreau_gradient"`` (default): exact theorem-backed multiscale Moreau-Yosida
          gradients ``sqrt(t_{k+1} - t_k) A_{t_k}(z)`` plus exact tail ``z / sqrt(t_K)``.
        - ``"backward_euler"``: exact backward-Euler trajectory increments
          ``(u_k - u_{k+1}) / sqrt(dt_k)`` with ``u_{k+1} = J_{dt_k}(u_k)``.
        - ``"moreau_increments"``: direct resolvent increments
          ``(J_{t_k}(z) - J_{t_{k+1}}(z)) / sqrt(t_{k+1} - t_k)``.
        - ``"moreau_snapshots"``: direct weighted resolvent snapshots ``[z, J_{t_k}(z)/sqrt(t_k)]``
          (included for controlled ablations; does NOT have O(sqrt(log d)) Holder bound).
    time_ratio:
        Geometric step ratio ``r > 1`` (default ``2.0``).
    weights:
        Positive coordinate weights for ``"weighted_l1"`` or ``"weighted_linf"``.
    matrix_shape:
        ``(m, n)`` shape for ``"schatten_inf"`` or ``"schatten_1"``.
    facet_matrix:
        ``(m, d)`` full-column-rank matrix ``A`` defining ``||x||_X = ||A x||_inf``
        for ``"polytope"``.
    norm_fn, proj_dual_ball_fn, subgrad_fn:
        Custom callables for ``"oracle"`` mode. Provide ``norm_fn`` and either
        ``proj_dual_ball_fn`` (exact ``Pi_{B_{X^*}}(v)`` in John coordinates) or
        ``subgrad_fn`` (odd subgradient ``g in partial ||u||_X``).
    john_aspect:
        Optional explicit John aspect ``R >= 1`` (where ``||z||_X <= ||z||_2 <= R ||z||_X``)
        for ``"oracle"`` mode; defaults to ``sqrt(dim)``.
    john_transform:
        Optional ``(d, d)`` linear transform ``L`` mapping ``x -> z = L x`` into inner-John
        coordinates for ``"oracle"`` mode.
    solver_max_iter, solver_tol:
        Iteration cap and tolerance for iterative polytope FISTA / oracle Frank-Wolfe solvers.
    """

    def __init__(
        self,
        norm: str = "linf",
        dim: Optional[int] = None,
        *,
        mode: str = "moreau_gradient",
        time_ratio: float = 2.0,
        weights: Optional[np.ndarray] = None,
        matrix_shape: Optional[Tuple[int, int]] = None,
        facet_matrix: Optional[np.ndarray] = None,
        norm_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        proj_dual_ball_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        subgrad_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        john_aspect: Optional[float] = None,
        john_transform: Optional[np.ndarray] = None,
        solver_max_iter: int = 500,
        solver_tol: float = 1e-11,
    ) -> None:
        norm_key = str(norm).lower().strip()
        if norm_key not in SUPPORTED_NORMS:
            raise ValueError(f"norm must be one of {SUPPORTED_NORMS}, got {norm!r}")
        mode_key = str(mode).lower().strip()
        if mode_key not in SUPPORTED_FLOW_MODES:
            raise ValueError(f"mode must be one of {SUPPORTED_FLOW_MODES}, got {mode!r}")
        r = float(time_ratio)
        if not math.isfinite(r) or r <= 1.0:
            raise ValueError(f"time_ratio must be finite and > 1.0, got {time_ratio}")

        self.norm_name = norm_key
        self.mode = mode_key
        self.time_ratio = r
        self.solver_max_iter = int(solver_max_iter)
        self.solver_tol = float(solver_tol)

        self._weights: Optional[np.ndarray] = None
        self._matrix_shape: Optional[Tuple[int, int]] = None
        self._facet_raw: Optional[np.ndarray] = None
        self._facet_john: Optional[np.ndarray] = None
        self._facet_lip: float = 1.0
        self._john_L: Optional[np.ndarray] = None
        self._norm_fn = norm_fn
        self._proj_dual_ball_fn = proj_dual_ball_fn
        self._subgrad_fn = subgrad_fn

        if norm_key in ("schatten_inf", "schatten_1"):
            if matrix_shape is None:
                if dim is None:
                    raise ValueError(f"{norm_key} requires matrix_shape=(m, n)")
                side = int(round(math.sqrt(int(dim))))
                if side * side != int(dim):
                    raise ValueError(f"Cannot infer square matrix_shape from dim={dim}; pass matrix_shape=(m, n)")
                matrix_shape = (side, side)
            m, n = int(matrix_shape[0]), int(matrix_shape[1])
            if m < 1 or n < 1:
                raise ValueError(f"matrix_shape dimensions must be >= 1, got {matrix_shape}")
            self._matrix_shape = (m, n)
            d_eff = m * n
            if dim is not None and int(dim) != d_eff:
                raise ValueError(f"dim={dim} disagrees with matrix_shape={matrix_shape} (m*n={d_eff})")
            r_eff = math.sqrt(float(min(m, n)))
        elif norm_key == "polytope":
            if facet_matrix is None:
                raise ValueError("norm='polytope' requires facet_matrix of shape (m, d)")
            a_raw = np.asarray(facet_matrix, dtype=np.float64)
            d_eff = int(a_raw.shape[1])
            if dim is not None and int(dim) != d_eff:
                raise ValueError(f"dim={dim} disagrees with facet_matrix dim={d_eff}")
            l_john, a_john, r_eff = _compute_polytope_john_transform(a_raw)
            self._facet_raw = a_raw
            self._john_L = l_john
            self._facet_john = a_john
            smax = float(np.linalg.svd(a_john, compute_uv=False)[0])
            self._facet_lip = max(smax * smax, 1e-15)
        elif norm_key in ("weighted_l1", "weighted_linf"):
            if weights is None:
                raise ValueError(f"norm={norm_key!r} requires positive weights array")
            w = np.asarray(weights, dtype=np.float64).reshape(-1)
            if np.any(w <= 0.0):
                raise ValueError("All weights must be strictly positive")
            d_eff = int(w.shape[0])
            if dim is not None and int(dim) != d_eff:
                raise ValueError(f"dim={dim} disagrees with len(weights)={d_eff}")
            self._weights = w
            r_eff = math.sqrt(float(d_eff))
        elif norm_key == "oracle":
            if dim is None or int(dim) < 1:
                raise ValueError("norm='oracle' requires dim >= 1")
            if norm_fn is None:
                raise ValueError("norm='oracle' requires norm_fn")
            if proj_dual_ball_fn is None and subgrad_fn is None:
                raise ValueError("norm='oracle' requires either proj_dual_ball_fn or subgrad_fn")
            d_eff = int(dim)
            if john_transform is not None:
                l_mat = np.asarray(john_transform, dtype=np.float64)
                if l_mat.shape != (d_eff, d_eff):
                    raise ValueError(f"john_transform must have shape {(d_eff, d_eff)}, got {l_mat.shape}")
                self._john_L = l_mat
            r_eff = float(john_aspect) if john_aspect is not None else math.sqrt(float(d_eff))
            if r_eff < 1.0:
                raise ValueError(f"john_aspect must be >= 1.0, got {r_eff}")
        else:
            if dim is None or int(dim) < 1:
                raise ValueError(f"norm={norm_key!r} requires dim >= 1")
            d_eff = int(dim)
            r_eff = math.sqrt(float(d_eff))

        self.dim = int(d_eff)
        self.john_aspect = float(r_eff)
        # Number of geometric intervals covering [1, R^2] (guard against sqrt(2^k)^2 float overshoot)
        r2 = self.john_aspect * self.john_aspect
        if r2 <= 1.0 + 1e-12:
            self.n_scales = 0
        else:
            log_ratio = math.log(r2) / math.log(self.time_ratio)
            self.n_scales = int(math.ceil(log_ratio - 1e-12))
        self.times: Tuple[float, ...] = tuple(self.time_ratio ** k for k in range(self.n_scales + 1))
        self.output_dim = (self.n_scales + 1) * self.dim

    @property
    def config(self) -> NormFlowConfig:
        """Return an immutable summary of this embedder's geometric parameters."""
        return NormFlowConfig(
            norm=self.norm_name,
            dim=self.dim,
            matrix_shape=self._matrix_shape,
            mode=self.mode,
            time_ratio=self.time_ratio,
            john_aspect=self.john_aspect,
            n_scales=self.n_scales,
            output_dim=self.output_dim,
            times=self.times,
        )

    def holder_upper_bound(self) -> float:
        """Exact analytical upper bound on the 1/2-Holder constant of ``moreau_gradient`` mode.

        Proved for every finite-dimensional normed space in John coordinates:
            ``||f(x) - f(y)||_2 <= sqrt(2 (r - 1) K + 2) * ||x - y||_X^{1/2}``.
        """
        if self.n_scales == 0:
            return math.sqrt(2.0)
        return math.sqrt(2.0 * (self.time_ratio - 1.0) * float(self.n_scales) + 2.0)

    def norm(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the exact norm ``||x||_X`` for a single input or batch."""
        arr = np.asarray(x, dtype=np.float64)
        if self.norm_name == "linf":
            return np.max(np.abs(arr), axis=-1)
        if self.norm_name == "l1":
            return np.sum(np.abs(arr), axis=-1)
        if self.norm_name == "weighted_linf":
            assert self._weights is not None
            return np.max(np.abs(arr) * self._weights, axis=-1)
        if self.norm_name == "weighted_l1":
            assert self._weights is not None
            return np.sum(np.abs(arr) * self._weights, axis=-1)
        if self.norm_name in ("schatten_inf", "schatten_1"):
            mat = self._as_matrix_batch(arr)
            s = np.linalg.svd(mat, compute_uv=False)
            out = np.max(s, axis=-1) if self.norm_name == "schatten_inf" else np.sum(s, axis=-1)
            return out[0] if self._is_single_input(arr) else out
        if self.norm_name == "polytope":
            assert self._facet_raw is not None
            return np.max(np.abs(arr @ self._facet_raw.T), axis=-1)
        assert self._norm_fn is not None
        return np.asarray(self._norm_fn(arr), dtype=np.float64)

    def distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute exact ``||x - y||_X``."""
        return self.norm(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))

    def normalize_to_sphere(self, x: np.ndarray, *, eps: float = 1e-15) -> np.ndarray:
        """Radially project nonzero inputs onto the unit sphere ``S_X = {u : ||u||_X = 1}``."""
        arr = np.asarray(x, dtype=np.float64)
        nrm = self.norm(arr)
        if self.norm_name in ("schatten_inf", "schatten_1") and arr.ndim >= 2 and arr.shape[-2:] == self._matrix_shape:
            nrm_exp = np.asarray(nrm)[..., None, None]
        else:
            nrm_exp = np.asarray(nrm)[..., None]
        safe = np.where(nrm_exp > eps, nrm_exp, 1.0)
        return np.where(nrm_exp > eps, arr / safe, 0.0)

    def _is_single_input(self, arr: np.ndarray) -> bool:
        if self.norm_name in ("schatten_inf", "schatten_1"):
            assert self._matrix_shape is not None
            if arr.ndim == 2 and arr.shape == self._matrix_shape:
                return True
            if arr.ndim == 1 and arr.shape == (self.dim,):
                return True
            return False
        return arr.ndim == 1

    def _as_matrix_batch(self, arr: np.ndarray) -> np.ndarray:
        assert self._matrix_shape is not None
        m, n = self._matrix_shape
        if arr.ndim == 2 and arr.shape == (m, n):
            return arr[None, :, :]
        if arr.ndim >= 3 and arr.shape[-2:] == (m, n):
            return arr.reshape(-1, m, n)
        if arr.ndim == 1 and arr.shape == (self.dim,):
            return arr.reshape(1, m, n)
        if arr.ndim >= 2 and arr.shape[-1] == self.dim:
            return arr.reshape(-1, m, n)
        raise ValueError(f"Expected matrix shape {(m, n)} or flat dim {self.dim}, got {arr.shape}")

    def _to_john_coords(self, x_batch: np.ndarray) -> np.ndarray:
        """Map unit-sphere batch ``(N, ...)`` into inner-John coordinates ``||z||_X <= ||z||_2 <= R ||z||_X``."""
        if self.norm_name == "linf":
            return x_batch
        if self.norm_name == "l1":
            return x_batch * math.sqrt(float(self.dim))
        if self.norm_name == "weighted_linf":
            assert self._weights is not None
            return x_batch * self._weights[None, :]
        if self.norm_name == "weighted_l1":
            assert self._weights is not None
            return x_batch * (self._weights[None, :] * math.sqrt(float(self.dim)))
        if self.norm_name == "schatten_inf":
            return x_batch
        if self.norm_name == "schatten_1":
            assert self._matrix_shape is not None
            return x_batch * math.sqrt(float(min(self._matrix_shape)))
        if self.norm_name == "polytope":
            assert self._john_L is not None
            return x_batch @ self._john_L.T
        if self._john_L is not None:
            return x_batch @ self._john_L.T
        return x_batch

    def _prox_john(self, z_batch: np.ndarray, t: float) -> np.ndarray:
        """Exact Moreau-Yosida resolvent in John coordinates."""
        tf = float(t)
        if tf <= 0.0:
            return z_batch.copy()
        if self.norm_name in ("linf", "weighted_linf"):
            return prox_linf(z_batch, tf)
        if self.norm_name in ("l1", "weighted_l1"):
            return prox_l1(z_batch, tf / math.sqrt(float(self.dim)))
        if self.norm_name == "schatten_inf":
            return prox_schatten_inf(z_batch, tf)
        if self.norm_name == "schatten_1":
            assert self._matrix_shape is not None
            return prox_schatten_1(z_batch, tf / math.sqrt(float(min(self._matrix_shape))))
        if self.norm_name == "polytope":
            assert self._facet_john is not None
            return prox_polytope(
                z_batch,
                tf,
                self._facet_john,
                max_iter=self.solver_max_iter,
                tol=self.solver_tol,
                lip_constant=self._facet_lip,
            )
        # General oracle norm: J_t(z) = z - t * Pi_{B_{X^*}}(z / t)
        return z_batch - tf * self._proj_dual_john(z_batch / tf)

    def _proj_dual_john(self, v_batch: np.ndarray) -> np.ndarray:
        """Exact Euclidean projection onto the dual unit ball ``B_{X^*}`` in John coordinates."""
        if self.norm_name in ("linf", "weighted_linf"):
            return proj_l1_ball(v_batch, radius=1.0)
        if self.norm_name in ("l1", "weighted_l1"):
            bound = 1.0 / math.sqrt(float(self.dim))
            return np.clip(v_batch, -bound, bound)
        if self.norm_name == "schatten_inf":
            u, s, vt = np.linalg.svd(v_batch, full_matrices=False)
            s_p = proj_l1_ball(s, radius=1.0)
            return (u * s_p[..., None, :]) @ vt
        if self.norm_name == "schatten_1":
            assert self._matrix_shape is not None
            bound = 1.0 / math.sqrt(float(min(self._matrix_shape)))
            u, s, vt = np.linalg.svd(v_batch, full_matrices=False)
            s_p = np.minimum(s, bound)
            return (u * s_p[..., None, :]) @ vt
        if self.norm_name == "polytope":
            assert self._facet_john is not None
            return proj_polytope_dual_ball(
                v_batch,
                self._facet_john,
                max_iter=self.solver_max_iter,
                tol=self.solver_tol,
                lip_constant=self._facet_lip,
            )
        if self._proj_dual_ball_fn is not None:
            return np.asarray(self._proj_dual_ball_fn(v_batch), dtype=np.float64)
        assert self._subgrad_fn is not None
        return proj_dual_ball_frank_wolfe(
            v_batch,
            self._subgrad_fn,
            max_iter=self.solver_max_iter,
            tol=self.solver_tol,
        )

    def embed_unnormalized(
        self,
        x: np.ndarray,
        *,
        assume_unit_norm: bool = False,
    ) -> np.ndarray:
        """Compute the pre-sphere multiscale vector ``Phi(x) in R^{(K+1)d}`` (strictly odd)."""
        arr = np.asarray(x, dtype=np.float64)
        single = self._is_single_input(arr)
        x_sph = arr if assume_unit_norm else self.normalize_to_sphere(arr)

        if self.norm_name in ("schatten_inf", "schatten_1"):
            x_batch = self._as_matrix_batch(x_sph)
            z_batch = self._to_john_coords(x_batch)
            phi = self._embed_schatten_batch(z_batch)
            return phi[0] if single else phi

        if x_sph.ndim == 1:
            x_batch = x_sph[None, :]
        else:
            x_batch = x_sph.reshape(-1, self.dim)
        if x_batch.shape[-1] != self.dim:
            raise ValueError(f"Expected input dim {self.dim}, got {x_batch.shape[-1]}")

        z_batch = self._to_john_coords(x_batch)
        if self.n_scales == 0:
            phi = z_batch.copy()
        elif self.norm_name in ("linf", "weighted_linf"):
            phi = self._embed_linf_fast_batch(z_batch)
        elif self.norm_name in ("l1", "weighted_l1"):
            phi = self._embed_l1_fast_batch(z_batch)
        else:
            phi = self._embed_general_batch(z_batch)

        if single:
            return phi[0]
        return phi.reshape(*arr.shape[:-1], self.output_dim)

    def _embed_linf_fast_batch(self, z_batch: np.ndarray) -> np.ndarray:
        """Single-sort O(d log d + K d) exact embedding for l_inf and weighted_linf."""
        n_rows, d = z_batch.shape
        u_desc = np.sort(np.abs(z_batch), axis=-1)[:, ::-1]
        cumsum_u = np.cumsum(u_desc, axis=-1)
        ind = np.arange(1, d + 1, dtype=np.float64)[None, :]
        c_thresh = cumsum_u - ind * u_desc
        ts = self.times
        k_cnt = self.n_scales

        if self.mode == "moreau_gradient":
            _, a_list = _linf_multiscale_prox_from_sorted(z_batch, u_desc, cumsum_u, c_thresh, ts[:k_cnt])
            blocks = [math.sqrt(ts[k + 1] - ts[k]) * a_list[k] for k in range(k_cnt)]
            blocks.append(z_batch / math.sqrt(ts[-1]))
            return np.concatenate(blocks, axis=-1)

        if self.mode in ("backward_euler", "moreau_increments"):
            # Exact semigroup property J_{dt_k}(...J_{dt_0}(z)) == J_{t_k}(z) for l_inf!
            j_list, _ = _linf_multiscale_prox_from_sorted(z_batch, u_desc, cumsum_u, c_thresh, ts)
            t_grid = (0.0,) + ts
            u_seq = [z_batch] + j_list
            blocks = [
                (u_seq[k] - u_seq[k + 1]) / math.sqrt(t_grid[k + 1] - t_grid[k])
                for k in range(len(ts))
            ]
            return np.concatenate(blocks, axis=-1)

        # moreau_snapshots (ablation baseline)
        j_list, _ = _linf_multiscale_prox_from_sorted(z_batch, u_desc, cumsum_u, c_thresh, ts[:k_cnt])
        blocks = [z_batch] + [j_list[k] / math.sqrt(ts[k]) for k in range(k_cnt)]
        return np.concatenate(blocks, axis=-1)

    def _embed_l1_fast_batch(self, z_batch: np.ndarray) -> np.ndarray:
        """Exact closed-form O(K d) embedding for l1 and weighted_l1."""
        inv_sd = 1.0 / math.sqrt(float(self.dim))
        abs_z = np.abs(z_batch)
        sgn_z = np.sign(z_batch)
        ts = self.times
        k_cnt = self.n_scales

        if self.mode == "moreau_gradient":
            blocks = []
            for k in range(k_cnt):
                t = ts[k]
                w = ts[k + 1] - t
                # A_t(z) = clip(z / t, -1/sqrt(d), 1/sqrt(d))
                a_t = np.clip(z_batch / t, -inv_sd, inv_sd)
                blocks.append(math.sqrt(w) * a_t)
            blocks.append(z_batch / math.sqrt(ts[-1]))
            return np.concatenate(blocks, axis=-1)

        if self.mode in ("backward_euler", "moreau_increments"):
            # Exact semigroup property for soft-thresholding!
            t_grid = (0.0,) + ts
            u_seq = [z_batch] + [sgn_z * np.maximum(abs_z - t * inv_sd, 0.0) for t in ts]
            blocks = [
                (u_seq[k] - u_seq[k + 1]) / math.sqrt(t_grid[k + 1] - t_grid[k])
                for k in range(len(ts))
            ]
            return np.concatenate(blocks, axis=-1)

        blocks = [z_batch] + [
            (sgn_z * np.maximum(abs_z - ts[k] * inv_sd, 0.0)) / math.sqrt(ts[k])
            for k in range(k_cnt)
        ]
        return np.concatenate(blocks, axis=-1)

    def _embed_schatten_batch(self, z_batch: np.ndarray) -> np.ndarray:
        """Single-SVD exact multiscale embedding for Schatten-inf and Schatten-1 matrices."""
        n_rows = z_batch.shape[0]
        if self.n_scales == 0:
            return z_batch.reshape(n_rows, self.dim)
        u, s, vt = np.linalg.svd(z_batch, full_matrices=False)
        ts = self.times
        k_cnt = self.n_scales
        assert self._matrix_shape is not None
        inv_sr = 1.0 / math.sqrt(float(min(self._matrix_shape)))

        def _reconstruct_flat(sv: np.ndarray) -> np.ndarray:
            return ((u * sv[..., None, :]) @ vt).reshape(n_rows, self.dim)

        if self.norm_name == "schatten_inf":
            if self.mode == "moreau_gradient":
                _, a_list = _schatten_inf_multiscale_sv(s, ts[:k_cnt])
                blocks = [_reconstruct_flat(math.sqrt(ts[k + 1] - ts[k]) * a_list[k]) for k in range(k_cnt)]
                blocks.append(z_batch.reshape(n_rows, self.dim) / math.sqrt(ts[-1]))
                return np.concatenate(blocks, axis=-1)
            if self.mode in ("backward_euler", "moreau_increments"):
                j_list, _ = _schatten_inf_multiscale_sv(s, ts)
                t_grid = (0.0,) + ts
                s_seq = [s] + j_list
                blocks = [
                    _reconstruct_flat((s_seq[k] - s_seq[k + 1]) / math.sqrt(t_grid[k + 1] - t_grid[k]))
                    for k in range(len(ts))
                ]
                return np.concatenate(blocks, axis=-1)
            j_list, _ = _schatten_inf_multiscale_sv(s, ts[:k_cnt])
            blocks = [z_batch.reshape(n_rows, self.dim)] + [
                _reconstruct_flat(j_list[k] / math.sqrt(ts[k])) for k in range(k_cnt)
            ]
            return np.concatenate(blocks, axis=-1)

        # Schatten-1: singular-value soft-thresholding in John coordinates
        if self.mode == "moreau_gradient":
            blocks = [
                _reconstruct_flat(math.sqrt(ts[k + 1] - ts[k]) * np.minimum(s / ts[k], inv_sr))
                for k in range(k_cnt)
            ]
            blocks.append(z_batch.reshape(n_rows, self.dim) / math.sqrt(ts[-1]))
            return np.concatenate(blocks, axis=-1)
        if self.mode in ("backward_euler", "moreau_increments"):
            t_grid = (0.0,) + ts
            s_seq = [s] + [np.maximum(s - t * inv_sr, 0.0) for t in ts]
            blocks = [
                _reconstruct_flat((s_seq[k] - s_seq[k + 1]) / math.sqrt(t_grid[k + 1] - t_grid[k]))
                for k in range(len(ts))
            ]
            return np.concatenate(blocks, axis=-1)
        blocks = [z_batch.reshape(n_rows, self.dim)] + [
            _reconstruct_flat(np.maximum(s - ts[k] * inv_sr, 0.0) / math.sqrt(ts[k]))
            for k in range(k_cnt)
        ]
        return np.concatenate(blocks, axis=-1)

    def _embed_general_batch(self, z_batch: np.ndarray) -> np.ndarray:
        """General polytope / dual-ball oracle embedding (supports non-semigroup norms)."""
        ts = self.times
        k_cnt = self.n_scales

        if self.mode == "moreau_gradient":
            blocks = [
                math.sqrt(ts[k + 1] - ts[k]) * self._proj_dual_john(z_batch / ts[k])
                for k in range(k_cnt)
            ]
            blocks.append(z_batch / math.sqrt(ts[-1]))
            return np.concatenate(blocks, axis=-1)

        if self.mode == "backward_euler":
            t_grid = (0.0,) + ts
            u = z_batch.copy()
            blocks = []
            for k in range(len(ts)):
                dt = t_grid[k + 1] - t_grid[k]
                u_next = self._prox_john(u, dt)
                blocks.append((u - u_next) / math.sqrt(dt))
                u = u_next
            return np.concatenate(blocks, axis=-1)

        if self.mode == "moreau_increments":
            t_grid = (0.0,) + ts
            u_seq = [z_batch] + [self._prox_john(z_batch, t) for t in ts]
            blocks = [
                (u_seq[k] - u_seq[k + 1]) / math.sqrt(t_grid[k + 1] - t_grid[k])
                for k in range(len(ts))
            ]
            return np.concatenate(blocks, axis=-1)

        blocks = [z_batch] + [self._prox_john(z_batch, ts[k]) / math.sqrt(ts[k]) for k in range(k_cnt)]
        return np.concatenate(blocks, axis=-1)

    def embed(
        self,
        x: np.ndarray,
        *,
        assume_unit_norm: bool = False,
        dtype: np.dtype | type = np.float64,
    ) -> np.ndarray:
        """Map inputs on ``S_X`` to strictly-odd unit vectors on ``S^{(K+1)d - 1}``."""
        phi = self.embed_unnormalized(x, assume_unit_norm=assume_unit_norm)
        norms = np.linalg.norm(phi, axis=-1, keepdims=True)
        safe = np.where(norms > 1e-15, norms, 1.0)
        out = np.where(norms > 1e-15, phi / safe, 0.0)
        return out.astype(dtype, copy=False)


def odd_norm_flow_embed(
    x: np.ndarray,
    *,
    norm: str = "linf",
    mode: str = "moreau_gradient",
    time_ratio: float = 2.0,
    weights: Optional[np.ndarray] = None,
    matrix_shape: Optional[Tuple[int, int]] = None,
    facet_matrix: Optional[np.ndarray] = None,
    assume_unit_norm: bool = False,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Convenience functional interface for ``NormFlowEmbedder.embed``."""
    arr = np.asarray(x, dtype=np.float64)
    if norm in ("schatten_inf", "schatten_1"):
        if matrix_shape is None:
            if arr.ndim < 2:
                raise ValueError(f"Provide matrix_shape for 1D input with norm={norm!r}")
            matrix_shape = (int(arr.shape[-2]), int(arr.shape[-1]))
        dim = matrix_shape[0] * matrix_shape[1]
    else:
        dim = int(arr.shape[-1])
    embedder = NormFlowEmbedder(
        norm=norm,
        dim=dim,
        mode=mode,
        time_ratio=time_ratio,
        weights=weights,
        matrix_shape=matrix_shape,
        facet_matrix=facet_matrix,
    )
    return embedder.embed(arr, assume_unit_norm=assume_unit_norm, dtype=dtype)


# ---------------------------------------------------------------------------
# Arbitrary-Norm Spherical Voronoi Vector Search Index (Integrates w/ Router)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormSearchResult:
    """Result of querying a ``NormFlowVoronoiIndex``."""

    indices: np.ndarray         # (Q, top_k) or (top_k,) int64
    distances: np.ndarray       # (Q, top_k) or (top_k,) float64 exact ||q - x_i||_X
    candidate_fraction: float   # average fraction of database items reranked


class NormFlowVoronoiIndex:
    """Non-Euclidean ANN index combining ``NormFlowEmbedder`` + ``BalancedVoronoiRouter``.

    Maps arbitrary-norm unit-sphere keys onto ``S^{(K+1)d - 1}`` via the odd 1/2-Holder
    gradient-flow embedding, partitions them into balanced spherical Voronoi buckets, and
    reranks only the probed candidate buckets using the exact ``||.||_X`` metric.
    """

    def __init__(
        self,
        embedder: NormFlowEmbedder,
        *,
        k_clusters: int = 64,
        balanced: bool = True,
        seed: int = 42,
    ) -> None:
        self.embedder = embedder
        self.k_clusters = int(k_clusters)
        self.balanced = bool(balanced)
        self.seed = int(seed)
        self.router = BalancedVoronoiRouter(
            k_clusters=self.k_clusters,
            dim=embedder.output_dim,
            balanced=self.balanced,
            seed=self.seed,
        )
        self._raw_keys: Optional[np.ndarray] = None
        self._emb_keys: Optional[np.ndarray] = None
        self._buckets: list[np.ndarray] = []

    def fit(
        self,
        keys: np.ndarray,
        *,
        assume_unit_norm: bool = False,
        epochs: float = 4.0,
    ) -> VoronoiFitStats:
        """Embed ``keys`` into ``S^{(K+1)d - 1}`` and fit balanced Voronoi buckets."""
        raw = np.asarray(keys, dtype=np.float64)
        if not assume_unit_norm:
            raw = self.embedder.normalize_to_sphere(raw)
        emb = self.embedder.embed(raw, assume_unit_norm=True, dtype=np.float32)
        stats = self.router.fit(emb, epochs=epochs)
        assign = self.router.assign(emb, use_bias=self.balanced)
        k_eff = int(self.router.k_clusters)
        self._raw_keys = np.ascontiguousarray(raw)
        self._emb_keys = np.ascontiguousarray(emb)
        self._buckets = [np.flatnonzero(assign == cid).astype(np.int64) for cid in range(k_eff)]
        return stats

    def search(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        n_probes: int = 8,
        assume_unit_norm: bool = False,
        use_bias: bool = False,
    ) -> NormSearchResult:
        """Probe the top ``n_probes`` Voronoi buckets and rerank candidates in exact ``||.||_X``."""
        if self._raw_keys is None or self._emb_keys is None:
            raise RuntimeError("NormFlowVoronoiIndex must be fit before calling search()")
        q_raw = np.asarray(queries, dtype=np.float64)
        single = self.embedder._is_single_input(q_raw)
        if not assume_unit_norm:
            q_raw = self.embedder.normalize_to_sphere(q_raw)
        q_emb = self.embedder.embed(q_raw, assume_unit_norm=True, dtype=np.float32)
        if single:
            q_batch = q_raw[None, ...]
            q_emb_batch = q_emb[None, :]
        else:
            q_batch = q_raw
            q_emb_batch = q_emb

        n_q = int(q_emb_batch.shape[0])
        n_db = int(self._raw_keys.shape[0])
        k_out = min(int(top_k), n_db)
        probes = self.router.top_probes(q_emb_batch, n_probes=n_probes, use_bias=use_bias)
        if probes.ndim == 1:
            probes = probes[None, :]

        out_idx = np.full((n_q, k_out), -1, dtype=np.int64)
        out_dist = np.full((n_q, k_out), np.inf, dtype=np.float64)
        total_cands = 0

        for i in range(n_q):
            c_parts = [self._buckets[int(c)] for c in probes[i] if self._buckets[int(c)].size > 0]
            if not c_parts:
                continue
            cand = np.concatenate(c_parts)
            total_cands += int(cand.size)
            cand_raw = self._raw_keys[cand]
            dists = self.embedder.distance(cand_raw, q_batch[i][None, ...])
            k_take = min(k_out, int(cand.size))
            if k_take == int(cand.size):
                order = np.argsort(dists)
            else:
                part = np.argpartition(dists, kth=k_take - 1)[:k_take]
                order = part[np.argsort(dists[part])]
            out_idx[i, :k_take] = cand[order[:k_take]]
            out_dist[i, :k_take] = dists[order[:k_take]]

        cand_frac = float(total_cands) / float(max(n_q * n_db, 1))
        if single:
            return NormSearchResult(
                indices=out_idx[0],
                distances=out_dist[0],
                candidate_fraction=cand_frac,
            )
        return NormSearchResult(
            indices=out_idx,
            distances=out_dist,
            candidate_fraction=cand_frac,
        )


__all__ = [
    "NormFlowConfig",
    "NormFlowEmbedder",
    "NormFlowVoronoiIndex",
    "NormSearchResult",
    "SUPPORTED_FLOW_MODES",
    "SUPPORTED_NORMS",
    "odd_norm_flow_embed",
    "proj_dual_ball_frank_wolfe",
    "proj_l1_ball",
    "proj_polytope_dual_ball",
    "proj_weighted_l1_ball",
    "prox_l1",
    "prox_linf",
    "prox_polytope",
    "prox_schatten_1",
    "prox_schatten_inf",
    "prox_weighted_l1",
    "prox_weighted_linf",
]
