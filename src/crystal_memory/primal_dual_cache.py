"""Shift-Invariant Inverse-Chan Moments, I/M-Sandwich Certificates, & Primal-Dual LRU Hysteresis.

MIT-clean pure-NumPy primitives unifying three numerical and systems guarantees:
  1. ``ChanMoments``: Parallel Chan merge (``diamond``) and exact Inverse-Chan excision
     (``diamond_inv``: ``M' = M_1 - M_2 - (m_1 m_2 / m')(x_bar_2 - x_bar_1)^2``), which is
     translation-invariant under ``x -> x + c`` and eliminates FP16/BF16 catastrophic
     cancellation in ``E[k^2] - E[k]^2``, plus ``O(1)`` triangle-inequality radius tracking.
  2. ``bennett_variance_cumulant_ub`` & ``IMSandwichCertificate``: Two-sided online
     partition sandwich ``Z_hat^I <= Z <= Z_hat^UB`` combining the Reverse-KL I-projection
     floor (``Delta = 0``) with the variance-refined Bennett / Hoeffding-cosh upper envelope,
     yielding computable ``O(log N)`` KL, Pinsker value-L2, and Helmholtz free-energy brackets.
  3. ``PrimalDualLRUCacheController``: Online dual-price hysteresis controller
     ``pi_{t+1} = max(0, pi_t + eta * (misses_t - kappa))``, ``lambda_t = (beta + pi_t) * max(ell_t, ell_0)``
     that enforces an amortized cache-miss budget ``<= kappa`` per query across correlated streams.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ChanMoments:
    """Centered sufficient statistics ``(count, mean, m2, radius)`` immune to mean-shift cancellation."""

    count: int
    mean: np.ndarray    # (d,) sample mean x_bar
    m2: np.ndarray      # (d,) centered sum of squares sum_{i in A} (x_i - x_bar)^2 >= 0
    radius: float = 0.0  # upper bound R_A >= max_{i in A} ||x_i - x_bar||_2

    @classmethod
    def from_samples(cls, samples: np.ndarray, *, compute_dtype: np.dtype = np.float64) -> "ChanMoments":
        arr = np.asarray(samples)
        if arr.ndim == 1:
            arr = arr[None, :]
        m = int(arr.shape[0])
        if m == 0:
            return cls(count=0, mean=np.zeros(arr.shape[1], dtype=compute_dtype), m2=np.zeros(arr.shape[1], dtype=compute_dtype), radius=0.0)
        x = arr.astype(compute_dtype, copy=False)
        mean = np.mean(x, axis=0)
        diff = x - mean[None, :]
        m2 = np.sum(diff * diff, axis=0)
        rad = float(np.max(np.linalg.norm(diff.astype(np.float64), axis=1))) if m > 1 else 0.0
        return cls(count=m, mean=mean, m2=m2, radius=rad)

    def variance(self) -> np.ndarray:
        if self.count <= 0:
            return np.zeros_like(self.mean, dtype=np.float64)
        return np.maximum(self.m2.astype(np.float64) / float(self.count), 0.0)

    def merge(self, other: "ChanMoments") -> "ChanMoments":
        """Exact associative Chan merge ``self ⋄ other`` with ``O(1)`` triangle-inequality radius bound."""
        if self.count <= 0:
            return ChanMoments(other.count, other.mean.copy(), other.m2.copy(), float(other.radius))
        if other.count <= 0:
            return ChanMoments(self.count, self.mean.copy(), self.m2.copy(), float(self.radius))

        dt = self.mean.dtype
        m1 = float(self.count)
        m2 = float(other.count)
        m_tot = m1 + m2
        delta = other.mean - self.mean
        w1 = dt.type(m1 / m_tot) if hasattr(dt, "type") else (m1 / m_tot)
        w2 = dt.type(m2 / m_tot) if hasattr(dt, "type") else (m2 / m_tot)
        new_mean = self.mean + w2 * delta
        factor = dt.type((m1 * m2) / m_tot) if hasattr(dt, "type") else ((m1 * m2) / m_tot)
        new_m2 = self.m2 + other.m2 + factor * (delta * delta)

        delta_norm = float(np.linalg.norm(delta.astype(np.float64)))
        rad1 = float(self.radius) + (m2 / m_tot) * delta_norm
        rad2 = float(other.radius) + (m1 / m_tot) * delta_norm
        return ChanMoments(
            count=self.count + other.count,
            mean=new_mean,
            m2=np.maximum(new_m2, dt.type(0.0) if hasattr(dt, "type") else 0.0),
            radius=max(rad1, rad2),
        )

    def excise(self, sub: "ChanMoments") -> "ChanMoments":
        """Exact shift-invariant Inverse-Chan excision ``self ⋄⁻¹ sub`` for ``sub ⊂ self``."""
        if sub.count <= 0:
            return ChanMoments(self.count, self.mean.copy(), self.m2.copy(), float(self.radius))
        m_rem = self.count - sub.count
        dt = self.mean.dtype
        zero_dt = dt.type(0.0) if hasattr(dt, "type") else 0.0
        if m_rem <= 0:
            return ChanMoments(0, np.zeros_like(self.mean), np.zeros_like(self.m2), 0.0)

        m1 = float(self.count)
        m2 = float(sub.count)
        mr = float(m_rem)
        # Shift-invariant difference (mean_sub - mean_tot): invariant to x -> x + c!
        delta = sub.mean - self.mean
        ratio_sub = dt.type(m2 / mr) if hasattr(dt, "type") else (m2 / mr)
        mean_rem = self.mean - ratio_sub * delta
        factor = dt.type((m1 * m2) / mr) if hasattr(dt, "type") else ((m1 * m2) / mr)
        m2_rem = self.m2 - sub.m2 - factor * (delta * delta)
        m2_rem = np.maximum(m2_rem, zero_dt)

        # Triangle inequality bound for remaining points relative to shifted remainder mean:
        # ||x_j - mean_rem|| <= ||x_j - mean_tot|| + ||mean_tot - mean_rem|| <= R_1 + (m_2 / m') ||delta||
        delta_norm = float(np.linalg.norm(delta.astype(np.float64)))
        rad_rem = float(self.radius) + (m2 / mr) * delta_norm
        return ChanMoments(count=m_rem, mean=mean_rem, m2=m2_rem, radius=rad_rem)


def hoeffding_cosh_cumulant_ub(r_bound: np.ndarray) -> np.ndarray:
    """Exact Edmundson-Madansky convex-envelope log-MGF bound ``log cosh(r)`` for zero-mean ``|X| <= r``."""
    r = np.abs(np.asarray(r_bound, dtype=np.float64))
    # Stable log(cosh(r)) = r + log(1 + exp(-2r)) - log(2)
    return r + np.log1p(np.exp(-2.0 * r)) - math.log(2.0)


def bennett_variance_cumulant_ub(
    var: np.ndarray,
    r_bound: np.ndarray,
    *,
    tau_minus_mu: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rigorous zero-mean bounded-residual upper cumulant ``log E[exp(X - mu)]``.

    Combines:
      1. Variance-refined quadratic Bennett envelope ``log(1 + ((e^r - 1 - r) / r^2) * var)``,
      2. Edmundson-Madansky secant envelope ``log cosh(r)``, and
      3. Optional right-truncation ceiling ``tau - mu`` when ``X <= tau`` holds deterministically.
    """
    v = np.maximum(np.asarray(var, dtype=np.float64), 0.0)
    r = np.maximum(np.asarray(r_bound, dtype=np.float64), 0.0)

    # Safe evaluation of (exp(r) - 1 - r) / r^2 -> 0.5 + r/6 + r^2/24 for small r
    r_cap = np.minimum(r, 60.0)
    small = r_cap < 1e-3
    safe_r = np.where(small, 1.0, r_cap)
    coeff = np.where(
        small,
        0.5 + r_cap / 6.0 + (r_cap * r_cap) / 24.0,
        (np.expm1(safe_r) - safe_r) / (safe_r * safe_r),
    )
    # Handle overflow for r > 60 cleanly via linear growth
    bennett_log = np.where(
        r <= 60.0,
        np.log1p(coeff * v),
        r,
    )
    cosh_log = hoeffding_cosh_cumulant_ub(r)
    ub = np.minimum(bennett_log, cosh_log)
    if tau_minus_mu is not None:
        t_diff = np.maximum(np.asarray(tau_minus_mu, dtype=np.float64), 0.0)
        ub = np.minimum(ub, t_diff)
    return np.maximum(ub, 0.0)


@dataclass(frozen=True)
class IMSandwichCertificate:
    """Online two-sided I/M-projection partition and Helmholtz free-energy certificate."""

    log_z_lower_i: float             # log Z_hat^(0) (I-projection Jensen lower bound <= log Z)
    log_z_m_proj: float              # log Z_hat^(Psi) (M-projection calibrated cumulant estimate)
    log_z_upper_ub: float            # log Z_hat^(UB) (rigorous convex-envelope upper bound >= log Z)
    certified_kl_bound: float        # log(Z_hat^(UB) / Z_hat^(0)) >= KL(p_hat^(0) || p)
    certified_l2_bound_unit_v: float # sqrt(2 * certified_kl_bound) (multiply by V_max for ||y_hat - y||_2)
    mass_fraction_lower: float       # Z_fine / Z_hat^(UB) <= p_true(U)
    mass_fraction_upper: float       # Z_fine / Z_hat^(0)  >= p_true(U)

    def free_energy_bracket(self, beta: float, quad_offset: float = 0.0) -> Tuple[float, float]:
        """Certified bracket ``(F_lower_UB, F_upper_I)`` containing exact Helmholtz ``F_true``."""
        if beta <= 0.0:
            raise ValueError("beta must be > 0")
        f_low = float(quad_offset) - self.log_z_upper_ub / float(beta)
        f_high = float(quad_offset) - self.log_z_lower_i / float(beta)
        return f_low, f_high


@dataclass
class PrimalDualStepDiagnostics:
    """Per-step cache hit/miss and dual-price diagnostics for ``PrimalDualLRUCacheController``."""

    selected_ids: np.ndarray
    cache_hits: int
    cache_misses: int
    dual_price_before: float
    dual_price_after: float
    hysteresis_bonus: float


class PrimalDualLRUCacheController:
    """Primal-dual LRU cache-miss hysteresis controller for block-sparse KV & disk/DRAM RAG.

    At step ``t``, given candidate block/cell scores ``s_b``, resident LRU cache ``R_t`` gets a
    dual-priced hysteresis bonus:
        ``s_tilde_b = s_b + lambda_t * 1[b in R_t]``,
        ``lambda_t  = (base_beta + pi_t) * max(score_scale_t, min_scale)``,
    and after selecting ``B_t = TopK(s_tilde)``, the dual price updates via projected subgradient
    ascent on the miss budget constraint ``|B_t \\ R_t| <= target_miss_budget``:
        ``pi_{t+1} = max(0, pi_t + step_eta * (misses_t - target_miss_budget))``.
    """

    def __init__(
        self,
        capacity: int,
        *,
        target_miss_budget: float = 2.0,
        step_eta: float = 0.15,
        base_beta: float = 0.05,
        min_scale: float = 1e-3,
        max_dual_price: float = 20.0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.target_miss_budget = float(target_miss_budget)
        self.step_eta = float(step_eta)
        self.base_beta = float(base_beta)
        self.min_scale = float(min_scale)
        self.max_dual_price = float(max_dual_price)

        self.dual_price: float = 0.0
        self._lru: "OrderedDict[int, None]" = OrderedDict()
        self.total_queries: int = 0
        self.total_hits: int = 0
        self.total_misses: int = 0

    @property
    def resident_ids(self) -> Tuple[int, ...]:
        return tuple(self._lru.keys())

    @property
    def miss_rate(self) -> float:
        tot = self.total_hits + self.total_misses
        return float(self.total_misses) / float(tot) if tot > 0 else 0.0

    def reset(self) -> None:
        self.dual_price = 0.0
        self._lru.clear()
        self.total_queries = 0
        self.total_hits = 0
        self.total_misses = 0

    def select_top_k(
        self,
        scores: np.ndarray,
        top_k: int,
        *,
        candidate_ids: Optional[np.ndarray] = None,
    ) -> PrimalDualStepDiagnostics:
        """Select Top-K items with dual-priced LRU hysteresis and update LRU + dual multiplier."""
        s = np.asarray(scores, dtype=np.float64)
        if s.ndim != 1 or s.size == 0:
            raise ValueError("scores must be a non-empty 1D array")
        n_cand = int(s.size)
        ids = np.arange(n_cand, dtype=np.int64) if candidate_ids is None else np.asarray(candidate_ids, dtype=np.int64)
        if ids.shape != (n_cand,):
            raise ValueError("candidate_ids shape must match scores")

        k_eff = min(max(1, int(top_k)), n_cand)
        pos_s = s[s > 0.0]
        ell_t = float(np.std(s)) if pos_s.size < 2 else max(float(np.std(s)), 0.25 * float(np.mean(pos_s)))
        scale_eff = max(ell_t, self.min_scale)

        pi_before = self.dual_price
        bonus = (self.base_beta + pi_before) * scale_eff

        adjusted = s.copy()
        if self._lru and bonus > 0.0:
            res_mask = np.fromiter((int(cid) in self._lru for cid in ids), dtype=bool, count=n_cand)
            adjusted[res_mask] += bonus

        if k_eff < n_cand:
            pick_local = np.argpartition(adjusted, -k_eff)[-k_eff:]
            pick_local = pick_local[np.argsort(-adjusted[pick_local], kind="stable")]
        else:
            pick_local = np.argsort(-adjusted, kind="stable")

        chosen_ids = ids[pick_local]
        hits = 0
        misses = 0
        for cid_np in chosen_ids:
            cid = int(cid_np)
            if cid in self._lru:
                hits += 1
                self._lru.move_to_end(cid)
            else:
                misses += 1
                self._lru[cid] = None
                if len(self._lru) > self.capacity:
                    self._lru.popitem(last=False)

        self.dual_price = min(
            self.max_dual_price,
            max(0.0, pi_before + self.step_eta * (float(misses) - self.target_miss_budget)),
        )
        self.total_queries += 1
        self.total_hits += hits
        self.total_misses += misses

        return PrimalDualStepDiagnostics(
            selected_ids=chosen_ids,
            cache_hits=hits,
            cache_misses=misses,
            dual_price_before=pi_before,
            dual_price_after=self.dual_price,
            hysteresis_bonus=bonus,
        )
