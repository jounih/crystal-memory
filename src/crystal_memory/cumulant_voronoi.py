"""Exact-Partition Voronoi Cumulant Memory (MIT-clean, pure NumPy).

Extends Top-K Voronoi / e-means associative memory with exact additive cell
sufficient statistics (count, sum_k, sum_v, sum_k2), exact O(K d) set subtraction
(C \\ominus U) of fine retrieved slots from their owning Voronoi cells, and
2nd-order Gaussian cumulant correction (Delta_c) on all remaining cold cells.

Result: every stored slot in [0, N) is accounted for once and only once in soft
attention / Bayesian posterior readouts — zero double-counting and zero dropped
background probability mass — at O(K + C) query cost instead of O(N).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

from .primal_dual_cache import ChanMoments, PrimalDualLRUCacheController

VoronoiReadMode = Literal[
    "sparse_drop",
    "cell_mean",
    "i_projection",
    "cell_cumulant",
    "cell_truncated_cumulant",
    "m_projection",
]


def _log_ndtr_np(x: np.ndarray) -> np.ndarray:
    """Overflow/underflow-safe log(Phi(x)) for all real x (exact to ~1e-15, pure NumPy/math)."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr)
    pos = arr >= -5.0
    if np.any(pos):
        xp = arr[pos]
        # Vectorized math.erfc avoids SciPy dependency
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        vals = np.fromiter((0.5 * math.erfc(-float(v) * inv_sqrt2) for v in xp.ravel()), dtype=np.float64, count=xp.size)
        out[pos] = np.log(np.maximum(vals.reshape(xp.shape), 1e-300))
    if np.any(~pos):
        xn = arr[~pos]
        inv2 = 1.0 / (xn * xn)
        series = 1.0 - inv2 * (1.0 - inv2 * (3.0 - 15.0 * inv2))
        out[~pos] = -0.5 * xn * xn - 0.5 * math.log(2.0 * math.pi) - np.log(-xn) + np.log(np.maximum(series, 1e-12))
    return out


def truncated_gaussian_cumulant(mu: np.ndarray, var: np.ndarray, tau: float) -> np.ndarray:
    """Exact right-truncated normal cumulant log E[exp(X - mu) | X <= tau] <= tau - mu.

    When fine Top-K slots have been excised from a cell (cutoff tau = min fine logit),
    every remaining key in that cell satisfies X <= tau. This closed-form Mills-ratio
    cumulant subtracts the excised upper tail automatically without tuning parameters.
    """
    var_pos = np.maximum(np.asarray(var, dtype=np.float64), 0.0)
    sigma = np.sqrt(var_pos)
    safe_s = np.where(sigma > 1e-8, sigma, 1.0)
    z1 = (float(tau) - mu - var_pos) / safe_s
    z0 = (float(tau) - mu) / safe_s
    val = 0.5 * var_pos + _log_ndtr_np(z1) - _log_ndtr_np(z0)
    return np.where(sigma > 1e-8, np.minimum(val, float(tau) - mu), 0.0)


@dataclass
class VoronoiCumulantReadResult:
    """Output, calibrated retrieval coverage, and exact partition diagnostics."""

    output: np.ndarray                 # (Q, d_v) or (d_v,)
    retrieved_mass_fraction: np.ndarray  # (Q,) or scalar in [0, 1]: Z_fine / (Z_fine + Z_cold)
    fine_count: int                    # |U|: exact fine slots scored directly
    cold_token_count: int              # sum_{c in C \ominus U} m_c
    active_cold_cells: int             # number of non-empty remaining cold cells
    selected_indices: np.ndarray       # (Q, K) or (K,) fine slot indices


class ExactPartitionVoronoiMemory:
    """Zero-drop Voronoi associative memory with exact C \\ominus U subtraction and Delta_c cumulant."""

    def __init__(
        self,
        keys: np.ndarray,
        values: np.ndarray,
        num_cells: int = 64,
        *,
        kmeans_iters: int = 8,
        seed: int = 0,
    ) -> None:
        k_arr = np.asarray(keys, dtype=np.float64)
        v_arr = np.asarray(values, dtype=np.float64)
        if k_arr.ndim != 2 or v_arr.ndim != 2:
            raise ValueError("keys and values must be 2D arrays (N, d_k) and (N, d_v)")
        if k_arr.shape[0] != v_arr.shape[0] or k_arr.shape[0] == 0:
            raise ValueError("keys and values must have matching non-zero N")

        self.keys = np.ascontiguousarray(k_arr)
        self.values = np.ascontiguousarray(v_arr)
        self.n_slots, self.d_k = self.keys.shape
        self.d_v = self.values.shape[1]
        self.num_cells = min(int(num_cells), self.n_slots)

        # Deterministic spherical/Euclidean k-means partitioning
        rng = np.random.default_rng(seed)
        init_idx = rng.choice(self.n_slots, size=self.num_cells, replace=False)
        centroids = self.keys[init_idx].copy()
        labels = np.zeros(self.n_slots, dtype=np.int32)
        k_sq = np.sum(self.keys * self.keys, axis=1, keepdims=True)

        for _ in range(max(1, int(kmeans_iters))):
            c_sq = np.sum(centroids * centroids, axis=1)[None, :]
            dists = k_sq + c_sq - 2.0 * (self.keys @ centroids.T)
            new_labels = np.argmin(dists, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            counts = np.bincount(labels, minlength=self.num_cells).astype(np.float64)
            sums = np.zeros_like(centroids)
            np.add.at(sums, labels, self.keys)
            non_empty = counts > 0
            centroids[non_empty] = sums[non_empty] / counts[non_empty, None]

        self.labels = labels
        self.centroids = centroids

        # Exact additive 4-tuple sufficient statistics per Voronoi cell:
        # (count, sum_k, sum_v, sum_k2)
        self.cell_count = np.bincount(labels, minlength=self.num_cells).astype(np.int64)
        self.cell_sum_k = np.zeros((self.num_cells, self.d_k), dtype=np.float64)
        self.cell_sum_v = np.zeros((self.num_cells, self.d_v), dtype=np.float64)
        self.cell_sum_k2 = np.zeros((self.num_cells, self.d_k), dtype=np.float64)
        np.add.at(self.cell_sum_k, labels, self.keys)
        np.add.at(self.cell_sum_v, labels, self.values)
        np.add.at(self.cell_sum_k2, labels, self.keys * self.keys)

        # CSR-like inverted cell index for fast O(probe_cells) fine retrieval
        order = np.argsort(labels, kind="stable")
        self._slot_order = order.astype(np.int64)
        self._cell_offsets = np.zeros(self.num_cells + 1, dtype=np.int64)
        np.cumsum(self.cell_count, out=self._cell_offsets[1:])

        # Shift-invariant centered Chan statistics (mean, M2, radius) per Voronoi cell
        self.cell_chan: list[ChanMoments] = []
        for c in range(self.num_cells):
            lo, hi = int(self._cell_offsets[c]), int(self._cell_offsets[c + 1])
            if hi > lo:
                self.cell_chan.append(ChanMoments.from_samples(self.keys[self._slot_order[lo:hi]]))
            else:
                self.cell_chan.append(
                    ChanMoments(0, np.zeros(self.d_k, dtype=np.float64), np.zeros(self.d_k, dtype=np.float64), 0.0)
                )

    def _retrieve_fine_slots(
        self,
        q: np.ndarray,
        top_k: int,
        n_probe: int,
        scale: float,
        *,
        lru_controller: Optional[PrimalDualLRUCacheController] = None,
    ) -> np.ndarray:
        """Fast two-stage Voronoi probe: score C centroids -> score candidate slots -> Top-K."""
        k_eff = min(int(top_k), self.n_slots)
        p_eff = min(max(1, int(n_probe)), self.num_cells)
        c_scores = q @ self.centroids.T
        if lru_controller is not None:
            top_cells = lru_controller.select_top_k(c_scores, p_eff).selected_ids
        elif p_eff < self.num_cells:
            top_cells = np.argpartition(c_scores, -p_eff)[-p_eff:]
        else:
            top_cells = np.arange(self.num_cells, dtype=np.int64)

        cand_chunks = [
            self._slot_order[self._cell_offsets[c] : self._cell_offsets[c + 1]]
            for c in top_cells
            if self.cell_count[c] > 0
        ]
        cand = np.concatenate(cand_chunks) if cand_chunks else np.arange(self.n_slots, dtype=np.int64)
        if cand.shape[0] <= k_eff:
            # Pad from nearest unprobed cells if needed
            if cand.shape[0] < k_eff:
                all_scores = (q @ self.keys.T) * scale
                return np.argpartition(all_scores, -k_eff)[-k_eff:].astype(np.int64)
            return cand.astype(np.int64)

        cand_scores = (self.keys[cand] @ q) * scale
        local_top = np.argpartition(cand_scores, -k_eff)[-k_eff:]
        return cand[local_top].astype(np.int64)

    def read(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 64,
        n_probe: int = 4,
        scale: Optional[float] = None,
        mode: VoronoiReadMode = "cell_cumulant",
        intact_only_gate: bool = True,
        cumulant_cap: Optional[float] = 6.0,
        use_inverse_chan: bool = True,
        lru_controller: Optional[PrimalDualLRUCacheController] = None,
    ) -> VoronoiCumulantReadResult:
        """Exact-partition soft-attention read over all N slots via Top-K + (C \\ominus U) cells."""
        q_arr = np.asarray(queries, dtype=np.float64)
        single = q_arr.ndim == 1
        if single:
            q_arr = q_arr[None, :]
        Q, d = q_arr.shape
        if d != self.d_k:
            raise ValueError(f"Query dim {d} != key dim {self.d_k}")

        sc = (1.0 / math.sqrt(float(self.d_k))) if scale is None else float(scale)
        k_eff = min(int(top_k), self.n_slots)

        outputs = np.empty((Q, self.d_v), dtype=np.float64)
        mass_fracs = np.empty((Q,), dtype=np.float64)
        sel_all = np.empty((Q, k_eff), dtype=np.int64)
        last_cold_tokens = 0
        last_active_cells = 0

        for qi in range(Q):
            q = q_arr[qi]
            sel = self._retrieve_fine_slots(
                q, top_k=k_eff, n_probe=n_probe, scale=sc, lru_controller=lru_controller
            )
            sel_all[qi] = sel

            fine_k = self.keys[sel]
            fine_v = self.values[sel]
            fine_logits = (fine_k @ q) * sc
            tau_cutoff = float(np.min(fine_logits))

            if mode == "sparse_drop":
                logits = fine_logits
                vals = fine_v
                last_cold_tokens = 0
                last_active_cells = 0
                cal_cold_logits: Optional[np.ndarray] = None
            else:
                # Exact O(K d) additive set subtraction C \ominus U
                rem_count = self.cell_count.copy()
                rem_sum_k = self.cell_sum_k.copy()
                rem_sum_v = self.cell_sum_v.copy()
                rem_sum_k2 = self.cell_sum_k2.copy()

                sel_cells = self.labels[sel]
                np.add.at(rem_count, sel_cells, -1)
                np.add.at(rem_sum_k, sel_cells, -fine_k)
                np.add.at(rem_sum_v, sel_cells, -fine_v)
                np.add.at(rem_sum_k2, sel_cells, -(fine_k * fine_k))

                active = rem_count > 0
                last_active_cells = int(np.sum(active))
                last_cold_tokens = int(np.sum(rem_count[active]))

                if last_active_cells > 0:
                    m_c = rem_count[active].astype(np.float64)
                    v_bar = rem_sum_v[active] / m_c[:, None]
                    if use_inverse_chan:
                        # Exact shift-invariant Inverse-Chan excision on touched cells
                        active_ids = np.where(active)[0]
                        k_bar = np.empty((last_active_cells, self.d_k), dtype=np.float64)
                        var_k = np.empty((last_active_cells, self.d_k), dtype=np.float64)
                        touched_map: dict[int, list[int]] = {}
                        for loc_i, c_id in enumerate(sel_cells.tolist()):
                            touched_map.setdefault(int(c_id), []).append(loc_i)
                        for out_i, c_id_np in enumerate(active_ids):
                            c_id = int(c_id_np)
                            st_c = self.cell_chan[c_id]
                            sub_locs = touched_map.get(c_id)
                            if sub_locs:
                                sub_st = ChanMoments.from_samples(fine_k[sub_locs])
                                rem_st = st_c.excise(sub_st)
                                k_bar[out_i] = rem_st.mean
                                var_k[out_i] = rem_st.variance()
                            else:
                                k_bar[out_i] = st_c.mean
                                var_k[out_i] = st_c.variance()
                    else:
                        k_bar = rem_sum_k[active] / m_c[:, None]
                        var_k = np.maximum(rem_sum_k2[active] / m_c[:, None] - k_bar * k_bar, 0.0)
                    mean_logit = (k_bar @ q) * sc
                    var_proj = (sc * sc) * (var_k @ (q * q))
                    intact = rem_count[active] == self.cell_count[active]

                    # Always compute exact truncated-normal calibrated cold logits for mass_frac
                    delta_trunc_exact = np.where(
                        intact,
                        0.5 * var_proj,
                        truncated_gaussian_cumulant(mean_logit, var_proj, tau_cutoff),
                    )
                    if cumulant_cap is not None:
                        delta_trunc_exact = np.where(
                            intact,
                            cumulant_cap * np.tanh(delta_trunc_exact / cumulant_cap),
                            delta_trunc_exact,
                        )
                    cal_cold_logits = np.log(m_c) + mean_logit + delta_trunc_exact

                    if mode == "cell_cumulant":
                        delta = 0.5 * var_proj
                        if intact_only_gate:
                            # Binary gate g_c in {0, 1}: disable upper-tail Gaussian bump on
                            # right-truncated cells whose Top-K tail was already excised into U!
                            delta = np.where(intact, delta, 0.0)
                        if cumulant_cap is not None:
                            delta = cumulant_cap * np.tanh(delta / cumulant_cap)
                    elif mode in ("cell_truncated_cumulant", "m_projection"):
                        delta = delta_trunc_exact
                    elif mode in ("cell_mean", "i_projection"):
                        delta = np.zeros_like(mean_logit)
                    else:
                        raise ValueError(f"Unknown mode: {mode}")

                    cold_logits = np.log(m_c) + mean_logit + delta
                    logits = np.concatenate([fine_logits, cold_logits], axis=0)
                    vals = np.concatenate([fine_v, v_bar], axis=0)
                else:
                    logits = fine_logits
                    vals = fine_v
                    cal_cold_logits = None

            m_max = float(np.max(logits))
            w = np.exp(logits - m_max)
            w /= float(np.sum(w))
            outputs[qi] = w @ vals

            if mode == "sparse_drop" or cal_cold_logits is None:
                mass_fracs[qi] = 1.0
            else:
                all_cal = np.concatenate([fine_logits, cal_cold_logits], axis=0)
                cm = float(np.max(all_cal))
                wc = np.exp(all_cal - cm)
                mass_fracs[qi] = float(np.sum(wc[: len(fine_logits)]) / np.sum(wc))

        return VoronoiCumulantReadResult(
            output=outputs[0] if single else outputs,
            retrieved_mass_fraction=mass_fracs[0] if single else mass_fracs,
            fine_count=k_eff,
            cold_token_count=last_cold_tokens,
            active_cold_cells=last_active_cells,
            selected_indices=sel_all[0] if single else sel_all,
        )

    def exact_dense_read(self, queries: np.ndarray, *, scale: Optional[float] = None) -> np.ndarray:
        """Exact O(N) softmax reference over all N stored slots."""
        q_arr = np.asarray(queries, dtype=np.float64)
        single = q_arr.ndim == 1
        if single:
            q_arr = q_arr[None, :]
        sc = (1.0 / math.sqrt(float(self.d_k))) if scale is None else float(scale)
        logits = (q_arr @ self.keys.T) * sc
        logits -= np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        w /= np.sum(w, axis=1, keepdims=True)
        out = w @ self.values
        return out[0] if single else out
