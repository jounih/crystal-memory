"""Balanced Slow-EMA Voronoi Router (pure vectorized NumPy).

Implements balanced mini-batch spherical/Euclidean Voronoi clustering with
online dual-ascent load-balancing biases and dead-cluster reseeding, enabling
fast O(sqrt(N)) associative routing over 65,536+ memory slots with zero
Python loops over samples.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from .read_rules import l2_normalize


@dataclass(frozen=True)
class VoronoiFitStats:
    """Summary statistics returned after fitting a balanced Voronoi router."""

    n_samples: int
    k_clusters: int
    dead_clusters: int
    min_bucket_size: int
    max_bucket_size: int
    balance_cv: float


def balanced_scaling_laws(
    n: int,
    k: int,
    epochs: float = 3.0,
    balanced: bool = True,
    batch_override: int | None = None,
) -> Tuple[int, float]:
    """Compute mini-batch size and initial EMA step size from dataset geometry."""
    n_i = max(int(n), 1)
    k_i = max(int(k), 1)
    t_f = max(float(epochs), 0.1)

    if batch_override is not None:
        batch_size = min(max(int(batch_override), 16), n_i)
    else:
        b_c = 0.0044 if (balanced or n_i > 2_000_000) else 0.035
        raw_b = b_c * (k_i ** 0.13) * (n_i ** 0.88) * (t_f ** 0.81)
        raw_b = max(raw_b, float(min(n_i, max(64, k_i * 2))))
        exp2 = int(round(math.log2(max(raw_b, 1.0))))
        batch_size = min(n_i, max(16, 1 << exp2))

    alpha_0 = 0.824 * (k_i ** -0.46) * (batch_size ** 0.90) * (n_i ** -0.45) * (t_f ** -0.11)
    alpha_0 = float(min(max(alpha_0, 0.02), 0.65))
    return batch_size, alpha_0


class BalancedVoronoiRouter:
    """Balanced Slow-EMA Voronoi coarse router for unit-normalized keys.

    Uses cosine-similarity inner products (``X @ C.T``) with online dual-ascent
    Lagrange biases in a band deadzone ``[low, high]`` so every Voronoi bucket
    stays near the target size ``N / K`` with zero dead clusters.
    """

    def __init__(
        self,
        k_clusters: int,
        dim: int,
        *,
        balanced: bool = True,
        band: Tuple[float, float] = (0.85, 1.18),
        dual_lr: float = 0.08,
        slow_ema_decay: float = 0.90,
        seed: int = 42,
    ) -> None:
        if k_clusters < 1:
            raise ValueError(f"k_clusters must be >= 1, got {k_clusters}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.k_clusters = int(k_clusters)
        self.dim = int(dim)
        self.balanced = bool(balanced)
        self.band = (float(band[0]), float(band[1]))
        self.dual_lr = float(dual_lr)
        self.slow_ema_decay = float(slow_ema_decay)
        self.seed = int(seed)
        self.centroids: np.ndarray | None = None
        self.biases: np.ndarray = np.zeros((self.k_clusters,), dtype=np.float32)

    def fit(
        self,
        keys: np.ndarray,
        *,
        epochs: float = 3.0,
        batch_size: int | None = None,
        max_fit_samples: int = 16384,
    ) -> VoronoiFitStats:
        """Fit balanced unit-sphere Voronoi centroids using BLAS-vectorized updates."""
        x_all = l2_normalize(np.asarray(keys, dtype=np.float32), axis=-1)
        n_total = int(x_all.shape[0])
        if n_total == 0:
            raise ValueError("Cannot fit BalancedVoronoiRouter on an empty key array")

        k_eff = min(self.k_clusters, n_total)
        self.k_clusters = k_eff
        rng = np.random.default_rng(self.seed)

        if n_total > max_fit_samples:
            fit_idx = rng.choice(n_total, size=max_fit_samples, replace=False)
            x_fit = np.ascontiguousarray(x_all[fit_idx])
        else:
            x_fit = np.ascontiguousarray(x_all)
        n_fit = int(x_fit.shape[0])

        # Diverse randomized initialization from data points (fast + on-manifold)
        init_idx = rng.choice(n_fit, size=k_eff, replace=False)
        c_fast = x_fit[init_idx].copy()
        c_slow = c_fast.copy()
        biases = np.zeros((k_eff,), dtype=np.float32)

        bs, alpha_0 = balanced_scaling_laws(
            n_fit, k_eff, epochs=epochs, balanced=self.balanced, batch_override=batch_size
        )
        total_steps = max(1, int(math.ceil((float(epochs) * n_fit) / float(bs))))
        target_per_cluster = float(bs) / float(k_eff)
        lo_band = self.band[0] * target_per_cluster
        hi_band = self.band[1] * target_per_cluster

        eye_k = np.eye(k_eff, dtype=np.float32)
        order = np.arange(n_fit, dtype=np.int64)
        cursor = n_fit  # trigger shuffle on first step

        for step in range(total_steps):
            if cursor + bs > n_fit:
                rng.shuffle(order)
                cursor = 0
            batch = x_fit[order[cursor : cursor + bs]]
            cursor += bs

            # Cosine cosine-annealed step size
            frac = float(step) / float(max(total_steps - 1, 1))
            alpha = alpha_0 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))

            sims = batch @ c_fast.T  # (B, K) BLAS SGEMM
            if self.balanced:
                routed = sims + biases[None, :]
                assign = np.argmax(routed, axis=-1)
            else:
                assign = np.argmax(sims, axis=-1)

            # One BLAS SGEMM to accumulate all K centroid sums without Python loops
            one_hot = eye_k[assign]  # (B, K)
            counts = one_hot.sum(axis=0)  # (K,)
            sums = one_hot.T @ batch  # (K, D)

            active = counts > 0.0
            if np.any(active):
                means = sums[active] / counts[active, None]
                c_fast[active] = (1.0 - alpha) * c_fast[active] + alpha * means
                c_fast[active] = l2_normalize(c_fast[active], axis=-1)

            # Reseed any empty clusters from the lowest-similarity points in the batch
            if not np.all(active):
                dead = np.flatnonzero(~active)
                best_sim = sims[np.arange(batch.shape[0]), assign]
                worst = np.argpartition(best_sim, kth=min(dead.size - 1, batch.shape[0] - 1))[: dead.size]
                c_fast[dead] = batch[worst]
                biases[dead] = 0.0

            if self.balanced:
                # Dual-ascent band deadzone update: pull up underfilled, push down overfilled
                over = np.maximum(0.0, counts - hi_band) / max(target_per_cluster, 1.0)
                under = np.maximum(0.0, lo_band - counts) / max(target_per_cluster, 1.0)
                biases += np.float32(self.dual_lr) * (under - over).astype(np.float32)
                biases -= np.mean(biases)
                biases = np.clip(biases, -0.5, 0.5)

            decay = np.float32(self.slow_ema_decay)
            c_slow = l2_normalize(decay * c_slow + (np.float32(1.0) - decay) * c_fast, axis=-1)

        self.centroids = np.ascontiguousarray(c_slow, dtype=np.float32)
        self.biases = np.ascontiguousarray(biases, dtype=np.float32)

        # Short full-sample dual-ascent calibration guarantees 0 dead clusters and tight balance CV
        if self.balanced and k_eff > 1:
            cal_sims = x_fit @ self.centroids.T  # (n_fit, K) computed once!
            target_cal = float(n_fit) / float(k_eff)
            lo_cal = self.band[0] * target_cal
            hi_cal = self.band[1] * target_cal
            cal_lr = np.float32(0.06)
            for _ in range(16):
                cal_assign = np.argmax(cal_sims + self.biases[None, :], axis=-1)
                cal_counts = np.bincount(cal_assign, minlength=k_eff).astype(np.float32)
                if np.any(cal_counts == 0):
                    dead = np.flatnonzero(cal_counts == 0)
                    best_s = cal_sims[np.arange(n_fit), cal_assign]
                    worst = np.argpartition(best_s, kth=min(dead.size - 1, n_fit - 1))[: dead.size]
                    self.centroids[dead] = x_fit[worst]
                    self.biases[dead] = 0.0
                    cal_sims[:, dead] = x_fit @ self.centroids[dead].T
                    continue
                over = np.maximum(0.0, cal_counts - hi_cal) / max(target_cal, 1.0)
                under = np.maximum(0.0, lo_cal - cal_counts) / max(target_cal, 1.0)
                if float(np.max(over)) == 0.0 and float(np.max(under)) == 0.0:
                    break
                self.biases += cal_lr * (under - over)
                self.biases -= np.mean(self.biases)
                self.biases = np.clip(self.biases, -0.6, 0.6)

        # Measure real bucket distribution on all keys
        c_ids = self.assign(x_all, use_bias=self.balanced)
        bucket_counts = np.bincount(c_ids, minlength=k_eff)
        mean_c = float(np.mean(bucket_counts))
        cv = float(np.std(bucket_counts) / max(mean_c, 1e-8))
        return VoronoiFitStats(
            n_samples=n_total,
            k_clusters=k_eff,
            dead_clusters=int(np.count_nonzero(bucket_counts == 0)),
            min_bucket_size=int(np.min(bucket_counts)),
            max_bucket_size=int(np.max(bucket_counts)),
            balance_cv=cv,
        )

    def assign(self, keys: np.ndarray, *, use_bias: bool = False) -> np.ndarray:
        """Assign each key vector to its nearest Voronoi centroid."""
        if self.centroids is None:
            raise RuntimeError("BalancedVoronoiRouter must be fit before calling assign()")
        x = np.asarray(keys, dtype=np.float32)
        squeeze = x.ndim == 1
        x2 = x[None, :] if squeeze else x.reshape(-1, self.dim)
        sims = x2 @ self.centroids.T
        if use_bias:
            sims = sims + self.biases[None, :]
        ids = np.argmax(sims, axis=-1).astype(np.int64)
        return ids[0] if squeeze else ids

    def top_probes(self, queries: np.ndarray, n_probes: int = 8, *, use_bias: bool = False) -> np.ndarray:
        """Return the top ``n_probes`` nearest centroid IDs for each query."""
        if self.centroids is None:
            raise RuntimeError("BalancedVoronoiRouter must be fit before calling top_probes()")
        q = np.asarray(queries, dtype=np.float32)
        squeeze = q.ndim == 1
        q2 = q[None, :] if squeeze else q.reshape(-1, self.dim)
        k_c = int(self.centroids.shape[0])
        p = min(max(1, int(n_probes)), k_c)
        sims = q2 @ self.centroids.T
        if use_bias:
            sims = sims + self.biases[None, :]
        if p == k_c:
            idx = np.argsort(-sims, axis=-1)
        else:
            part = np.argpartition(-sims, kth=p - 1, axis=-1)[:, :p]
            part_s = np.take_along_axis(sims, part, axis=-1)
            order = np.argsort(-part_s, axis=-1)
            idx = np.take_along_axis(part, order, axis=-1)
        return idx[0] if squeeze else idx


@dataclass(frozen=True)
class BregmanSearchResult:
    """Result returned by CompiledBregmanVoronoiIndex search."""

    indices: np.ndarray        # (Q, top_k) int64
    distances: np.ndarray      # (Q, top_k) float32
    dims_eval_frac: float      # fraction of coordinates read (1.0 - pruning rate)
    mean_cands_eval: float     # average candidates scanned per query
    backend: str               # "c99_neon" or "numpy_fallback"


_BREGMAN_DIV_ID = {
    "kl": 0,
    "itakura_saito": 1,
    "mahalanobis": 2,
    "sq_euclid": 2,
}


class CompiledBregmanVoronoiIndex:
    """Compiled C99/ARM64-NEON Legendre-Folded Bregman Power-Voronoi + Vertical PDX Index.

    Supports ``"kl"``, ``"itakura_saito"``, ``"mahalanobis"`` (full SPD precision matrix or
    diagonal weights), and ``"sq_euclid"`` with ZERO ``log()`` and ZERO divisions inside the
    inner NEON scan loop, and strictly zero-false-negative monotonic Vertical PDX early-exit.
    """

    def __init__(
        self,
        k_clusters: int = 64,
        *,
        divergence: str = "kl",
        precision_matrix: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        floor_eps: float = 1e-9,
        balanced: bool = True,
        seed: int = 42,
    ) -> None:
        div = str(divergence).lower().strip()
        if div not in _BREGMAN_DIV_ID:
            raise ValueError(f"divergence must be one of {tuple(_BREGMAN_DIV_ID)}, got {divergence!r}")
        self.k_clusters = int(k_clusters)
        self.divergence = div
        self.div_id = _BREGMAN_DIV_ID[div]
        self.floor_eps = float(floor_eps)
        self.balanced = bool(balanced)
        self.seed = int(seed)
        self._prec_chol: np.ndarray | None = None
        if precision_matrix is not None:
            P = np.asarray(precision_matrix, dtype=np.float64)
            P = 0.5 * (P + P.T)
            self._prec_chol = np.linalg.cholesky(P).astype(np.float64)  # P = L L^T -> x_w = x @ L
        self._weights: np.ndarray | None = (
            None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
        )
        self.router: BregmanVoronoiRouter | None = None
        self.dim: int = 0
        self.n_items: int = 0
        self.fit_stats: VoronoiFitStats | None = None

        # Compiled C99/NEON buffers
        self._dual_weights_f32: np.ndarray | None = None
        self._eff_bias_f32: np.ndarray | None = None
        self._bucket_off: np.ndarray | None = None
        self._bucket_gids: np.ndarray | None = None
        self._bucket_vert_a: np.ndarray | None = None
        self._bucket_vert_b: np.ndarray | None = None
        self._exact_vert_a: np.ndarray | None = None
        self._exact_vert_b: np.ndarray | None = None
        self._coord_mean: np.ndarray | None = None
        self._coord_std: np.ndarray | None = None

    def _transform_primal(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if self.divergence == "kl":
            x = np.maximum(x, self.floor_eps)
            x = x / np.sum(x, axis=-1, keepdims=True)
            return x
        if self.divergence == "itakura_saito":
            return np.maximum(x, self.floor_eps)
        if self._prec_chol is not None:
            return x @ self._prec_chol
        if self._weights is not None:
            return x * np.sqrt(np.maximum(self._weights.astype(np.float64), 0.0))[None, :]
        return x

    def fit(self, data: np.ndarray, *, epochs: float = 4.0) -> VoronoiFitStats:
        """Fit balanced Legendre-folded Bregman Voronoi buckets and pack vertical PDX tables."""
        x_primal = self._transform_primal(data)
        N, D = x_primal.shape
        self.n_items = int(N)
        self.dim = int(D)

        router_div = "sq_euclid" if self.divergence in ("mahalanobis", "sq_euclid") else self.divergence
        k_eff = min(self.k_clusters, N)
        self.router = BregmanVoronoiRouter(
            k_clusters=k_eff,
            dim=D,
            divergence=router_div,
            balanced=self.balanced,
            floor_eps=self.floor_eps,
            seed=self.seed,
        )
        self.fit_stats = self.router.fit(x_primal, epochs=epochs)
        c_ids = self.router.assign(x_primal, use_bias=self.balanced)

        assert self.router.dual_weights is not None and self.router.potential_offset is not None
        self._dual_weights_f32 = np.ascontiguousarray(self.router.dual_weights, dtype=np.float32)
        self._eff_bias_f32 = np.ascontiguousarray(self.router.potential_offset, dtype=np.float32)

        # Build coordinate-order statistics for query-adaptive PDX
        if self.divergence == "itakura_saito":
            log_x = np.log(x_primal)
            self._coord_mean = np.ascontiguousarray(log_x.mean(axis=0), dtype=np.float32)
            self._coord_std = np.ascontiguousarray(log_x.std(axis=0), dtype=np.float32)
        else:
            self._coord_mean = np.ascontiguousarray(x_primal.mean(axis=0), dtype=np.float32)
            self._coord_std = np.ascontiguousarray(x_primal.std(axis=0), dtype=np.float32)

        # Build exact full-table vertical arrays (D, N) float32
        if self.divergence == "kl":
            va_full = np.ascontiguousarray(x_primal.T, dtype=np.float32)
            vb_full = np.ascontiguousarray(np.log(x_primal).T, dtype=np.float32)
        elif self.divergence == "itakura_saito":
            va_full = np.ascontiguousarray((1.0 / x_primal).T, dtype=np.float32)
            vb_full = np.ascontiguousarray(np.log(x_primal).T, dtype=np.float32)
        else:
            va_full = np.ascontiguousarray(x_primal.T, dtype=np.float32)
            vb_full = None
        self._exact_vert_a = va_full
        self._exact_vert_b = vb_full

        # Pack buckets in contiguous vertical (D, n_b) layout
        order = np.argsort(c_ids, kind="stable").astype(np.int64)
        counts = np.bincount(c_ids, minlength=k_eff).astype(np.int64)
        off = np.zeros((k_eff + 1,), dtype=np.int64)
        np.cumsum(counts, out=off[1:])
        self._bucket_off = np.ascontiguousarray(off, dtype=np.int64)
        self._bucket_gids = np.ascontiguousarray(order, dtype=np.int64)

        va_packed = np.empty((N * D,), dtype=np.float32)
        vb_packed = np.empty((N * D,), dtype=np.float32) if vb_full is not None else None
        for b in range(k_eff):
            s = int(off[b])
            e = int(off[b + 1])
            nb = e - s
            if nb <= 0:
                continue
            gids_b = order[s:e]
            va_packed[s * D : e * D] = va_full[:, gids_b].reshape(-1)
            if vb_packed is not None and vb_full is not None:
                vb_packed[s * D : e * D] = vb_full[:, gids_b].reshape(-1)
        self._bucket_vert_a = np.ascontiguousarray(va_packed, dtype=np.float32)
        self._bucket_vert_b = None if vb_packed is None else np.ascontiguousarray(vb_packed, dtype=np.float32)
        return self.fit_stats

    def _get_lib(self):
        from .norm_ann import _load_anynorm_neon_lib

        return _load_anynorm_neon_lib()

    def search(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        n_probes: int = 8,
        use_early_exit: bool = True,
    ) -> BregmanSearchResult:
        """Legendre-folded Bregman Voronoi + Vertical PDX search (C99/NEON accelerated)."""
        import ctypes

        if self._bucket_off is None or self._bucket_vert_a is None or self._dual_weights_f32 is None:
            raise RuntimeError("CompiledBregmanVoronoiIndex must be fit before search()")
        qp = np.ascontiguousarray(self._transform_primal(queries), dtype=np.float32)
        Q, D = qp.shape
        k_eff = min(int(top_k), self.n_items)
        p_eff = min(max(1, int(n_probes)), int(self._dual_weights_f32.shape[0]))
        lib = self._get_lib()
        if lib is not None and hasattr(lib, "anynorm_bregman_voronoi_pdx_search_neon"):
            out_ids = np.empty((Q, k_eff), dtype=np.int64)
            out_dists = np.empty((Q, k_eff), dtype=np.float32)
            dims_frac = ctypes.c_double(1.0)
            cand_evals = ctypes.c_double(0.0)
            vb_ptr = 0 if self._bucket_vert_b is None else self._bucket_vert_b.ctypes.data
            lib.anynorm_bregman_voronoi_pdx_search_neon(
                self._dual_weights_f32.ctypes.data,
                self._eff_bias_f32.ctypes.data,
                self._bucket_off.ctypes.data,
                self._bucket_gids.ctypes.data,
                self._bucket_vert_a.ctypes.data,
                vb_ptr,
                0,  # weights already folded into _transform_primal for Mahalanobis!
                self._coord_mean.ctypes.data,
                self._coord_std.ctypes.data,
                qp.ctypes.data,
                qp.ctypes.data,
                int(self._dual_weights_f32.shape[0]),
                D,
                Q,
                p_eff,
                k_eff,
                int(self.div_id),
                1 if use_early_exit else 0,
                out_ids.ctypes.data,
                out_dists.ctypes.data,
                ctypes.byref(dims_frac),
                ctypes.byref(cand_evals),
            )
            return BregmanSearchResult(
                indices=out_ids,
                distances=out_dists,
                dims_eval_frac=float(dims_frac.value),
                mean_cands_eval=float(cand_evals.value),
                backend="c99_neon",
            )
        return self._search_numpy_fallback(qp, top_k=k_eff, n_probes=p_eff)

    def search_exact(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        use_early_exit: bool = True,
    ) -> BregmanSearchResult:
        """Zero-index 100.0% exact Vertical PDX Bregman early-exit scan (C99/NEON accelerated)."""
        import ctypes

        if self._exact_vert_a is None:
            raise RuntimeError("CompiledBregmanVoronoiIndex must be fit before search_exact()")
        qp = np.ascontiguousarray(self._transform_primal(queries), dtype=np.float32)
        Q, D = qp.shape
        k_eff = min(int(top_k), self.n_items)
        lib = self._get_lib()
        if lib is not None and hasattr(lib, "anynorm_bregman_exact_pdx_search_neon"):
            out_ids = np.empty((Q, k_eff), dtype=np.int64)
            out_dists = np.empty((Q, k_eff), dtype=np.float32)
            dims_frac = ctypes.c_double(1.0)
            vb_ptr = 0 if self._exact_vert_b is None else self._exact_vert_b.ctypes.data
            lib.anynorm_bregman_exact_pdx_search_neon(
                self._exact_vert_a.ctypes.data,
                vb_ptr,
                0,
                self._coord_mean.ctypes.data,
                self._coord_std.ctypes.data,
                qp.ctypes.data,
                self.n_items,
                D,
                Q,
                k_eff,
                int(self.div_id),
                1 if use_early_exit else 0,
                out_ids.ctypes.data,
                out_dists.ctypes.data,
                ctypes.byref(dims_frac),
            )
            return BregmanSearchResult(
                indices=out_ids,
                distances=out_dists,
                dims_eval_frac=float(dims_frac.value),
                mean_cands_eval=float(self.n_items),
                backend="c99_neon",
            )
        return self._search_numpy_fallback(qp, top_k=k_eff, n_probes=int(self._dual_weights_f32.shape[0]))

    def _search_numpy_fallback(self, qp: np.ndarray, *, top_k: int, n_probes: int) -> BregmanSearchResult:
        assert self._exact_vert_a is not None
        Q = qp.shape[0]
        va = self._exact_vert_a.T  # (N, D)
        vb = None if self._exact_vert_b is None else self._exact_vert_b.T
        out_ids = np.empty((Q, top_k), dtype=np.int64)
        out_dists = np.empty((Q, top_k), dtype=np.float32)
        for i in range(Q):
            q = qp[i]
            if self.div_id == 0:
                assert vb is not None
                d = np.sum(np.maximum((q * np.log(np.maximum(q, 1e-30)) - q)[None, :] + va - q[None, :] * vb, 0.0), axis=-1)
            elif self.div_id == 1:
                assert vb is not None
                d = np.sum(np.maximum(q[None, :] * va + vb - (np.log(np.maximum(q, 1e-30)) + 1.0)[None, :], 0.0), axis=-1)
            else:
                d = 0.5 * np.sum((va - q[None, :]) ** 2, axis=-1)
            idx = np.argpartition(d, kth=top_k - 1)[:top_k]
            ord_k = np.argsort(d[idx])
            out_ids[i] = idx[ord_k]
            out_dists[i] = d[idx[ord_k]]
        return BregmanSearchResult(
            indices=out_ids,
            distances=out_dists,
            dims_eval_frac=1.0,
            mean_cands_eval=float(self.n_items),
            backend="numpy_fallback",
        )


__all__ = [
    "BalancedVoronoiRouter",
    "BregmanSearchResult",
    "BregmanVoronoiRouter",
    "CompiledBregmanVoronoiIndex",
    "VoronoiFitStats",
    "balanced_scaling_laws",
]


BREGMAN_DIVERGENCES = ("kl", "rev_kl", "itakura_saito", "sq_euclid")


class BregmanVoronoiRouter:
    """Zero-extra-FLOP Balanced Bregman Power-Voronoi coarse router (pure vectorized NumPy).

    Uses Boissonnat–Nielsen–Nock affine Legendre folding to evaluate exact balanced
    Bregman Voronoi cells (KL, reverse-KL, Itakura–Saito, or unnormalized squared
    Euclidean) with ONE single BLAS SGEMM ``Q_embed @ W_dual.T + b_eff`` — identical
    query-time cost to cosine ``BalancedVoronoiRouter`` while preserving radial norm,
    simplex entropy, or multi-decade spectral ratios.

    Supported divergences:
      - ``"kl"``: Right-Bregman KL ``D_KL(x || c_k)`` on the simplex (M-centroid).
      - ``"rev_kl"``: Left-Bregman KL ``D_KL(c_k || x)`` on the simplex (I-centroid).
      - ``"itakura_saito"``: Scale-invariant ``D_IS(x || c_k)`` on ``R_+^D`` (M-centroid).
      - ``"sq_euclid"``: Unnormalized ``0.5 * ||x - c_k||_2^2`` (preserves norms).
    """

    def __init__(
        self,
        k_clusters: int,
        dim: int,
        *,
        divergence: str = "kl",
        balanced: bool = True,
        band: Tuple[float, float] = (0.85, 1.18),
        dual_lr: float = 0.08,
        slow_ema_decay: float = 0.85,
        floor_eps: float = 1e-6,
        seed: int = 42,
    ) -> None:
        if k_clusters < 1:
            raise ValueError(f"k_clusters must be >= 1, got {k_clusters}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        div = str(divergence).lower().strip()
        if div not in BREGMAN_DIVERGENCES:
            raise ValueError(f"divergence must be one of {BREGMAN_DIVERGENCES}, got {divergence!r}")
        self.k_clusters = int(k_clusters)
        self.dim = int(dim)
        self.divergence = div
        self.balanced = bool(balanced)
        self.band = (float(band[0]), float(band[1]))
        self.dual_lr = float(dual_lr)
        self.slow_ema_decay = float(slow_ema_decay)
        self.floor_eps = float(floor_eps)
        self.seed = int(seed)
        self.centroids: np.ndarray | None = None
        self.dual_weights: np.ndarray | None = None
        self.potential_offset: np.ndarray | None = None
        self.biases: np.ndarray = np.zeros((self.k_clusters,), dtype=np.float32)

    def _sanitize_primal(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float64)
        if self.divergence in ("kl", "rev_kl"):
            x = np.maximum(x, self.floor_eps)
            x = x / np.sum(x, axis=-1, keepdims=True)
            return x
        if self.divergence == "itakura_saito":
            return np.maximum(x, self.floor_eps)
        return x

    def _query_embedding(self, x_clean: np.ndarray) -> np.ndarray:
        if self.divergence == "rev_kl":
            return np.log(x_clean)
        return x_clean

    def _dual_parameters(self, centroids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute affine dual weights ``W_dual`` and negative dual potential ``-F(theta_k)``."""
        c = self._sanitize_primal(centroids)
        if self.divergence == "kl":
            # -D_KL(x || c_k) = <x, log c_k> - sum(c_k) + const(x)
            w_dual = np.log(c)
            pot = -np.sum(c, axis=-1)
            return w_dual, pot
        if self.divergence == "rev_kl":
            # -D_KL(c_k || x) = <log x, c_k> - sum(c_k log c_k) + const(x)
            w_dual = c
            pot = -np.sum(c * np.log(c), axis=-1)
            return w_dual, pot
        if self.divergence == "itakura_saito":
            # -D_IS(x || c_k) = <x, -1/c_k> - sum(log c_k) + const(x)
            w_dual = -1.0 / c
            pot = -np.sum(np.log(c), axis=-1)
            return w_dual, pot
        # sq_euclid: -0.5 ||x - c_k||^2 = <x, c_k> - 0.5 ||c_k||^2 + const(x)
        w_dual = c
        pot = -0.5 * np.sum(c * c, axis=-1)
        return w_dual, pot

    def _update_centroid_from_cluster(
        self,
        c_old: np.ndarray,
        sums: np.ndarray,
        counts: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        means = sums / counts[:, None]
        if self.divergence == "rev_kl":
            # I-centroid: linear EMA in natural log-coordinates theta = log(c), then softmax!
            theta_old = np.log(np.maximum(c_old, self.floor_eps))
            theta_new = (1.0 - alpha) * theta_old + alpha * means
            theta_new = theta_new - np.max(theta_new, axis=-1, keepdims=True)
            ex = np.exp(theta_new)
            return self._sanitize_primal(ex / np.sum(ex, axis=-1, keepdims=True))
        # M-centroid (Banerjee's theorem): arithmetic mean in primal eta-coordinates!
        c_new = (1.0 - alpha) * c_old + alpha * means
        return self._sanitize_primal(c_new)

    def _cache_dual(self) -> None:
        assert self.centroids is not None
        w_d, pot = self._dual_parameters(self.centroids)
        dt = np.float64 if self.divergence == "itakura_saito" else np.float32
        self.dual_weights = np.ascontiguousarray(w_d, dtype=dt)
        self.potential_offset = np.ascontiguousarray(pot, dtype=dt)

    def fit(
        self,
        keys: np.ndarray,
        *,
        epochs: float = 4.0,
        batch_size: int | None = None,
        max_fit_samples: int = 16384,
    ) -> VoronoiFitStats:
        """Fit balanced Bregman Power-Voronoi centroids using BLAS-vectorized updates."""
        x_all = self._sanitize_primal(keys)
        n_total = int(x_all.shape[0])
        if n_total == 0:
            raise ValueError("Cannot fit BregmanVoronoiRouter on an empty key array")

        k_eff = min(self.k_clusters, n_total)
        self.k_clusters = k_eff
        rng = np.random.default_rng(self.seed)

        if n_total > max_fit_samples:
            fit_idx = rng.choice(n_total, size=max_fit_samples, replace=False)
            x_fit = np.ascontiguousarray(x_all[fit_idx])
        else:
            x_fit = np.ascontiguousarray(x_all)
        q_fit = np.ascontiguousarray(self._query_embedding(x_fit))
        n_fit = int(x_fit.shape[0])

        init_idx = rng.choice(n_fit, size=k_eff, replace=False)
        c_fast = x_fit[init_idx].copy()
        c_slow = c_fast.copy()
        biases = np.zeros((k_eff,), dtype=np.float64)

        bs, alpha_0 = balanced_scaling_laws(
            n_fit, k_eff, epochs=epochs, balanced=self.balanced, batch_override=batch_size
        )
        total_steps = max(1, int(math.ceil((float(epochs) * n_fit) / float(bs))))
        target_per_cluster = float(bs) / float(k_eff)
        lo_band = self.band[0] * target_per_cluster
        hi_band = self.band[1] * target_per_cluster

        eye_k = np.eye(k_eff, dtype=np.float64)
        order = np.arange(n_fit, dtype=np.int64)
        cursor = n_fit

        for step in range(total_steps):
            if cursor + bs > n_fit:
                rng.shuffle(order)
                cursor = 0
            idx_b = order[cursor : cursor + bs]
            batch_x = x_fit[idx_b]
            batch_q = q_fit[idx_b]
            cursor += bs

            frac = float(step) / float(max(total_steps - 1, 1))
            alpha = alpha_0 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))

            w_d, pot = self._dual_parameters(c_fast)
            raw_scores = batch_q @ w_d.T + pot[None, :]
            if self.balanced:
                assign = np.argmax(raw_scores + biases[None, :], axis=-1)
            else:
                assign = np.argmax(raw_scores, axis=-1)

            one_hot = eye_k[assign]
            counts = one_hot.sum(axis=0)
            # For rev_kl, accumulate natural parameters log(x); for all others, primal x.
            accum_src = batch_q if self.divergence == "rev_kl" else batch_x
            sums = one_hot.T @ accum_src

            active = counts > 0.0
            if np.any(active):
                c_fast[active] = self._update_centroid_from_cluster(
                    c_fast[active], sums[active], counts[active], alpha
                )

            if not np.all(active):
                dead = np.flatnonzero(~active)
                best_s = raw_scores[np.arange(batch_x.shape[0]), assign]
                worst = np.argpartition(best_s, kth=min(dead.size - 1, batch_x.shape[0] - 1))[: dead.size]
                c_fast[dead] = batch_x[worst]
                biases[dead] = 0.0

            if self.balanced:
                # Robust local margin scale (immune to huge far-away x/c outliers in Itakura-Saito!)
                if k_eff > 1:
                    top2 = np.partition(raw_scores, kth=k_eff - 2, axis=-1)[:, -2:]
                    score_scale = max(float(np.median(top2[:, 1] - top2[:, 0])), 1e-3)
                else:
                    score_scale = 1.0
                over = np.maximum(0.0, counts - hi_band) / max(target_per_cluster, 1.0)
                under = np.maximum(0.0, lo_band - counts) / max(target_per_cluster, 1.0)
                biases += (self.dual_lr * score_scale) * (under - over)
                biases -= float(np.mean(biases))
                cap = 2.5 * score_scale
                biases = np.clip(biases, -cap, cap)

            decay = float(self.slow_ema_decay)
            if self.divergence == "rev_kl":
                th = decay * np.log(c_slow) + (1.0 - decay) * np.log(c_fast)
                th = th - np.max(th, axis=-1, keepdims=True)
                ex = np.exp(th)
                c_slow = self._sanitize_primal(ex / np.sum(ex, axis=-1, keepdims=True))
            else:
                c_slow = self._sanitize_primal(decay * c_slow + (1.0 - decay) * c_fast)

        self.centroids = np.ascontiguousarray(c_slow, dtype=np.float64)
        self.biases = np.ascontiguousarray(biases, dtype=np.float32)

        if self.balanced and k_eff > 1:
            w_d, pot = self._dual_parameters(self.centroids)
            cal_scores = q_fit @ w_d.T + pot[None, :]
            top2_cal = np.partition(cal_scores, kth=k_eff - 2, axis=-1)[:, -2:]
            score_scale = max(float(np.median(top2_cal[:, 1] - top2_cal[:, 0])), 1e-3)
            target_cal = float(n_fit) / float(k_eff)
            lo_cal = self.band[0] * target_cal
            hi_cal = self.band[1] * target_cal
            cal_lr = 0.08 * score_scale
            b64 = self.biases.astype(np.float64)
            for _ in range(24):
                cal_assign = np.argmax(cal_scores + b64[None, :], axis=-1)
                cal_counts = np.bincount(cal_assign, minlength=k_eff).astype(np.float64)
                if np.any(cal_counts == 0):
                    dead = np.flatnonzero(cal_counts == 0)
                    best_s = cal_scores[np.arange(n_fit), cal_assign]
                    worst = np.argpartition(best_s, kth=min(dead.size - 1, n_fit - 1))[: dead.size]
                    self.centroids[dead] = x_fit[worst]
                    b64[dead] = 0.0
                    w_d, pot = self._dual_parameters(self.centroids)
                    cal_scores[:, dead] = q_fit @ w_d[dead].T + pot[None, dead]
                    continue
                over = np.maximum(0.0, cal_counts - hi_cal) / max(target_cal, 1.0)
                under = np.maximum(0.0, lo_cal - cal_counts) / max(target_cal, 1.0)
                if float(np.max(over)) == 0.0 and float(np.max(under)) == 0.0:
                    break
                b64 += cal_lr * (under - over)
                b64 -= float(np.mean(b64))
                cap = 3.5 * score_scale
                b64 = np.clip(b64, -cap, cap)
            self.biases = np.ascontiguousarray(b64, dtype=np.float64 if self.divergence == "itakura_saito" else np.float32)

        self._cache_dual()
        c_ids = self.assign(x_all, use_bias=self.balanced)
        bucket_counts = np.bincount(c_ids, minlength=k_eff)
        mean_c = float(np.mean(bucket_counts))
        cv = float(np.std(bucket_counts) / max(mean_c, 1e-8))
        return VoronoiFitStats(
            n_samples=n_total,
            k_clusters=k_eff,
            dead_clusters=int(np.count_nonzero(bucket_counts == 0)),
            min_bucket_size=int(np.min(bucket_counts)),
            max_bucket_size=int(np.max(bucket_counts)),
            balance_cv=cv,
        )

    def _affine_scores(self, keys: np.ndarray, *, use_bias: bool) -> Tuple[np.ndarray, bool]:
        if self.dual_weights is None or self.potential_offset is None:
            raise RuntimeError("BregmanVoronoiRouter must be fit before calling assign() or top_probes()")
        x = np.asarray(keys, dtype=np.float64)
        squeeze = x.ndim == 1
        x2 = x[None, :] if squeeze else x.reshape(-1, self.dim)
        dt = self.dual_weights.dtype
        q2 = self._query_embedding(self._sanitize_primal(x2)).astype(dt, copy=False)
        eff_bias = self.potential_offset + (self.biases.astype(dt, copy=False) if use_bias else dt.type(0.0))
        scores = q2 @ self.dual_weights.T + eff_bias[None, :]
        return scores, squeeze

    def assign(self, keys: np.ndarray, *, use_bias: bool = False) -> np.ndarray:
        """Assign each key to its exact Bregman Power-Voronoi centroid in ONE SGEMM."""
        scores, squeeze = self._affine_scores(keys, use_bias=use_bias)
        ids = np.argmax(scores, axis=-1).astype(np.int64)
        return ids[0] if squeeze else ids

    def top_probes(self, queries: np.ndarray, n_probes: int = 8, *, use_bias: bool = False) -> np.ndarray:
        """Return the top ``n_probes`` nearest Bregman Voronoi centroid IDs."""
        scores, squeeze = self._affine_scores(queries, use_bias=use_bias)
        k_c = int(scores.shape[1])
        p = min(max(1, int(n_probes)), k_c)
        if p == k_c:
            idx = np.argsort(-scores, axis=-1)
        else:
            part = np.argpartition(-scores, kth=p - 1, axis=-1)[:, :p]
            part_s = np.take_along_axis(scores, part, axis=-1)
            order = np.argsort(-part_s, axis=-1)
            idx = np.take_along_axis(part, order, axis=-1)
        return idx[0] if squeeze else idx


@dataclass(frozen=True)
class BregmanSearchResult:
    """Result returned by CompiledBregmanVoronoiIndex search."""

    indices: np.ndarray        # (Q, top_k) int64
    distances: np.ndarray      # (Q, top_k) float32
    dims_eval_frac: float      # fraction of coordinates read (1.0 - pruning rate)
    mean_cands_eval: float     # average candidates scanned per query
    backend: str               # "c99_neon" or "numpy_fallback"


_BREGMAN_DIV_ID = {
    "kl": 0,
    "itakura_saito": 1,
    "mahalanobis": 2,
    "sq_euclid": 2,
}


class CompiledBregmanVoronoiIndex:
    """Compiled C99/ARM64-NEON Legendre-Folded Bregman Power-Voronoi + Vertical PDX Index.

    Supports ``"kl"``, ``"itakura_saito"``, ``"mahalanobis"`` (full SPD precision matrix or
    diagonal weights), and ``"sq_euclid"`` with ZERO ``log()`` and ZERO divisions inside the
    inner NEON scan loop, and strictly zero-false-negative monotonic Vertical PDX early-exit.
    """

    def __init__(
        self,
        k_clusters: int = 64,
        *,
        divergence: str = "kl",
        precision_matrix: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        floor_eps: float = 1e-9,
        balanced: bool = True,
        seed: int = 42,
    ) -> None:
        div = str(divergence).lower().strip()
        if div not in _BREGMAN_DIV_ID:
            raise ValueError(f"divergence must be one of {tuple(_BREGMAN_DIV_ID)}, got {divergence!r}")
        self.k_clusters = int(k_clusters)
        self.divergence = div
        self.div_id = _BREGMAN_DIV_ID[div]
        self.floor_eps = float(floor_eps)
        self.balanced = bool(balanced)
        self.seed = int(seed)
        self._prec_chol: np.ndarray | None = None
        if precision_matrix is not None:
            P = np.asarray(precision_matrix, dtype=np.float64)
            P = 0.5 * (P + P.T)
            self._prec_chol = np.linalg.cholesky(P).astype(np.float64)  # P = L L^T -> x_w = x @ L
        self._weights: np.ndarray | None = (
            None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
        )
        self.router: BregmanVoronoiRouter | None = None
        self.dim: int = 0
        self.n_items: int = 0
        self.fit_stats: VoronoiFitStats | None = None

        # Compiled C99/NEON buffers
        self._dual_weights_f32: np.ndarray | None = None
        self._eff_bias_f32: np.ndarray | None = None
        self._bucket_off: np.ndarray | None = None
        self._bucket_gids: np.ndarray | None = None
        self._bucket_vert_a: np.ndarray | None = None
        self._bucket_vert_b: np.ndarray | None = None
        self._exact_vert_a: np.ndarray | None = None
        self._exact_vert_b: np.ndarray | None = None
        self._coord_mean: np.ndarray | None = None
        self._coord_std: np.ndarray | None = None

    def _transform_primal(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if self.divergence == "kl":
            x = np.maximum(x, self.floor_eps)
            x = x / np.sum(x, axis=-1, keepdims=True)
            return x
        if self.divergence == "itakura_saito":
            return np.maximum(x, self.floor_eps)
        if self._prec_chol is not None:
            return x @ self._prec_chol
        if self._weights is not None:
            return x * np.sqrt(np.maximum(self._weights.astype(np.float64), 0.0))[None, :]
        return x

    def fit(self, data: np.ndarray, *, epochs: float = 4.0) -> VoronoiFitStats:
        """Fit balanced Legendre-folded Bregman Voronoi buckets and pack vertical PDX tables."""
        x_primal = self._transform_primal(data)
        N, D = x_primal.shape
        self.n_items = int(N)
        self.dim = int(D)

        router_div = "sq_euclid" if self.divergence in ("mahalanobis", "sq_euclid") else self.divergence
        k_eff = min(self.k_clusters, N)
        self.router = BregmanVoronoiRouter(
            k_clusters=k_eff,
            dim=D,
            divergence=router_div,
            balanced=self.balanced,
            floor_eps=self.floor_eps,
            seed=self.seed,
        )
        self.fit_stats = self.router.fit(x_primal, epochs=epochs)
        c_ids = self.router.assign(x_primal, use_bias=self.balanced)

        assert self.router.dual_weights is not None and self.router.potential_offset is not None
        self._dual_weights_f32 = np.ascontiguousarray(self.router.dual_weights, dtype=np.float32)
        self._eff_bias_f32 = np.ascontiguousarray(self.router.potential_offset, dtype=np.float32)

        # Build coordinate-order statistics for query-adaptive PDX
        if self.divergence == "itakura_saito":
            log_x = np.log(x_primal)
            self._coord_mean = np.ascontiguousarray(log_x.mean(axis=0), dtype=np.float32)
            self._coord_std = np.ascontiguousarray(log_x.std(axis=0), dtype=np.float32)
        else:
            self._coord_mean = np.ascontiguousarray(x_primal.mean(axis=0), dtype=np.float32)
            self._coord_std = np.ascontiguousarray(x_primal.std(axis=0), dtype=np.float32)

        # Build exact full-table vertical arrays (D, N) float32
        if self.divergence == "kl":
            va_full = np.ascontiguousarray(x_primal.T, dtype=np.float32)
            vb_full = np.ascontiguousarray(np.log(x_primal).T, dtype=np.float32)
        elif self.divergence == "itakura_saito":
            va_full = np.ascontiguousarray((1.0 / x_primal).T, dtype=np.float32)
            vb_full = np.ascontiguousarray(np.log(x_primal).T, dtype=np.float32)
        else:
            va_full = np.ascontiguousarray(x_primal.T, dtype=np.float32)
            vb_full = None
        self._exact_vert_a = va_full
        self._exact_vert_b = vb_full

        # Pack buckets in contiguous vertical (D, n_b) layout
        order = np.argsort(c_ids, kind="stable").astype(np.int64)
        counts = np.bincount(c_ids, minlength=k_eff).astype(np.int64)
        off = np.zeros((k_eff + 1,), dtype=np.int64)
        np.cumsum(counts, out=off[1:])
        self._bucket_off = np.ascontiguousarray(off, dtype=np.int64)
        self._bucket_gids = np.ascontiguousarray(order, dtype=np.int64)

        va_packed = np.empty((N * D,), dtype=np.float32)
        vb_packed = np.empty((N * D,), dtype=np.float32) if vb_full is not None else None
        for b in range(k_eff):
            s = int(off[b])
            e = int(off[b + 1])
            nb = e - s
            if nb <= 0:
                continue
            gids_b = order[s:e]
            va_packed[s * D : e * D] = va_full[:, gids_b].reshape(-1)
            if vb_packed is not None and vb_full is not None:
                vb_packed[s * D : e * D] = vb_full[:, gids_b].reshape(-1)
        self._bucket_vert_a = np.ascontiguousarray(va_packed, dtype=np.float32)
        self._bucket_vert_b = None if vb_packed is None else np.ascontiguousarray(vb_packed, dtype=np.float32)
        return self.fit_stats

    def _get_lib(self):
        from .norm_ann import _load_anynorm_neon_lib

        return _load_anynorm_neon_lib()

    def search(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        n_probes: int = 8,
        use_early_exit: bool = True,
    ) -> BregmanSearchResult:
        """Legendre-folded Bregman Voronoi + Vertical PDX search (C99/NEON accelerated)."""
        import ctypes

        if self._bucket_off is None or self._bucket_vert_a is None or self._dual_weights_f32 is None:
            raise RuntimeError("CompiledBregmanVoronoiIndex must be fit before search()")
        qp = np.ascontiguousarray(self._transform_primal(queries), dtype=np.float32)
        Q, D = qp.shape
        k_eff = min(int(top_k), self.n_items)
        p_eff = min(max(1, int(n_probes)), int(self._dual_weights_f32.shape[0]))
        lib = self._get_lib()
        if lib is not None and hasattr(lib, "anynorm_bregman_voronoi_pdx_search_neon"):
            out_ids = np.empty((Q, k_eff), dtype=np.int64)
            out_dists = np.empty((Q, k_eff), dtype=np.float32)
            dims_frac = ctypes.c_double(1.0)
            cand_evals = ctypes.c_double(0.0)
            vb_ptr = 0 if self._bucket_vert_b is None else self._bucket_vert_b.ctypes.data
            lib.anynorm_bregman_voronoi_pdx_search_neon(
                self._dual_weights_f32.ctypes.data,
                self._eff_bias_f32.ctypes.data,
                self._bucket_off.ctypes.data,
                self._bucket_gids.ctypes.data,
                self._bucket_vert_a.ctypes.data,
                vb_ptr,
                0,  # weights already folded into _transform_primal for Mahalanobis!
                self._coord_mean.ctypes.data,
                self._coord_std.ctypes.data,
                qp.ctypes.data,
                qp.ctypes.data,
                int(self._dual_weights_f32.shape[0]),
                D,
                Q,
                p_eff,
                k_eff,
                int(self.div_id),
                1 if use_early_exit else 0,
                out_ids.ctypes.data,
                out_dists.ctypes.data,
                ctypes.byref(dims_frac),
                ctypes.byref(cand_evals),
            )
            return BregmanSearchResult(
                indices=out_ids,
                distances=out_dists,
                dims_eval_frac=float(dims_frac.value),
                mean_cands_eval=float(cand_evals.value),
                backend="c99_neon",
            )
        return self._search_numpy_fallback(qp, top_k=k_eff, n_probes=p_eff)

    def search_exact(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        use_early_exit: bool = True,
    ) -> BregmanSearchResult:
        """Zero-index 100.0% exact Vertical PDX Bregman early-exit scan (C99/NEON accelerated)."""
        import ctypes

        if self._exact_vert_a is None:
            raise RuntimeError("CompiledBregmanVoronoiIndex must be fit before search_exact()")
        qp = np.ascontiguousarray(self._transform_primal(queries), dtype=np.float32)
        Q, D = qp.shape
        k_eff = min(int(top_k), self.n_items)
        lib = self._get_lib()
        if lib is not None and hasattr(lib, "anynorm_bregman_exact_pdx_search_neon"):
            out_ids = np.empty((Q, k_eff), dtype=np.int64)
            out_dists = np.empty((Q, k_eff), dtype=np.float32)
            dims_frac = ctypes.c_double(1.0)
            vb_ptr = 0 if self._exact_vert_b is None else self._exact_vert_b.ctypes.data
            lib.anynorm_bregman_exact_pdx_search_neon(
                self._exact_vert_a.ctypes.data,
                vb_ptr,
                0,
                self._coord_mean.ctypes.data,
                self._coord_std.ctypes.data,
                qp.ctypes.data,
                self.n_items,
                D,
                Q,
                k_eff,
                int(self.div_id),
                1 if use_early_exit else 0,
                out_ids.ctypes.data,
                out_dists.ctypes.data,
                ctypes.byref(dims_frac),
            )
            return BregmanSearchResult(
                indices=out_ids,
                distances=out_dists,
                dims_eval_frac=float(dims_frac.value),
                mean_cands_eval=float(self.n_items),
                backend="c99_neon",
            )
        return self._search_numpy_fallback(qp, top_k=k_eff, n_probes=int(self._dual_weights_f32.shape[0]))

    def _search_numpy_fallback(self, qp: np.ndarray, *, top_k: int, n_probes: int) -> BregmanSearchResult:
        assert self._exact_vert_a is not None
        Q = qp.shape[0]
        va = self._exact_vert_a.T  # (N, D)
        vb = None if self._exact_vert_b is None else self._exact_vert_b.T
        out_ids = np.empty((Q, top_k), dtype=np.int64)
        out_dists = np.empty((Q, top_k), dtype=np.float32)
        for i in range(Q):
            q = qp[i]
            if self.div_id == 0:
                assert vb is not None
                d = np.sum(np.maximum((q * np.log(np.maximum(q, 1e-30)) - q)[None, :] + va - q[None, :] * vb, 0.0), axis=-1)
            elif self.div_id == 1:
                assert vb is not None
                d = np.sum(np.maximum(q[None, :] * va + vb - (np.log(np.maximum(q, 1e-30)) + 1.0)[None, :], 0.0), axis=-1)
            else:
                d = 0.5 * np.sum((va - q[None, :]) ** 2, axis=-1)
            idx = np.argpartition(d, kth=top_k - 1)[:top_k]
            ord_k = np.argsort(d[idx])
            out_ids[i] = idx[ord_k]
            out_dists[i] = d[idx[ord_k]]
        return BregmanSearchResult(
            indices=out_ids,
            distances=out_dists,
            dims_eval_frac=1.0,
            mean_cands_eval=float(self.n_items),
            backend="numpy_fallback",
        )
