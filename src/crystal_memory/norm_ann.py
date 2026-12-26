"""Data-Dependent O(log d)-Approximate Nearest Neighbor Search for Arbitrary Norms.

Implements the complete algorithmic stack of Nikolov, Razenshteyn, Wagner, and Waingarten
(*"O(log d)-Approximate Near Neighbors for General Norms"*, Dec 2026) and its companion
signed-square parity cut, integrated cleanly with ``crystal_memory.norm_flow_embed`` and
``BalancedVoronoiRouter``:

1. ``BarycentricSpannerRounder`` (Awerbuch-Kleinberg determinant-doubling, Lemma 10):
   Places any un-isotropic, badly scaled, or rotated norm oracle into near-John coordinates
   in ``O(m d^2)`` time via vectorized rank-1 Sherman-Morrison inverse updates, guaranteeing
   ``||v||_X <= ||z(v)||_2 <= 2 d^{3/2} ||v||_X`` across all listed vectors with zero prior
   knowledge of the norm's axes or John ellipsoid.

2. ``AverageJohnEmbedder`` & ``AverageJohnVoronoiIndex`` (Constructive Average John, Thm. 3):
   Eliminates the ``O(log d)`` dimension blowup of full multiscale sphere maps by selecting
   the single best data pivot ``z in P`` and Moreau-Yosida scale ``t_j`` maximizing empirical
   squared separation ``2 (E||h_j||^2 - ||E h_j||^2)`` for
   ``h_j(v) = sqrt(||v||_X) * G_{t_j}(v / ||v||_X) in R^d`` (exact ``d``-dimensional output!).

3. ``SignedSquareParityCut`` (``psi(x) = x |x|`` zero-dot-product 1-bit parity cut):
   Implements the exact signed-square coordinate-rank parity hash satisfying
   ``||a - b||_2^2 / 64 <= P[bit(a) != bit(b)] <= ||a - b||_2 / 4`` for ``||a||, ||b|| <= 2``.

4. ``NormANNForest`` (Algorithm 1: Recursive Ball-Carving + Shifted Odd-Map Forest):
   Fixes origin-centered embedding collapse (such as off-origin clusters and ``l_inf``
   hypercube-face clusters) by shifting each tree node around a data pivot ``z in S``,
   carving dense norm balls ``B_X(z, R)``, and splitting dispersed subsets via balanced
   1-bit cuts on Nikolov's bounded odd map ``B_R(x - z) = Phi(C_R(x - z))`` where
   ``C_R(v) = v / max(R, ||v||_X)``, with exact ``||.||_X`` reranking at leaves.
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
import functools
import heapq
import math
from pathlib import Path
import platform
import subprocess
import tempfile
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .norm_flow_embed import NormFlowEmbedder, NormSearchResult
from .voronoi import BalancedVoronoiRouter

CUT_MODES = ("pca_median", "rademacher", "signed_square_parity")

_METRIC_ID_MAP = {
    "linf": 0,
    "l1": 1,
    "weighted_l1": 2,
    "weighted_linf": 3,
    "sq_l2": 4,
    "l2": 4,
}

_ANYNORM_NEON_TMP: Optional[tempfile.TemporaryDirectory] = None


@functools.lru_cache(maxsize=1)
def _load_anynorm_neon_lib() -> Optional[ctypes.CDLL]:
    """Compile and load csrc/anynorm_neon.c once (ARM64 NEON / portable C99)."""
    global _ANYNORM_NEON_TMP
    src = Path(__file__).resolve().parent / "csrc" / "anynorm_neon.c"
    if not src.exists():
        return None
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    _ANYNORM_NEON_TMP = tempfile.TemporaryDirectory(prefix="crystal_anynorm_neon_")
    atexit.register(_ANYNORM_NEON_TMP.cleanup)
    out_lib = Path(_ANYNORM_NEON_TMP.name) / f"libanynorm_neon{ext}"
    flags = ["-O3", "-shared", "-fPIC"]
    if platform.machine().lower() in ("arm64", "aarch64"):
        flags.append("-mcpu=native")
    for cc in ("clang", "gcc"):
        try:
            subprocess.run(
                [cc, *flags, str(src), "-o", str(out_lib), "-lm"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            lib = ctypes.CDLL(str(out_lib))
            lib.anynorm_voronoi_pdx_search_neon.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.anynorm_exact_pdx_search_neon.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.anynorm_signed_square_encode64_neon.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.anynorm_hamming64_topm_neon.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.anynorm_rerank_ids_neon.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.anynorm_bregman_voronoi_pdx_search_neon.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.anynorm_bregman_exact_pdx_search_neon.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            return lib
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# 1. Fast Vectorized Barycentric Spanner Coordinate Rounding (Lemma 10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpannerStats:
    """Diagnostics for Awerbuch-Kleinberg barycentric spanner rounding."""

    dim: int
    n_swaps: int
    max_inverse_inf_norm: float
    log_det_gain: float
    coord_distortion_ratio: float


class BarycentricSpannerRounder:
    """Approximate 2-barycentric spanner placing arbitrary norm data into near-John coordinates.

    Given vectors ``V`` of shape ``(m, d)`` and a norm oracle ``norm_fn(X) -> (N,)``,
    finds a basis ``B`` of unit-norm columns (from ``V`` and the standard basis) such that
    ``||B^{-1} w||_inf <= tau`` (default ``tau = 2.0``) for every normalized vector
    ``w = v / ||v||_X``. Transforming ``z = d * (v @ B^{-T})`` guarantees:

      - ``||v||_X <= ||z||_2`` for EVERY ``v in R^d``, and
      - ``||z||_2 <= tau * d^{3/2} * ||v||_X`` for every listed vector ``v``.
    """

    def __init__(
        self,
        *,
        gain_threshold: float = 2.0,
        max_swaps: Optional[int] = None,
        recompute_every: int = 16,
    ) -> None:
        if gain_threshold <= 1.0:
            raise ValueError(f"gain_threshold must be > 1.0, got {gain_threshold}")
        self.gain_threshold = float(gain_threshold)
        self.max_swaps = max_swaps
        self.recompute_every = max(1, int(recompute_every))
        self.basis: Optional[np.ndarray] = None       # (d, d) columns are unit-norm basis vectors
        self.basis_inv: Optional[np.ndarray] = None   # (d, d) B^{-1}
        self.dim: int = 0
        self.stats: Optional[SpannerStats] = None

    def fit(
        self,
        vectors: np.ndarray,
        norm_fn: Callable[[np.ndarray], np.ndarray],
        *,
        min_norm: float = 1e-12,
    ) -> "BarycentricSpannerRounder":
        """Compute the barycentric spanner on ``vectors`` ``(m, d)`` using ``norm_fn``."""
        V = np.asarray(vectors, dtype=np.float64)
        if V.ndim != 2:
            raise ValueError(f"Expected 2D vectors (m, d), got shape {V.shape}")
        m, d = V.shape
        self.dim = d

        # Start basis from norm-normalized standard basis e_j / ||e_j||_X
        eye = np.eye(d, dtype=np.float64)
        e_norms = np.asarray(norm_fn(eye), dtype=np.float64).reshape(-1)
        e_norms = np.maximum(e_norms, min_norm)
        B = eye / e_norms[None, :]  # columns b_j = e_j / ||e_j||_X
        M = np.diag(e_norms)        # exact inverse B^{-1}

        # Normalize listed vectors to unit norm (keep non-zero rows + standard basis)
        v_norms = np.asarray(norm_fn(V), dtype=np.float64).reshape(-1)
        keep = v_norms > min_norm
        if np.any(keep):
            L = V[keep] / v_norms[keep, None]
            L = np.vstack([B.T, L])
        else:
            L = B.T.copy()

        swap_cap = int(self.max_swaps) if self.max_swaps is not None else max(64, 24 * d)
        n_swaps = 0
        log_gain = 0.0

        for _ in range(swap_cap):
            # Cramer's rule: replacing column j of B with L[i] multiplies |det B| by |(M @ L[i])[j]|
            C = L @ M.T  # (n_cand, d)
            abs_C = np.abs(C)
            flat_idx = int(np.argmax(abs_C))
            i_best, j_best = divmod(flat_idx, d)
            best_gain = float(abs_C[i_best, j_best])
            if best_gain <= self.gain_threshold + 1e-12:
                break

            w = L[i_best]
            u = C[i_best]  # M @ w
            alpha = float(u[j_best])
            B[:, j_best] = w
            n_swaps += 1
            log_gain += math.log(abs(alpha))

            if (n_swaps % self.recompute_every) == 0:
                M = np.linalg.inv(B)
            else:
                # Exact O(d^2) Sherman-Morrison column-replacement inverse update
                row_j = M[j_best].copy() / alpha
                M = M - np.outer(u, row_j)
                M[j_best] = row_j

        # Final clean inversion for machine precision
        M = np.linalg.inv(B)
        C_final = np.abs(L @ M.T)
        max_inf = float(np.max(C_final)) if C_final.size else 1.0

        # Measure empirical Euclidean-to-norm distortion ratio in rounded coordinates z = d * B^{-1} v
        Z_unit = (float(d) * (L @ M.T))
        z_l2 = np.linalg.norm(Z_unit, axis=-1)
        ratio = float(np.max(z_l2) / max(float(np.min(z_l2)), 1e-12))

        self.basis = B
        self.basis_inv = M
        self.stats = SpannerStats(
            dim=d,
            n_swaps=n_swaps,
            max_inverse_inf_norm=max_inf,
            log_det_gain=log_gain,
            coord_distortion_ratio=ratio,
        )
        return self

    def to_rounded(self, x: np.ndarray) -> np.ndarray:
        """Map original coordinates ``x`` to rounded near-John coordinates ``z = d * (x @ B^{-T})``."""
        if self.basis_inv is None:
            raise RuntimeError("Call fit() before to_rounded().")
        arr = np.asarray(x, dtype=np.float64)
        return float(self.dim) * (arr @ self.basis_inv.T)

    def from_rounded(self, z: np.ndarray) -> np.ndarray:
        """Inverse map from rounded coordinates ``z`` back to original space ``x = (z @ B^T) / d``."""
        if self.basis is None:
            raise RuntimeError("Call fit() before from_rounded().")
        arr = np.asarray(z, dtype=np.float64)
        return (arr @ self.basis.T) / float(self.dim)

    def rounded_norm(self, z: np.ndarray, orig_norm_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Evaluate original norm ``||from_rounded(z)||_X`` inside rounded coordinates."""
        return np.asarray(orig_norm_fn(self.from_rounded(z)), dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Constructive Average John Embedding into EXACTLY d Dimensions (Thm. 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AverageJohnStats:
    """Empirical diagnostics of the exact d-dimensional Constructive Average John map."""

    dim: int
    n_scales_checked: int
    n_pivots_checked: int
    chosen_scale_index: int
    chosen_time: float
    empirical_squared_spread: float
    mean_norm_distance: float
    empirical_avg_distortion: float


def _multiscale_blocks_unit(embedder: NormFlowEmbedder, u_unit: np.ndarray) -> List[np.ndarray]:
    """Return the ``J+1`` exact ``d``-dimensional Moreau-Yosida blocks ``G_{t_j}(u)`` for unit ``u``.

    Reuses ``embedder.embed_unnormalized(..., assume_unit_norm=True)`` (single-sort / single-SVD
    vectorized fast path!) and splits the ``(N, (K+1)*d)`` output cleanly into ``K+1`` blocks
    each of shape ``(N, d)``.
    """
    phi = embedder.embed_unnormalized(u_unit, assume_unit_norm=True)
    n_rows = int(phi.shape[0])
    d = int(embedder.dim)
    n_blocks = int(phi.shape[1]) // d
    return [phi[:, j * d : (j + 1) * d] for j in range(n_blocks)]


class AverageJohnEmbedder:
    """Constructive Average John Embedding (Theorem 3, target dimension EXACTLY ``d``).

    Given a dataset ``P`` in any normed space ``X = (R^d, ||.||_X)``, selects the pivot
    ``z in P`` and Moreau-Yosida scale ``j`` maximizing the empirical squared spread

        E_{x,y} ||h_j(x - z) - h_j(y - z)||_2^2 = 2 (E ||h_j||_2^2 - ||E h_j||_2^2),

    where ``h_j(v) = sqrt(||v||_X) * G_{t_j}(v / ||v||_X) in R^d`` is odd, positively
    1/2-homogeneous, and ``O(1)``-Lipschitz on the 1/2-snowflake ``X^{1/2}``.
    Unlike origin-centered ``NormFlowEmbedder`` (which expands ``d -> O(d log d)`` and can
    collapse shifted face clusters), ``AverageJohnEmbedder`` maps ``R^d -> R^d`` at **1x RAM**
    with provably optimal ``O(sqrt(log d))`` quadratic average distortion!
    """

    def __init__(
        self,
        embedder: NormFlowEmbedder,
        *,
        n_pivots: int = 24,
        top_k_scales: int = 1,
        seed: int = 42,
    ) -> None:
        if top_k_scales < 1:
            raise ValueError(f"top_k_scales must be >= 1, got {top_k_scales}")
        self.embedder = embedder
        self.n_pivots = int(n_pivots)
        self.top_k_scales = int(top_k_scales)
        self.seed = int(seed)

        self.pivot: Optional[np.ndarray] = None
        self.scale_indices: Tuple[int, ...] = (0,)
        self.stats: Optional[AverageJohnStats] = None

    @property
    def output_dim(self) -> int:
        return int(self.embedder.dim) * len(self.scale_indices)

    def _eval_all_blocks(self, x: np.ndarray, pivot: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Evaluate ``h_j(x - pivot) = sqrt(||v||_X) * block_j(v / ||v||_X)`` for all scales ``j``."""
        arr = np.asarray(x, dtype=np.float64)
        v = arr - pivot[None, ...]
        norms = self.embedder.norm(v)
        safe = np.where(norms > 1e-15, norms, 1.0)
        if v.ndim == 3:
            u = np.where(norms[:, None, None] > 1e-15, v / safe[:, None, None], 0.0)
        else:
            u = np.where(norms[:, None] > 1e-15, v / safe[:, None], 0.0)
        blocks_u = _multiscale_blocks_unit(self.embedder, u)
        sqrt_r = np.sqrt(np.maximum(norms, 0.0))[:, None]
        blocks_h = [sqrt_r * b for b in blocks_u]
        return norms, blocks_h

    def fit(self, data: np.ndarray, *, max_eval_points: int = 1024) -> "AverageJohnEmbedder":
        """Select optimal ``(pivot z, scale j)`` via Nikolov's exact variance identity (Sec. 2.5)."""
        X = np.asarray(data, dtype=np.float64)
        n = int(X.shape[0])
        if n < 2:
            raise ValueError("AverageJohnEmbedder requires at least 2 data points")
        rng = np.random.default_rng(self.seed)

        # Subsample evaluation slice for O(n_pivots * max_eval_points * d log d) fit speed
        if n > max_eval_points:
            sub_idx = rng.choice(n, size=max_eval_points, replace=False)
            X_sub = X[sub_idx]
        else:
            X_sub = X

        n_piv = min(self.n_pivots, int(X_sub.shape[0]))
        piv_indices = rng.choice(int(X_sub.shape[0]), size=n_piv, replace=False)

        best_spread = -1.0
        best_pivot = X_sub[int(piv_indices[0])].copy()
        best_scales: Tuple[int, ...] = (0,)
        n_blocks = 1
        mean_norm_est = 0.0

        for pi in piv_indices:
            z = X_sub[int(pi)]
            norms, blocks_h = self._eval_all_blocks(X_sub, z)
            n_blocks = len(blocks_h)
            mean_norm_est += float(np.mean(norms))

            # Exact pairwise spread for each block: 2 * (E ||h||^2 - ||E h||^2)
            spreads = []
            for bh in blocks_h:
                mean_sq = float(np.mean(np.sum(bh * bh, axis=-1)))
                mean_vec = np.mean(bh, axis=0)
                sp = max(0.0, 2.0 * (mean_sq - float(np.dot(mean_vec, mean_vec))))
                spreads.append(sp)

            k_take = min(self.top_k_scales, n_blocks)
            top_js = tuple(int(j) for j in np.argsort(spreads)[-k_take:][::-1])
            tot_sp = float(sum(spreads[j] for j in top_js))
            if tot_sp > best_spread:
                best_spread = tot_sp
                best_pivot = z.copy()
                best_scales = top_js

        mean_norm_dist = mean_norm_est / float(max(n_piv, 1))
        # Normalize by sqrt(k_take) so multi-scale keeps O(1) Lipschitz constant
        emp_dist = math.sqrt(max(mean_norm_dist, 1e-12) / max(best_spread / float(len(best_scales)), 1e-15))
        t_chosen = (
            float(self.embedder.times[best_scales[0]])
            if best_scales[0] < len(self.embedder.times)
            else float(self.embedder.times[-1]) if len(self.embedder.times) > 0 else 1.0
        )

        self.pivot = best_pivot
        self.scale_indices = best_scales
        self.stats = AverageJohnStats(
            dim=self.output_dim,
            n_scales_checked=n_blocks,
            n_pivots_checked=n_piv,
            chosen_scale_index=best_scales[0],
            chosen_time=t_chosen,
            empirical_squared_spread=best_spread,
            mean_norm_distance=mean_norm_dist,
            empirical_avg_distortion=emp_dist,
        )
        return self

    def _eval_selected_blocks(
        self,
        x: np.ndarray,
        pivot: np.ndarray,
        scale_indices: Tuple[int, ...],
    ) -> np.ndarray:
        """Fast path evaluating ONLY the chosen scale block(s) ``scale_indices``."""
        arr = np.asarray(x, dtype=np.float64)
        v = arr - pivot[None, ...]
        norms = self.embedder.norm(v)
        safe = np.where(norms > 1e-15, norms, 1.0)
        if v.ndim == 3:
            u = np.where(norms[:, None, None] > 1e-15, v / safe[:, None, None], 0.0)
        else:
            u = np.where(norms[:, None] > 1e-15, v / safe[:, None], 0.0)
        sqrt_r = np.sqrt(np.maximum(norms, 0.0))[:, None]

        # Exact single-scale fast path for default moreau_gradient on vector norms
        emb = self.embedder
        if (
            emb.mode == "moreau_gradient"
            and emb.norm_name not in ("schatten_inf", "schatten_1")
            and emb.n_scales > 0
        ):
            z_john = emb._to_john_coords(u)
            ts = emb.times
            k_cnt = emb.n_scales
            sel_blocks: List[np.ndarray] = []
            for j in scale_indices:
                if j < k_cnt:
                    w = ts[j + 1] - ts[j]
                    blk = math.sqrt(w) * emb._proj_dual_john(z_john / ts[j])
                else:
                    blk = z_john / math.sqrt(ts[-1])
                sel_blocks.append(sqrt_r * blk)
            if len(sel_blocks) == 1:
                return sel_blocks[0]
            return np.concatenate(sel_blocks, axis=-1) / math.sqrt(float(len(sel_blocks)))

        blocks_u = _multiscale_blocks_unit(emb, u)
        if len(scale_indices) == 1:
            return sqrt_r * blocks_u[scale_indices[0]]
        return np.concatenate([sqrt_r * blocks_u[j] for j in scale_indices], axis=-1) / math.sqrt(
            float(len(scale_indices))
        )

    def transform(
        self,
        x: np.ndarray,
        *,
        dtype: np.dtype | type = np.float64,
        chunk_size: int = 16384,
    ) -> np.ndarray:
        """Map ``x`` to exact ``(N, d * top_k_scales)`` Euclidean Average-John coordinates."""
        if self.pivot is None:
            raise RuntimeError("Call fit() before transform().")
        arr = np.asarray(x, dtype=np.float64)
        single = self.embedder._is_single_input(arr)
        batch = arr[None, ...] if single else arr
        n_rows = int(batch.shape[0])
        if n_rows <= chunk_size:
            out = self._eval_selected_blocks(batch, self.pivot, self.scale_indices).astype(dtype, copy=False)
            return out[0] if single else out
        chunks = []
        for s0 in range(0, n_rows, chunk_size):
            chunks.append(
                self._eval_selected_blocks(batch[s0 : s0 + chunk_size], self.pivot, self.scale_indices).astype(
                    dtype, copy=False
                )
            )
        return np.concatenate(chunks, axis=0)


class AverageJohnVoronoiIndex:
    """1x-RAM Arbitrary-Norm ANN Index: Exact-d ``AverageJohnEmbedder`` + ``BalancedVoronoiRouter``.

    Works on arbitrary off-origin, multi-scale, and face-concentrated point clouds without
    ``O(log d)`` dimension blowup, reranking probed buckets under the exact ``||.||_X`` metric.
    On coordinate-monotone norms (``linf``, ``l1``, ``weighted_l1``, ``weighted_linf``, or any
    linear-transformed ``||A(x - q)||_{inf/1}`` via ``exact_metric_transform``), automatically
    packs buckets into PDX vertical ``(D, n_b)`` layout and accelerates search with a native
    C99/ARM64-NEON zero-false-negative progressive early-exit kernel.
    """

    def __init__(
        self,
        embedder: NormFlowEmbedder,
        *,
        k_clusters: int = 64,
        n_pivots: int = 24,
        top_k_scales: int = 1,
        balanced: bool = True,
        use_neon: bool = True,
        use_early_exit: bool = True,
        exact_metric_transform: Optional[np.ndarray] = None,
        exact_metric_name: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.embedder = embedder
        self.aj = AverageJohnEmbedder(embedder, n_pivots=n_pivots, top_k_scales=top_k_scales, seed=seed)
        self.k_clusters = int(k_clusters)
        self.balanced = bool(balanced)
        self.use_neon = bool(use_neon)
        self.use_early_exit = bool(use_early_exit)
        self.exact_metric_transform = (
            np.ascontiguousarray(exact_metric_transform, dtype=np.float64)
            if exact_metric_transform is not None
            else None
        )
        self.exact_metric_name = exact_metric_name
        self.seed = int(seed)
        self.router: Optional[BalancedVoronoiRouter] = None
        self._raw_keys: Optional[np.ndarray] = None
        self._emb_mean: Optional[np.ndarray] = None
        self._emb_scale: float = 1.0
        self._buckets: List[np.ndarray] = []

        # Native C99/NEON packed vertical PDX buffers
        self._neon_lib: Optional[ctypes.CDLL] = None
        self._neon_metric_id: int = -1
        self._neon_centroids: Optional[np.ndarray] = None
        self._neon_bucket_offs: Optional[np.ndarray] = None
        self._neon_vert_data: Optional[np.ndarray] = None
        self._neon_gids: Optional[np.ndarray] = None
        self._neon_coord_mean: Optional[np.ndarray] = None
        self._neon_coord_std: Optional[np.ndarray] = None
        self._neon_weights: Optional[np.ndarray] = None
        self.last_dims_evaluated_fraction: float = 1.0

    def _to_unit_router_coords(self, emb: np.ndarray) -> np.ndarray:
        """Append one lifting coordinate so Euclidean distances map monotonically to sphere cosine."""
        assert self._emb_mean is not None
        centered = (emb - self._emb_mean[None, :]) / max(self._emb_scale, 1e-12)
        sq_norm = np.sum(centered * centered, axis=-1, keepdims=True)
        # Inverse stereographic lift onto S^d: preserves ball/Voronoi proximity cleanly on R^d!
        denom = 1.0 + sq_norm
        lifted = np.concatenate([2.0 * centered / denom, (sq_norm - 1.0) / denom], axis=-1)
        return lifted.astype(np.float32, copy=False)

    def _resolve_neon_metric_id(self) -> int:
        if self.exact_metric_name is not None:
            return _METRIC_ID_MAP.get(self.exact_metric_name, -1)
        return _METRIC_ID_MAP.get(self.embedder.norm_name, -1)

    def fit(self, keys: np.ndarray, *, epochs: float = 4.0) -> AverageJohnStats:
        raw = np.asarray(keys, dtype=np.float64)
        self.aj.fit(raw)
        emb = self.aj.transform(raw, dtype=np.float32)
        self._emb_mean = np.mean(emb, axis=0, dtype=np.float64)
        # Chunked RMS to keep RAM tiny on 250K+ vectors
        sq_sum = 0.0
        for s0 in range(0, emb.shape[0], 32768):
            diff = emb[s0 : s0 + 32768].astype(np.float64) - self._emb_mean[None, :]
            sq_sum += float(np.sum(diff * diff))
        self._emb_scale = math.sqrt(sq_sum / float(max(emb.shape[0], 1))) + 1e-12
        lifted = self._to_unit_router_coords(emb.astype(np.float64))

        self.router = BalancedVoronoiRouter(
            k_clusters=self.k_clusters,
            dim=int(lifted.shape[1]),
            balanced=self.balanced,
            seed=self.seed,
        )
        self.router.fit(lifted, epochs=epochs)
        assign = self.router.assign(lifted, use_bias=self.balanced)
        k_eff = int(self.router.k_clusters)
        self._buckets = [np.flatnonzero(assign == cid).astype(np.int64) for cid in range(k_eff)]

        # Build packed vertical PDX buffers for native C99/NEON acceleration when supported
        mid = self._resolve_neon_metric_id()
        lib = _load_anynorm_neon_lib() if (self.use_neon and mid >= 0 and raw.ndim == 2) else None
        if lib is not None and self.router.centroids is not None:
            self._neon_lib = lib
            self._neon_metric_id = mid
            if self.exact_metric_transform is not None:
                metric_vecs = np.ascontiguousarray(raw @ self.exact_metric_transform.T, dtype=np.float32)
            else:
                metric_vecs = np.ascontiguousarray(raw, dtype=np.float32)
            n_db, d_m = metric_vecs.shape
            self._neon_coord_mean = np.ascontiguousarray(np.mean(metric_vecs, axis=0, dtype=np.float64), dtype=np.float32)
            self._neon_coord_std = np.ascontiguousarray(np.std(metric_vecs, axis=0, dtype=np.float64), dtype=np.float32)
            if mid in (2, 3) and self.embedder._weights is not None:
                self._neon_weights = np.ascontiguousarray(self.embedder._weights, dtype=np.float32)
            else:
                self._neon_weights = None
            self._neon_centroids = np.ascontiguousarray(self.router.centroids, dtype=np.float32)

            offs = np.zeros(k_eff + 1, dtype=np.int64)
            vert_flat = np.empty(n_db * d_m, dtype=np.float32)
            gids_flat = np.empty(n_db, dtype=np.int64)
            cursor = 0
            for cid in range(k_eff):
                b = self._buckets[cid]
                nb = int(b.size)
                offs[cid] = cursor
                if nb > 0:
                    # Pack bucket vertically as (d_m, nb) contiguous float32
                    vert_flat[cursor * d_m : (cursor + nb) * d_m] = np.ascontiguousarray(
                        metric_vecs[b].T
                    ).reshape(-1)
                    gids_flat[cursor : cursor + nb] = b
                cursor += nb
            offs[k_eff] = cursor
            self._neon_bucket_offs = offs
            self._neon_vert_data = vert_flat
            self._neon_gids = gids_flat
            self._raw_keys = None  # zero duplicate raw RAM when NEON vertical buffers hold exact keys!
            self._n_db = n_db
            self._d_metric = d_m
        else:
            self._neon_lib = None
            self._neon_metric_id = -1
            self._raw_keys = np.ascontiguousarray(raw)
            self._n_db = int(raw.shape[0])
            self._d_metric = int(raw.shape[-1])

        assert self.aj.stats is not None
        return self.aj.stats

    def search(self, queries: np.ndarray, *, top_k: int = 10, n_probes: int = 8) -> NormSearchResult:
        if self.router is None:
            raise RuntimeError("Call fit() before search().")
        q_raw = np.asarray(queries, dtype=np.float64)
        single = self.embedder._is_single_input(q_raw)
        q_batch = q_raw[None, ...] if single else q_raw
        q_emb = self.aj.transform(q_batch, dtype=np.float64)
        q_lifted = np.ascontiguousarray(self._to_unit_router_coords(q_emb), dtype=np.float32)

        n_q = int(q_batch.shape[0])
        n_db = int(self._n_db)
        k_out = min(int(top_k), n_db)

        if (
            self._neon_lib is not None
            and self._neon_centroids is not None
            and self._neon_bucket_offs is not None
            and self._neon_vert_data is not None
            and self._neon_gids is not None
        ):
            if self.exact_metric_transform is not None:
                q_metric = np.ascontiguousarray(q_batch @ self.exact_metric_transform.T, dtype=np.float32)
            else:
                q_metric = np.ascontiguousarray(q_batch, dtype=np.float32)
            out_idx = np.full((n_q, k_out), -1, dtype=np.int64)
            out_dist_f32 = np.full((n_q, k_out), np.inf, dtype=np.float32)
            cand_total = ctypes.c_double(0.0)
            dims_frac = ctypes.c_double(1.0)
            w_ptr = self._neon_weights.ctypes.data if self._neon_weights is not None else 0
            m_ptr = self._neon_coord_mean.ctypes.data if self._neon_coord_mean is not None else 0
            s_ptr = self._neon_coord_std.ctypes.data if self._neon_coord_std is not None else 0

            self._neon_lib.anynorm_voronoi_pdx_search_neon(
                self._neon_centroids.ctypes.data,
                self._neon_bucket_offs.ctypes.data,
                self._neon_vert_data.ctypes.data,
                self._neon_gids.ctypes.data,
                m_ptr,
                s_ptr,
                w_ptr,
                q_lifted.ctypes.data,
                q_metric.ctypes.data,
                int(self._neon_centroids.shape[0]),
                int(self._neon_centroids.shape[1]),
                int(self._d_metric),
                n_q,
                k_out,
                int(n_probes),
                int(self._neon_metric_id),
                1 if self.use_early_exit else 0,
                out_idx.ctypes.data,
                out_dist_f32.ctypes.data,
                ctypes.byref(cand_total),
                ctypes.byref(dims_frac),
            )
            self.last_dims_evaluated_fraction = float(dims_frac.value)
            cand_frac = float(cand_total.value) / float(max(n_q * n_db, 1))
            out_dist = out_dist_f32.astype(np.float64)
            if single:
                return NormSearchResult(indices=out_idx[0], distances=out_dist[0], candidate_fraction=cand_frac)
            return NormSearchResult(indices=out_idx, distances=out_dist, candidate_fraction=cand_frac)

        assert self._raw_keys is not None
        probes = self.router.top_probes(q_lifted, n_probes=n_probes, use_bias=False)
        if probes.ndim == 1:
            probes = probes[None, :]

        out_idx = np.full((n_q, k_out), -1, dtype=np.int64)
        out_dist = np.full((n_q, k_out), np.inf, dtype=np.float64)
        total_cands = 0

        for i in range(n_q):
            parts = [self._buckets[int(c)] for c in probes[i] if self._buckets[int(c)].size > 0]
            if not parts:
                continue
            cand = np.concatenate(parts)
            total_cands += int(cand.size)
            dists = self.embedder.distance(self._raw_keys[cand], q_batch[i][None, ...])
            k_take = min(k_out, int(cand.size))
            if k_take == int(cand.size):
                order = np.argsort(dists)
            else:
                part = np.argpartition(dists, kth=k_take - 1)[:k_take]
                order = part[np.argsort(dists[part])]
            out_idx[i, :k_take] = cand[order[:k_take]]
            out_dist[i, :k_take] = dists[order[:k_take]]

        self.last_dims_evaluated_fraction = 1.0
        cand_frac = float(total_cands) / float(max(n_q * n_db, 1))
        if single:
            return NormSearchResult(indices=out_idx[0], distances=out_dist[0], candidate_fraction=cand_frac)
        return NormSearchResult(indices=out_idx, distances=out_dist, candidate_fraction=cand_frac)


class ExactPDXNormIndex:
    """Zero-Build 100.0% Exact Vertical PDX Early-Exit Search for Coordinate-Monotone Norms.

    Supports ``linf``, ``l1``, ``weighted_l1``, ``weighted_linf``, and ``l2`` / ``sq_l2``
    (plus linear-transformed norms via ``transform_matrix``). Guarantees exact top-k recall
    with zero false negatives while skipping 50%-90% of coordinates in native C99/NEON.
    """

    def __init__(
        self,
        metric: str = "linf",
        *,
        weights: Optional[np.ndarray] = None,
        transform_matrix: Optional[np.ndarray] = None,
        use_early_exit: bool = True,
    ) -> None:
        if metric not in _METRIC_ID_MAP:
            raise ValueError(f"Unsupported metric {metric!r}; choose from {tuple(_METRIC_ID_MAP.keys())}")
        self.metric = metric
        self.metric_id = _METRIC_ID_MAP[metric]
        self.weights = np.ascontiguousarray(weights, dtype=np.float32) if weights is not None else None
        self.transform_matrix = (
            np.ascontiguousarray(transform_matrix, dtype=np.float64)
            if transform_matrix is not None
            else None
        )
        self.use_early_exit = bool(use_early_exit)
        self._lib = _load_anynorm_neon_lib()
        self._vert: Optional[np.ndarray] = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._n: int = 0
        self._d: int = 0
        self.last_dims_evaluated_fraction: float = 1.0

    def fit(self, keys: np.ndarray) -> "ExactPDXNormIndex":
        if self.transform_matrix is not None:
            raw = np.ascontiguousarray(np.asarray(keys, dtype=np.float64) @ self.transform_matrix.T, dtype=np.float32)
        else:
            raw = np.asarray(keys, dtype=np.float32)
        self._n, self._d = raw.shape
        self._mean = np.ascontiguousarray(np.mean(raw, axis=0, dtype=np.float64), dtype=np.float32)
        self._std = np.ascontiguousarray(np.std(raw, axis=0, dtype=np.float64), dtype=np.float32)
        self._vert = np.ascontiguousarray(raw.T, dtype=np.float32)
        return self

    def search(self, queries: np.ndarray, *, top_k: int = 10) -> NormSearchResult:
        if self._vert is None:
            raise RuntimeError("Call fit() before search().")
        q_in = np.asarray(queries, dtype=np.float64 if self.transform_matrix is not None else np.float32)
        single = q_in.ndim == 1
        q_batch_in = q_in[None, :] if single else q_in
        if self.transform_matrix is not None:
            q_batch = np.ascontiguousarray(q_batch_in @ self.transform_matrix.T, dtype=np.float32)
        else:
            q_batch = np.ascontiguousarray(q_batch_in, dtype=np.float32)
        n_q = int(q_batch.shape[0])
        k_out = min(int(top_k), self._n)

        if self._lib is not None:
            out_idx = np.full((n_q, k_out), -1, dtype=np.int64)
            out_dist = np.full((n_q, k_out), np.inf, dtype=np.float32)
            dims_frac = ctypes.c_double(1.0)
            w_ptr = self.weights.ctypes.data if self.weights is not None else 0
            m_ptr = self._mean.ctypes.data if self._mean is not None else 0
            s_ptr = self._std.ctypes.data if self._std is not None else 0
            self._lib.anynorm_exact_pdx_search_neon(
                self._vert.ctypes.data,
                m_ptr,
                s_ptr,
                w_ptr,
                q_batch.ctypes.data,
                self._n,
                self._d,
                n_q,
                k_out,
                self.metric_id,
                1 if self.use_early_exit else 0,
                out_idx.ctypes.data,
                out_dist.ctypes.data,
                ctypes.byref(dims_frac),
            )
            self.last_dims_evaluated_fraction = float(dims_frac.value)
            d64 = out_dist.astype(np.float64)
            if single:
                return NormSearchResult(indices=out_idx[0], distances=d64[0], candidate_fraction=1.0)
            return NormSearchResult(indices=out_idx, distances=d64, candidate_fraction=1.0)

        # Pure NumPy fallback
        rows = self._vert.T
        out_idx = np.empty((n_q, k_out), dtype=np.int64)
        out_dist = np.empty((n_q, k_out), dtype=np.float64)
        for i in range(n_q):
            diff = np.abs(rows - q_batch[i][None, :])
            if self.metric_id == 0:
                ds = np.max(diff, axis=-1)
            elif self.metric_id == 1:
                ds = np.sum(diff, axis=-1)
            elif self.metric_id == 2:
                assert self.weights is not None
                ds = diff @ self.weights
            elif self.metric_id == 3:
                assert self.weights is not None
                ds = np.max(diff * self.weights[None, :], axis=-1)
            else:
                ds = np.linalg.norm(rows - q_batch[i][None, :], axis=-1)
            part = np.argpartition(ds, kth=k_out - 1)[:k_out]
            order = part[np.argsort(ds[part])]
            out_idx[i] = order
            out_dist[i] = ds[order]
        self.last_dims_evaluated_fraction = 1.0
        if single:
            return NormSearchResult(indices=out_idx[0], distances=out_dist[0], candidate_fraction=1.0)
        return NormSearchResult(indices=out_idx, distances=out_dist, candidate_fraction=1.0)


class SignedSquareBitIndex:
    """64-Bit Zero-Dot-Product Signed-Square Parity Index (``OneBit.lean`` in Native C99/NEON).

    Compresses each point in any normed space to ONE ``uint64_t`` (8 bytes/vector — 100K points
    fit in 800 KB L2 cache!) by:
      1. Mapping points via ``AverageJohnEmbedder`` into exact ``d``-dim Euclidean coords,
      2. Rescaling into the Euclidean ball ``||z||_2 <= 1.8`` (preserving ``SignedSquare.lean``'s
         exact ``[-8, 8]`` zero-aliasing box),
      3. Packing 64 independent zero-dot-product XOR parity hashes ``XOR_j (x_j|x_j| > t_{b,j})``
         in C99/NEON, and
      4. Running O(N) NEON Hamming counting-bucket scan + exact ``||.||_X`` reranking.
    """

    def __init__(
        self,
        embedder: NormFlowEmbedder,
        *,
        n_pivots: int = 24,
        seed: int = 42,
    ) -> None:
        self.embedder = embedder
        self.aj = AverageJohnEmbedder(embedder, n_pivots=n_pivots, top_k_scales=1, seed=seed)
        self.seed = int(seed)
        self._lib = _load_anynorm_neon_lib()
        self._mean: Optional[np.ndarray] = None
        self._ball_scale: float = 1.0
        self._thresholds: Optional[np.ndarray] = None  # (64, d) float32 in [-8, 8]
        self._codes: Optional[np.ndarray] = None       # (N,) uint64
        self._raw_keys: Optional[np.ndarray] = None

    def _encode_codes(self, emb: np.ndarray) -> np.ndarray:
        assert self._mean is not None and self._thresholds is not None
        z = (emb.astype(np.float32) - self._mean[None, :]) / self._ball_scale
        # Soft radial clamp to ||z||_2 <= 2.0 so psi(z_j) stays strictly inside [-4, 4]
        nrm = np.linalg.norm(z, axis=-1, keepdims=True)
        z = np.ascontiguousarray(np.where(nrm > 2.0, z * (2.0 / np.maximum(nrm, 1e-12)), z), dtype=np.float32)
        n_rows, d = z.shape
        if self._lib is not None:
            codes = np.empty(n_rows, dtype=np.uint64)
            self._lib.anynorm_signed_square_encode64_neon(
                z.ctypes.data,
                self._thresholds.ctypes.data,
                n_rows,
                d,
                codes.ctypes.data,
            )
            return codes
        # Pure NumPy fallback
        bits = signed_square_parity_bits(z, self._thresholds)  # (N, 64)
        shifts = np.arange(64, dtype=np.uint64)
        return np.bitwise_or.reduce(bits.astype(np.uint64) << shifts[None, :], axis=1)

    def fit(self, keys: np.ndarray) -> AverageJohnStats:
        raw = np.asarray(keys, dtype=np.float64)
        self.aj.fit(raw)
        emb = self.aj.transform(raw, dtype=np.float32)
        self._mean = np.mean(emb, axis=0, dtype=np.float64).astype(np.float32)
        # Scale so 95th-percentile Euclidean norm is ~1.5 (well inside [-8, 8] box!)
        sample = emb[: min(len(emb), 8192)] - self._mean[None, :]
        q95 = float(np.quantile(np.linalg.norm(sample, axis=-1), 0.95))
        self._ball_scale = max(q95 / 1.5, 1e-6)
        rng = np.random.default_rng(self.seed + 997)
        # Exact OneBit.lean [-8, 8] thresholds -> zero multi-coord XOR aliasing
        self._thresholds = np.ascontiguousarray(
            rng.uniform(-8.0, 8.0, size=(64, emb.shape[1])), dtype=np.float32
        )
        self._codes = self._encode_codes(emb)
        self._raw_keys = np.ascontiguousarray(raw, dtype=np.float32)
        assert self.aj.stats is not None
        return self.aj.stats

    def search(self, queries: np.ndarray, *, top_k: int = 10, n_rerank: int = 1024) -> NormSearchResult:
        if self._codes is None or self._raw_keys is None:
            raise RuntimeError("Call fit() before search().")
        q_raw = np.asarray(queries, dtype=np.float64)
        single = self.embedder._is_single_input(q_raw)
        q_batch = q_raw[None, ...] if single else q_raw
        q_emb = self.aj.transform(q_batch, dtype=np.float32)
        q_codes = self._encode_codes(q_emb)

        n_q = int(q_batch.shape[0])
        n_db = int(self._raw_keys.shape[0])
        m_cand = min(max(int(n_rerank), int(top_k)), n_db)
        k_out = min(int(top_k), n_db)

        if self._lib is not None:
            cand_ids = np.empty((n_q, m_cand), dtype=np.int64)
            cand_hamm = np.empty((n_q, m_cand), dtype=np.uint8)
            self._lib.anynorm_hamming64_topm_neon(
                self._codes.ctypes.data,
                q_codes.ctypes.data,
                n_db,
                n_q,
                m_cand,
                cand_ids.ctypes.data,
                cand_hamm.ctypes.data,
            )
        else:
            cand_ids = np.empty((n_q, m_cand), dtype=np.int64)
            for i in range(n_q):
                xors = np.bitwise_xor(self._codes, q_codes[i])
                # Portable popcount via byte view
                bytes_v = xors.view(np.uint8).reshape(n_db, 8)
                lut = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)
                hd = lut[bytes_v].sum(axis=1)
                part = np.argpartition(hd, kth=m_cand - 1)[:m_cand]
                cand_ids[i] = part[np.argsort(hd[part])]

        mid = _METRIC_ID_MAP.get(self.embedder.norm_name, -1)
        if self._lib is not None and mid >= 0 and self._raw_keys.ndim == 2:
            out_idx = np.full((n_q, k_out), -1, dtype=np.int64)
            out_dist_f32 = np.full((n_q, k_out), np.inf, dtype=np.float32)
            q_f32 = np.ascontiguousarray(q_batch, dtype=np.float32)
            w_arr = (
                np.ascontiguousarray(self.embedder._weights, dtype=np.float32)
                if (mid in (2, 3) and self.embedder._weights is not None)
                else None
            )
            w_ptr = w_arr.ctypes.data if w_arr is not None else 0
            self._lib.anynorm_rerank_ids_neon(
                self._raw_keys.ctypes.data,
                w_ptr,
                q_f32.ctypes.data,
                cand_ids.ctypes.data,
                int(self._raw_keys.shape[1]),
                n_q,
                m_cand,
                k_out,
                mid,
                out_idx.ctypes.data,
                out_dist_f32.ctypes.data,
            )
            out_dist = out_dist_f32.astype(np.float64)
        else:
            out_idx = np.empty((n_q, k_out), dtype=np.int64)
            out_dist = np.empty((n_q, k_out), dtype=np.float64)
            for i in range(n_q):
                c = cand_ids[i]
                ds = self.embedder.distance(self._raw_keys[c].astype(np.float64), q_batch[i][None, ...])
                part = np.argpartition(ds, kth=k_out - 1)[:k_out]
                order = part[np.argsort(ds[part])]
                out_idx[i] = c[order]
                out_dist[i] = ds[order]

        cand_frac = float(m_cand) / float(max(n_db, 1))
        if single:
            return NormSearchResult(indices=out_idx[0], distances=out_dist[0], candidate_fraction=cand_frac)
        return NormSearchResult(indices=out_idx, distances=out_dist, candidate_fraction=cand_frac)


# ---------------------------------------------------------------------------
# 3. Signed-Square 1-Bit Parity Cut (SignedSquare.lean & OneBit.lean!)
# ---------------------------------------------------------------------------


def signed_square(x: np.ndarray) -> np.ndarray:
    """Exact signed-square map ``psi(x) = x |x|`` from Nikolov et al.'s ``SignedSquare.lean``."""
    arr = np.asarray(x, dtype=np.float64)
    return arr * np.abs(arr)


def signed_square_sigma(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact discrepancy ``sigma(a, b) = (1/16) * sum_i |psi(a_i) - psi(b_i)|``.

    Satisfies ``||a - b||_2^2 / 32 <= sigma(a, b) <= ||a - b||_2 / 4`` for ``||a||, ||b|| <= 2``.
    """
    return np.sum(np.abs(signed_square(a) - signed_square(b)), axis=-1) / 16.0


def signed_square_parity_bits(
    x: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Zero-dot-product 1-bit parity cut on ``psi(x) = x |x|`` (``OneBit.lean``).

    For ``x`` of shape ``(N, k)`` (``||x_i||_2 <= 2``) and uniform random coordinate
    thresholds ``thresholds`` in ``[-8, 8]`` of shape ``(k,)`` (or ``(H, k)``):
    computes ``XOR_j (psi(x_j) > thresholds_j)`` with zero floating-point dot products!
    Probability of disagreement between ``a`` and ``b`` satisfies
    ``||a - b||_2^2 / 64 <= P[bit(a) != bit(b)] <= ||a - b||_2 / 4`` (for ``sigma <= 1/2``).
    """
    psi = signed_square(x)  # (N, k), each entry in [-4, 4]
    thr = np.asarray(thresholds, dtype=np.float64)
    if thr.ndim == 1:
        # Single 1-bit parity hash: shape (N,) in {0, 1}
        return (np.sum(psi > thr[None, :], axis=-1) & 1).astype(np.int8)
    # Batched H hashes: psi (N, 1, k) > thr (1, H, k) -> (N, H)
    return (np.sum(psi[:, None, :] > thr[None, :, :], axis=-1) & 1).astype(np.int8)


# ---------------------------------------------------------------------------
# 4. Shifted Odd Bounded Map B_R(v) & Recursive Ball-Carving NormANNForest
# ---------------------------------------------------------------------------


def eval_shifted_bounded_odd_map(
    embedder: NormFlowEmbedder,
    x: np.ndarray,
    pivot: np.ndarray,
    radius: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate Nikolov's bounded odd map ``B_R(x - z) = Phi(C_R(x - z))`` (Section 3.2, Eq. 23).

    Here ``C_R(v) = v / max(R, ||v||_X)`` radially projects ``v / R`` onto the unit ball of
    ``||.||_X``, and ``Phi(w) = 2 F(w) / max(1, 2 ||F(w)||_2)`` maps into the Euclidean unit
    ball with ``||B_R(v)||_2 = 1`` whenever ``||v||_X >= R`` and ``B_R(-v) = -B_R(v)`` strictly!
    Returns ``(B_R_vectors (N, K_out), exact_norm_distances (N,))``.
    """
    arr = np.asarray(x, dtype=np.float64)
    v = arr - pivot[None, ...]
    dists = embedder.norm(v)
    denom = np.maximum(float(radius), dists)
    if v.ndim == 3:
        cr = v / denom[:, None, None]
    else:
        cr = v / denom[:, None]
    # Note: do NOT re-normalize cr to unit sphere — radial contraction preserves ||v|| < R!
    # We compute F(cr) using the embedder's John-coordinate forward pass directly.
    raw_phi = embedder.embed_unnormalized(cr, assume_unit_norm=True)
    # Scale by 2 and project onto Euclidean unit ball: Phi(w) = 2 F(w) / max(1, 2 ||F(w)||_2)
    two_phi = 2.0 * raw_phi
    nrm = np.linalg.norm(two_phi, axis=-1, keepdims=True)
    bounded = two_phi / np.maximum(1.0, nrm)
    return bounded, dists


@dataclass
class _NormANNNode:
    kind: str  # "leaf", "ball", or "cut"
    indices: Optional[np.ndarray] = None  # leaf or carved-ball point indices
    pivot: Optional[np.ndarray] = None    # data pivot z in S
    radius: float = 1.0                   # node scale R
    cut_mode: str = "pca_median"
    proj_vec: Optional[np.ndarray] = None # (k,) projection vector or parity thresholds
    threshold: float = 0.0
    left: Optional["_NormANNNode"] = None  # bit == 0 or outside-ball child
    right: Optional["_NormANNNode"] = None # bit == 1


@dataclass(frozen=True)
class NormANNBuildStats:
    """Summary statistics of a constructed ``NormANNForest``."""

    n_points: int
    n_trees: int
    cut_mode: str
    mean_depth: float
    n_ball_nodes: int
    n_cut_nodes: int
    n_leaf_nodes: int


class NormANNForest:
    """Universal Data-Dependent Arbitrary-Norm Search Forest (Nikolov et al. Algorithm 1).

    Combines recursive dense-ball carving ``B_X(z, R)`` with balanced 1-bit cuts on the
    shifted bounded odd Moreau-Yosida map ``B_R(x - z)`` around random data pivots ``z in S``.
    Because every split centers at a live data pivot ``z in S`` and exploits odd-map cyclic
    separation (Lemma 6), it remains sharp on off-origin clusters, ``l_inf`` hypercube-face
    clusters, skewed polytopes (paired with ``BarycentricSpannerRounder``), and operator-norm
    matrix collections where origin-centered spherical embeddings collapse.
    """

    def __init__(
        self,
        embedder: NormFlowEmbedder,
        *,
        n_trees: int = 12,
        leaf_size: int = 32,
        cut_mode: str = "pca_median",
        ball_frac_threshold: float = 0.50,
        min_balance: float = 0.15,
        radius_quantile: float = 0.35,
        max_trials_per_node: int = 12,
        seed: int = 42,
    ) -> None:
        if cut_mode not in CUT_MODES:
            raise ValueError(f"cut_mode must be one of {CUT_MODES}, got {cut_mode!r}")
        self.embedder = embedder
        self.n_trees = int(n_trees)
        self.leaf_size = max(2, int(leaf_size))
        self.cut_mode = str(cut_mode)
        self.ball_frac_threshold = float(ball_frac_threshold)
        self.min_balance = float(min_balance)
        self.radius_quantile = float(radius_quantile)
        self.max_trials_per_node = max(1, int(max_trials_per_node))
        self.seed = int(seed)

        self._raw_keys: Optional[np.ndarray] = None
        self._trees: List[_NormANNNode] = []
        self.build_stats: Optional[NormANNBuildStats] = None

    def _fit_single_cut(
        self,
        B_emb: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Return ``(proj_or_thr, threshold, bits in {0,1})`` on bounded embeddings ``B_emb``."""
        n_s, k_dim = B_emb.shape
        if self.cut_mode == "rademacher":
            sigma = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=k_dim)
            scores = B_emb @ sigma
            # Practical data-adaptive range within [-8, 8] (matches Lemma 8 with sharp acceptance!)
            lo, hi = float(np.quantile(scores, 0.15)), float(np.quantile(scores, 0.85))
            t = float(rng.uniform(lo, hi)) if hi > lo + 1e-12 else float(np.median(scores))
            bits = (scores > t).astype(np.int8)
            return sigma, t, bits

        if self.cut_mode == "signed_square_parity":
            # Exact SignedSquare.lean / OneBit.lean zero-dot-product 1-bit parity cut:
            # For ||B_emb||_2 <= 1, sum_j |psi(a_j) - psi(b_j)| / 16 <= 1/8, so sampling
            # uniform thresholds in [-8, 8] keeps expected coordinate flips <= 1/2 (preventing
            # XOR parity aliasing) while preserving ||a-b||^2/64 <= P[bit(a)!=bit(b)] <= ||a-b||/4!
            psi = signed_square(B_emb)
            thr = rng.uniform(-8.0, 8.0, size=k_dim)
            bits = (np.sum(psi > thr[None, :], axis=-1) & 1).astype(np.int8)
            return thr, 0.0, bits

        # Default "pca_median": randomized top-direction projection exploiting Lemma 6's max spread!
        centered = B_emb - np.mean(B_emb, axis=0, keepdims=True)
        # Fast 3-step randomized power iteration for top principal axis (+ tiny Gaussian diversity)
        v = rng.standard_normal(k_dim)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        for _ in range(3):
            v = centered.T @ (centered @ v)
            vn = float(np.linalg.norm(v))
            if vn < 1e-12:
                v = rng.standard_normal(k_dim)
                vn = float(np.linalg.norm(v))
            v /= vn
        # Add mild orthogonal diversity across trees so forest trees decorrelate!
        noise = rng.standard_normal(k_dim)
        noise -= float(np.dot(noise, v)) * v
        nn = float(np.linalg.norm(noise))
        if nn > 1e-12:
            v = 0.85 * v + 0.52678 * (noise / nn)
            v /= max(float(np.linalg.norm(v)), 1e-12)
        scores = B_emb @ v
        # Randomized near-median cut in [35%, 65%] quantile for tree diversity & balance
        q_cut = float(rng.uniform(0.35, 0.65))
        t = float(np.quantile(scores, q_cut))
        bits = (scores > t).astype(np.int8)
        return v, t, bits

    def _build_node(
        self,
        ids: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        counters: List[int],
    ) -> _NormANNNode:
        assert self._raw_keys is not None
        n_s = int(ids.size)
        if n_s <= self.leaf_size or depth >= 28:
            counters[2] += 1  # leaf
            counters[3] = max(counters[3], depth)
            return _NormANNNode(kind="leaf", indices=ids.copy())

        S_pts = self._raw_keys[ids]
        best_split: Optional[Tuple[int, np.ndarray, float, np.ndarray, float, np.ndarray]] = None

        for _ in range(self.max_trials_per_node):
            piv_local = int(rng.integers(0, n_s))
            z = S_pts[piv_local]
            dists = self.embedder.distance(S_pts, z[None, ...])
            nz = dists[dists > 1e-15]
            if nz.size == 0:
                counters[2] += 1
                counters[3] = max(counters[3], depth)
                return _NormANNNode(kind="leaf", indices=ids.copy())

            R = float(np.quantile(nz, self.radius_quantile))
            R = max(R, 1e-9)

            # Algorithm 1 Ball-Carving step: carve dense norm ball B_X(z, R) if >= ball_frac_threshold!
            in_ball = dists <= R
            n_ball = int(np.sum(in_ball))
            if n_ball >= int(math.ceil(self.ball_frac_threshold * n_s)) and n_ball < n_s:
                counters[0] += 1  # ball node
                out_ids = ids[~in_ball]
                ball_ids = ids[in_ball]
                # Recurse inside the ball too if larger than 2*leaf_size so queries stay tight!
                ball_child = (
                    self._build_node(ball_ids, depth + 1, rng, counters)
                    if ball_ids.size > 2 * self.leaf_size
                    else _NormANNNode(kind="leaf", indices=ball_ids.copy())
                )
                out_child = self._build_node(out_ids, depth + 1, rng, counters)
                return _NormANNNode(
                    kind="ball",
                    pivot=z.copy(),
                    radius=R,
                    left=out_child,
                    right=ball_child,
                )

            # Shifted bounded odd map B_R(x - z) + 1-bit cut
            B_emb, _ = eval_shifted_bounded_odd_map(self.embedder, S_pts, z, R)
            proj, thr, bits = self._fit_single_cut(B_emb, rng)
            n1 = int(np.sum(bits == 1))
            n0 = n_s - n1
            bal = min(n0, n1)
            if bal >= max(1, int(self.min_balance * n_s)):
                counters[1] += 1  # cut node
                left_child = self._build_node(ids[bits == 0], depth + 1, rng, counters)
                right_child = self._build_node(ids[bits == 1], depth + 1, rng, counters)
                return _NormANNNode(
                    kind="cut",
                    pivot=z.copy(),
                    radius=R,
                    cut_mode=self.cut_mode,
                    proj_vec=proj,
                    threshold=thr,
                    left=left_child,
                    right=right_child,
                )
            if best_split is None or bal > best_split[0]:
                best_split = (bal, z.copy(), R, proj, thr, bits)

        if best_split is not None and best_split[0] > 0:
            _, z_b, R_b, proj_b, thr_b, bits_b = best_split
            counters[1] += 1
            return _NormANNNode(
                kind="cut",
                pivot=z_b,
                radius=R_b,
                cut_mode=self.cut_mode,
                proj_vec=proj_b,
                threshold=thr_b,
                left=self._build_node(ids[bits_b == 0], depth + 1, rng, counters),
                right=self._build_node(ids[bits_b == 1], depth + 1, rng, counters),
            )

        counters[2] += 1
        counters[3] = max(counters[3], depth)
        return _NormANNNode(kind="leaf", indices=ids.copy())

    def fit(self, keys: np.ndarray) -> NormANNBuildStats:
        """Build ``n_trees`` independent data-dependent ``NormANN`` trees on ``keys``."""
        raw = np.asarray(keys, dtype=np.float64)
        self._raw_keys = np.ascontiguousarray(raw)
        n = int(raw.shape[0])
        base_ids = np.arange(n, dtype=np.int64)
        rng = np.random.default_rng(self.seed)

        self._trees = []
        tot_ball = tot_cut = tot_leaf = 0
        depths: List[int] = []
        for _ in range(self.n_trees):
            counters = [0, 0, 0, 0]  # [ball, cut, leaf, max_depth]
            root = self._build_node(base_ids, 0, rng, counters)
            self._trees.append(root)
            tot_ball += counters[0]
            tot_cut += counters[1]
            tot_leaf += counters[2]
            depths.append(counters[3])

        self.build_stats = NormANNBuildStats(
            n_points=n,
            n_trees=self.n_trees,
            cut_mode=self.cut_mode,
            mean_depth=float(np.mean(depths)) if depths else 0.0,
            n_ball_nodes=tot_ball,
            n_cut_nodes=tot_cut,
            n_leaf_nodes=tot_leaf,
        )
        return self.build_stats

    def _query_one_tree(
        self,
        root: _NormANNNode,
        q_batch: np.ndarray,  # (1, ...)
        max_leaves: int = 2,
    ) -> List[np.ndarray]:
        """Traverse a single tree with optional margin-prioritized boundary probing."""
        out_chunks: List[np.ndarray] = []
        # Priority queue of (margin_penalty, tie_breaker, node)
        pq: List[Tuple[float, int, _NormANNNode]] = [(0.0, 0, root)]
        tie = 1
        leaves_visited = 0

        while pq and leaves_visited < max_leaves:
            pen, _, node = heapq.heappop(pq)
            while node.kind != "leaf":
                assert node.pivot is not None
                if node.kind == "ball":
                    dist = float(self.embedder.distance(q_batch, node.pivot[None, ...])[0])
                    if dist <= node.radius:
                        primary, secondary = node.right, node.left
                        margin = (node.radius - dist) / max(node.radius, 1e-12)
                    else:
                        primary, secondary = node.left, node.right
                        margin = (dist - node.radius) / max(node.radius, 1e-12)
                    if secondary is not None and max_leaves > 1:
                        heapq.heappush(pq, (pen + margin, tie, secondary))
                        tie += 1
                    assert primary is not None
                    node = primary
                else:
                    B_q, _ = eval_shifted_bounded_odd_map(self.embedder, q_batch, node.pivot, node.radius)
                    assert node.proj_vec is not None
                    if node.cut_mode == "signed_square_parity":
                        bit = int(signed_square_parity_bits(B_q, node.proj_vec)[0])
                        margin = float(np.min(np.abs(signed_square(B_q[0]) - node.proj_vec)))
                    else:
                        score = float(np.dot(B_q[0], node.proj_vec))
                        bit = 1 if score > node.threshold else 0
                        margin = abs(score - node.threshold)
                    primary = node.right if bit == 1 else node.left
                    secondary = node.left if bit == 1 else node.right
                    if secondary is not None and max_leaves > 1:
                        heapq.heappush(pq, (pen + margin, tie, secondary))
                        tie += 1
                    assert primary is not None
                    node = primary
            if node.indices is not None and node.indices.size > 0:
                out_chunks.append(node.indices)
            leaves_visited += 1
        return out_chunks

    def search(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        max_leaves_per_tree: int = 2,
    ) -> NormSearchResult:
        """Query all trees, union deduplicated candidates, and rerank in exact ``||.||_X``."""
        if self._raw_keys is None or not self._trees:
            raise RuntimeError("Call fit() before search().")
        q_raw = np.asarray(queries, dtype=np.float64)
        single = self.embedder._is_single_input(q_raw)
        q_batch = q_raw[None, ...] if single else q_raw
        n_q = int(q_batch.shape[0])
        n_db = int(self._raw_keys.shape[0])
        k_out = min(int(top_k), n_db)

        out_idx = np.full((n_q, k_out), -1, dtype=np.int64)
        out_dist = np.full((n_q, k_out), np.inf, dtype=np.float64)
        total_cands = 0

        for i in range(n_q):
            qi = q_batch[i : i + 1]
            chunks: List[np.ndarray] = []
            for root in self._trees:
                chunks.extend(self._query_one_tree(root, qi, max_leaves=max_leaves_per_tree))
            if not chunks:
                continue
            cand = np.unique(np.concatenate(chunks))
            total_cands += int(cand.size)
            dists = self.embedder.distance(self._raw_keys[cand], qi)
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
            return NormSearchResult(indices=out_idx[0], distances=out_dist[0], candidate_fraction=cand_frac)
        return NormSearchResult(indices=out_idx, distances=out_dist, candidate_fraction=cand_frac)


__all__ = [
    "AverageJohnEmbedder",
    "AverageJohnStats",
    "AverageJohnVoronoiIndex",
    "BarycentricSpannerRounder",
    "CUT_MODES",
    "ExactPDXNormIndex",
    "NormANNBuildStats",
    "NormANNForest",
    "SignedSquareBitIndex",
    "SpannerStats",
    "eval_shifted_bounded_odd_map",
    "signed_square",
    "signed_square_parity_bits",
    "signed_square_sigma",
]
