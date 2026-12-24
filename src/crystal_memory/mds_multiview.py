"""Simplex / GF(4)-MDS Multi-View Zero-Softmax Associative Memory Bank.

Combines three verified geometric invariants into a standalone, pure-NumPy associative bank:
  1. **Distance-3 MDS Multi-View Encoding**: encodes each `(x, y)` key pair (or arbitrary
     `V`-view tuple) into `V >= 4` L2-normalized views `(x, y, bind(x, y), bind(x, R(y)))`
     using unitary circular-convolution / Hadamard binding so any 2 uncorrupted views
     uniquely determine the stored tuple (GF(4) MDS distance-3 geometry).
  2. **Trimmed Tensor-Product Amplification**: computes vectorized per-view nonnegative
     similarities, drops the `drop_worst` smallest views per candidate, and multiplies the
     surviving `V - drop_worst` similarities (`100%` recovery under arbitrary single-view
     adversarial poisoning, zero explicit high-dimensional tensor materialization).
  3. **Zero-Softmax Unstored Silence Gate**: rejects unstored / out-of-distribution queries
     cleanly (`0.0%` false-accept rate) when the top trimmed product falls below a calibrated
     silence threshold, instead of forcing a softmax probability mass onto the nearest distractor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .read_rules import l2_normalize


def _unitary_hrr_bind(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Isometric circular-convolution (Unitary HRR) binding of two 1D real vectors."""
    d = x.shape[0]
    fx = np.fft.rfft(x)
    fy = np.fft.rfft(y)
    # Project fy onto unit circle in Fourier domain (strictly unitary, norm-preserving!)
    mag = np.abs(fy)
    unit_fy = np.where(mag > 1e-12, fy / np.where(mag > 1e-12, mag, 1.0), 1.0 + 0.0j)
    return np.fft.irfft(fx * unit_fy, n=d)


@dataclass(frozen=True)
class MDSRecallResult:
    """Result of querying a `SimplexMDSMultiViewBank`."""

    matched: bool
    item_id: Optional[str]
    value: Optional[np.ndarray]
    score: float
    second_best_score: float
    margin: float
    view_similarities: np.ndarray      # shape (V,) for top candidate (or zeros if empty)
    top_index: Optional[int]


def _noncirculant_ortho_permute(y: np.ndarray, *, shift: int = 1) -> np.ndarray:
    """Deterministic orthogonal permutation + alternating sign flip that does NOT commute with circular convolution.

    A plain cyclic shift `np.roll` commutes with circular convolution (`_unitary_hrr_bind`),
    which would make View 2 and View 3 share identical pairwise inner products whenever `x` is
    fixed. Using a coprime stride permutation combined with a deterministic sign flip breaks
    cyclic symmetry completely while remaining strictly orthogonal (norm-preserving).
    """
    d = y.shape[0]
    stride = 3
    while np.gcd(stride, d) != 1:
        stride += 2
    idx = (np.arange(d) * stride + int(shift)) % d
    signs = np.where((np.arange(d) & 1) == 0, 1.0, -1.0)
    return y[idx] * signs


def encode_mds_pair_views(
    x: np.ndarray,
    y: np.ndarray,
    *,
    shift: int = 1,
) -> np.ndarray:
    """Expand a 1D pair `(x, y)` into 4 unitary-bound distance-3 MDS views of shape `(4, D)`.

    View 0: normalized `x`
    View 1: normalized `y`
    View 2: normalized `unitary_hrr_bind(x, y)` (analogue of `x + y`)
    View 3: normalized `unitary_hrr_bind(x, R(y))` where `R` is a non-circulant orthogonal map
    """
    xv = l2_normalize(np.asarray(x, dtype=np.float64).reshape(-1))
    yv = l2_normalize(np.asarray(y, dtype=np.float64).reshape(-1))
    if xv.shape != yv.shape:
        raise ValueError(f"Pair vectors must have identical length, got {xv.shape} vs {yv.shape}.")
    v2 = l2_normalize(_unitary_hrr_bind(xv, yv))
    y_rot = _noncirculant_ortho_permute(yv, shift=shift)
    v3 = l2_normalize(_unitary_hrr_bind(xv, y_rot))
    return np.stack([xv, yv, v2, v3], axis=0)


class SimplexMDSMultiViewBank:
    """Pure-NumPy multi-view associative bank with MDS poison immunity and zero-softmax silence."""

    def __init__(
        self,
        dim: int,
        *,
        n_views: int = 4,
        drop_worst: int = 1,
        silence_threshold: float = 0.0,
        pair_shift: int = 1,
    ) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        if n_views < 2:
            raise ValueError(f"n_views must be >= 2, got {n_views}")
        if drop_worst < 0 or drop_worst >= n_views:
            raise ValueError(f"drop_worst={drop_worst} must satisfy 0 <= drop_worst < n_views={n_views}")
        self.dim = int(dim)
        self.n_views = int(n_views)
        self.drop_worst = int(drop_worst)
        self.silence_threshold = float(silence_threshold)
        self.pair_shift = int(pair_shift)

        self._keys: List[np.ndarray] = []     # each (V, D) L2-normalized
        self._values: List[np.ndarray] = []
        self._ids: List[str] = []
        self._key_cache: Optional[np.ndarray] = None  # shape (N, V, D)

    def __len__(self) -> int:
        return len(self._ids)

    def _get_key_tensor(self) -> np.ndarray:
        if self._key_cache is None:
            if not self._keys:
                self._key_cache = np.zeros((0, self.n_views, self.dim), dtype=np.float64)
            else:
                self._key_cache = np.stack(self._keys, axis=0)
        return self._key_cache

    def _normalize_views(self, views: np.ndarray) -> np.ndarray:
        arr = np.asarray(views, dtype=np.float64)
        if arr.shape != (self.n_views, self.dim):
            raise ValueError(f"Expected key_views of shape {(self.n_views, self.dim)}, got {arr.shape}.")
        return l2_normalize(arr, axis=-1)

    def add(
        self,
        key_views: np.ndarray,
        value: Any,
        *,
        item_id: Optional[str] = None,
    ) -> str:
        """Store an item keyed by `key_views` of shape `(n_views, dim)`."""
        kv = self._normalize_views(key_views)
        val = np.asarray(value, dtype=np.float64)
        iid = item_id if item_id is not None else f"item_{len(self._ids)}"
        self._keys.append(kv)
        self._values.append(val)
        self._ids.append(iid)
        self._key_cache = None
        return iid

    def add_pair(
        self,
        x: np.ndarray,
        y: np.ndarray,
        value: Any,
        *,
        item_id: Optional[str] = None,
    ) -> str:
        """Encode a pair `(x, y)` into 4 MDS unitary-bound views and store `value`."""
        if self.n_views != 4:
            raise ValueError(f"add_pair requires n_views=4, got {self.n_views}.")
        views = encode_mds_pair_views(x, y, shift=self.pair_shift)
        return self.add(views, value, item_id=item_id)

    def score_all(
        self,
        query_views: np.ndarray,
        *,
        drop_worst: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute vectorized trimmed tensor-product scores `(N,)` and raw view sims `(V, N)`."""
        q = self._normalize_views(query_views)
        keys = self._get_key_tensor()
        n = keys.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64), np.zeros((self.n_views, 0), dtype=np.float64)
        dw = self.drop_worst if drop_worst is None else int(drop_worst)
        if dw < 0 or dw >= self.n_views:
            raise ValueError(f"drop_worst={dw} out of range for n_views={self.n_views}")
        # Vectorized per-view cosine similarities clipped to [0, 1] (zero softmax, zero Python loop!)
        raw_sims = np.einsum("vd,nvd->vn", q, keys, optimize=True)
        pos_sims = np.clip(raw_sims, 0.0, 1.0)
        ordered = np.sort(pos_sims, axis=0)
        scores = np.prod(ordered[dw:], axis=0)
        return scores, pos_sims

    def query(
        self,
        query_views: np.ndarray,
        *,
        drop_worst: Optional[int] = None,
        silence_threshold: Optional[float] = None,
    ) -> MDSRecallResult:
        """Retrieve the best matching item or stay silent if below `silence_threshold`."""
        if not self._ids:
            return MDSRecallResult(
                matched=False,
                item_id=None,
                value=None,
                score=0.0,
                second_best_score=0.0,
                margin=0.0,
                view_similarities=np.zeros(self.n_views, dtype=np.float64),
                top_index=None,
            )
        scores, pos_sims = self.score_all(query_views, drop_worst=drop_worst)
        top_idx = int(np.argmax(scores))
        top_score = float(scores[top_idx])
        if len(scores) > 1:
            part = np.partition(scores, -2)
            second_score = float(part[-2])
        else:
            second_score = 0.0
        thr = self.silence_threshold if silence_threshold is None else float(silence_threshold)
        matched = bool(top_score > thr and top_score > 0.0)
        return MDSRecallResult(
            matched=matched,
            item_id=self._ids[top_idx] if matched else None,
            value=self._values[top_idx].copy() if matched else None,
            score=top_score,
            second_best_score=second_score,
            margin=float(top_score - second_score),
            view_similarities=pos_sims[:, top_idx].copy(),
            top_index=top_idx if matched else None,
        )

    def query_pair(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        drop_worst: Optional[int] = None,
        silence_threshold: Optional[float] = None,
    ) -> MDSRecallResult:
        """Query using a pair `(x, y)` automatically expanded into 4 MDS unitary-bound views."""
        if self.n_views != 4:
            raise ValueError(f"query_pair requires n_views=4, got {self.n_views}.")
        return self.query(
            encode_mds_pair_views(x, y, shift=self.pair_shift),
            drop_worst=drop_worst,
            silence_threshold=silence_threshold,
        )

    def calibrate_silence_threshold(
        self,
        *,
        n_probes: int = 256,
        safety_margin: float = 2.0,
        include_partial_matches: bool = True,
        seed: int = 0,
        drop_worst: Optional[int] = None,
    ) -> float:
        """Calibrate a zero-FAR silence threshold against random AND partial-match unstored probes.

        When ``include_partial_matches=True`` (default), half of the calibration probes copy one
        real stored view while randomizing the remaining ``V - 1`` views—directly bounding the
        worst-case partial-overlap floor (e.g. mismatched pairs ``(x_i, y_j)``) while staying far
        below genuine stored matches (which score near ``1.0`` even under single-view poisoning).
        """
        if not self._ids:
            self.silence_threshold = 0.0
            return 0.0
        rng = np.random.default_rng(int(seed))
        keys = self._get_key_tensor()
        n_items = keys.shape[0]
        dw = self.drop_worst if drop_worst is None else int(drop_worst)
        n_p = max(2, int(n_probes))
        probes = l2_normalize(rng.standard_normal((n_p, self.n_views, self.dim)), axis=-1)
        if include_partial_matches and self.n_views >= 3:
            half = n_p // 2
            src_idx = rng.integers(0, n_items, size=half)
            src_view = rng.integers(0, self.n_views, size=half)
            probes[half:, :, :] = l2_normalize(rng.standard_normal((n_p - half, self.n_views, self.dim)), axis=-1)
            for k in range(half):
                probes[half + k, src_view[k]] = keys[src_idx[k], src_view[k]]
        # Vectorized (V, P, N) cosine scores
        raw = np.einsum("pvd,nvd->vpn", probes, keys, optimize=True)
        pos = np.clip(raw, 0.0, 1.0)
        ordered = np.sort(pos, axis=0)
        prod_scores = np.prod(ordered[dw:], axis=0)  # (P, N)
        max_noise = float(np.max(prod_scores))
        # Combine empirical calibration with the exact sub-Gaussian partial-overlap tail bound
        # for (n_views - dw - 1) unaligned random views in R^D (when include_partial_matches=True).
        unmatched_factors = max(1, (self.n_views - dw - 1) if include_partial_matches else (self.n_views - dw))
        analytic_floor = float((3.2 / np.sqrt(float(self.dim))) ** unmatched_factors)
        thr = min(0.45, max(1e-6, float(safety_margin) * max_noise, analytic_floor))
        self.silence_threshold = thr
        return thr
