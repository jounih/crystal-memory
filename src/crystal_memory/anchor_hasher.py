"""Dimension-Free Gram-Whitened Relational Anchor Key Hashing.

Prevents post-encoding retrieval drift ("infantile amnesia" of episodic memory tables)
when an encoder's latent coordinate system rotates, stretches, or expands in width
(`d_1 -> d_2`) during continual learning or developmental growth.

Given `M` canonical landmark beacon embeddings `A in R^{M x d}` from the *current*
encoder and any query/memory vector `z in R^d`, the dual-frame Gram-whitened relational
key is:

    r(z) = (A A^T + reg * I_M)^{-1/2} (A z)  in  R^M.

Key invariants (exact under any Stiefel/orthogonal width expansion `z -> Q z`, `A -> A Q^T`
with `Q^T Q = I_{d_1}`):
  1. Dimension-free output space `R^M` independent of encoder width `d`.
  2. Exact gauge invariance: `A_new z_new = A_old z_old` and `G_new = G_old`.
  3. Eliminates anchor-anisotropy / mean-mode squashing (`||r(z)||_2 = ||z||_2` on `span(A)`
     as `reg -> 0`), restoring sharp angular SimHash / Voronoi resolution without re-indexing
     stored episodic keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def gram_whitened_relational_keys(
    vectors: np.ndarray,
    anchors: np.ndarray,
    *,
    reg: float = 1e-3,
    normalize_output: bool = True,
) -> np.ndarray:
    """Map `vectors (N, d)` into dimension-free Gram-whitened anchor coordinates `(N, M)`.

    Args:
        vectors: Batch of embeddings `(N, d)` (or single vector `(d,)`).
        anchors: Live landmark beacon embeddings `(M, d)` from the SAME encoder.
        reg: Small ridge stabilizer for rank-deficient anchor sets.
        normalize_output: If True, L2-normalize each output relational key to unit length.
    """
    Z = np.asarray(vectors, dtype=np.float64)
    single = Z.ndim == 1
    if single:
        Z = Z[None, :]
    A = np.asarray(anchors, dtype=np.float64)
    if A.ndim != 2 or Z.ndim != 2 or Z.shape[1] != A.shape[1]:
        raise ValueError(f"Expected matched trailing dim for vectors {Z.shape} and anchors {A.shape}")
    G = A @ A.T
    evals, evecs = np.linalg.eigh(0.5 * (G + G.T))
    inv_sqrt = evecs @ (np.power(np.maximum(evals, 0.0) + float(reg), -0.5)[:, None] * evecs.T)
    R = (Z @ A.T) @ inv_sqrt.T
    if normalize_output:
        norms = np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
        R = R / norms
    return R[0] if single else R


def anchor_procrustes_transport(
    anchors_source: np.ndarray,
    anchors_target: np.ndarray,
    *,
    reg: float = 1e-2,
) -> np.ndarray:
    """Fit ridge-stabilized linear frame transport `W in R^{d_src x d_tgt}` mapping
    `anchors_source (M, d_src)` onto `anchors_target (M, d_tgt)` for cross-width recall.
    """
    A_s = np.asarray(anchors_source, dtype=np.float64)
    A_t = np.asarray(anchors_target, dtype=np.float64)
    if A_s.ndim != 2 or A_t.ndim != 2 or A_s.shape[0] != A_t.shape[0]:
        raise ValueError(f"Expected matched beacon count M, got {A_s.shape} and {A_t.shape}")
    d_src = A_s.shape[1]
    return np.linalg.solve(A_s.T @ A_s + float(reg) * np.eye(d_src), A_s.T @ A_t)


@dataclass
class AnchorHashSearchResult:
    """Top-k retrieval result from `GramWhitenedAnchorHasher`."""

    indices: np.ndarray     # shape (Q, k)
    scores: np.ndarray      # shape (Q, k), Hamming similarity in [0, n_bits] or cosine


class GramWhitenedAnchorHasher:
    """Fixed-bit SimHash / cosine episodic key table indexed in dimension-free
    Gram-whitened relational anchor coordinates.

    Once populated by an early ('infant') encoder, the stored keys NEVER need to be
    re-encoded even if a later ('adult') encoder changes width (`d_1 -> d_2`) or
    rotates its latent basis — callers simply pass the current encoder's live beacon
    embeddings `anchors` at query time.
    """

    def __init__(
        self,
        n_anchors: int,
        *,
        n_bits: int = 256,
        reg: float = 1e-3,
        seed: int = 42,
    ) -> None:
        if n_bits <= 0 or n_bits % 8 != 0:
            raise ValueError(f"n_bits must be a positive multiple of 8, got {n_bits}")
        self.n_anchors = int(n_anchors)
        self.n_bits = int(n_bits)
        self.reg = float(reg)
        rng = np.random.default_rng(seed)
        self._proj = rng.standard_normal((self.n_anchors, self.n_bits)).astype(np.float64)
        self._stored_rel: Optional[np.ndarray] = None
        self._stored_packed: Optional[np.ndarray] = None

    def _pack_bits(self, rel_keys: np.ndarray) -> np.ndarray:
        bits = (rel_keys @ self._proj) >= 0.0
        return np.packbits(bits, axis=1)

    def build(self, memories: np.ndarray, anchors: np.ndarray) -> "GramWhitenedAnchorHasher":
        """Index `memories (N, d_1)` using `anchors (M, d_1)` from the encoding model."""
        A = np.asarray(anchors, dtype=np.float64)
        if A.shape[0] != self.n_anchors:
            raise ValueError(f"Expected {self.n_anchors} anchors, got {A.shape[0]}")
        rel = gram_whitened_relational_keys(memories, A, reg=self.reg, normalize_output=True)
        self._stored_rel = rel
        self._stored_packed = self._pack_bits(rel)
        return self

    def query_simhash(
        self,
        queries: np.ndarray,
        live_anchors: np.ndarray,
        *,
        top_k: int = 1,
    ) -> AnchorHashSearchResult:
        """Query the unmodified episodic table using `queries (Q, d_2)` and `live_anchors (M, d_2)`
        from any encoder width `d_2` via exact packed-bit Hamming SimHash matching!
        """
        if self._stored_packed is None:
            raise RuntimeError("Call build() before querying.")
        rel_q = gram_whitened_relational_keys(queries, live_anchors, reg=self.reg, normalize_output=True)
        if rel_q.ndim == 1:
            rel_q = rel_q[None, :]
        q_packed = self._pack_bits(rel_q)  # (Q, n_bits // 8)
        # Fast vectorized XOR + LUT popcount -> Hamming similarity in [0, n_bits]
        xor_bytes = np.bitwise_xor(q_packed[:, None, :], self._stored_packed[None, :, :])
        ham_dist = _POPCOUNT_LUT[xor_bytes].sum(axis=-1, dtype=np.int32)
        sim = (self.n_bits - ham_dist).astype(np.float64)
        k = min(int(top_k), sim.shape[1])
        idx = np.argsort(-sim, axis=1)[:, :k]
        scores = np.take_along_axis(sim, idx, axis=1)
        return AnchorHashSearchResult(indices=idx, scores=scores)

    def query_cosine(
        self,
        queries: np.ndarray,
        live_anchors: np.ndarray,
        *,
        top_k: int = 1,
    ) -> AnchorHashSearchResult:
        """Query the unmodified episodic table via exact cosine similarity in relational space."""
        if self._stored_rel is None:
            raise RuntimeError("Call build() before querying.")
        rel_q = gram_whitened_relational_keys(queries, live_anchors, reg=self.reg, normalize_output=True)
        if rel_q.ndim == 1:
            rel_q = rel_q[None, :]
        sim = rel_q @ self._stored_rel.T
        k = min(int(top_k), sim.shape[1])
        idx = np.argsort(-sim, axis=1)[:, :k]
        scores = np.take_along_axis(sim, idx, axis=1)
        return AnchorHashSearchResult(indices=idx, scores=scores)


__all__ = [
    "AnchorHashSearchResult",
    "GramWhitenedAnchorHasher",
    "anchor_procrustes_transport",
    "gram_whitened_relational_keys",
]
