"""8-Channel Octonion (1 Dot + 7 Cross) Non-Commutative & Non-Associative Holographic Binding.

Complements HRR / cyclic-shift binding in :mod:`crystal_memory.proactive_consolidation`
with a pure-NumPy, zero-extra-metadata blockwise octonion geometric product on R^{8H}:

    (s1, v1) * (s2, v2) = (s1*s2 - v1 . v2,  s1*v2 + s2*v1 + v1 x_7 v2),

where ``v1 x_7 v2`` is the exact Fano-plane 7D cross product (the unique dimension-preserving
cross product above 3D, by Hurwitz's theorem).

Four exact algebraic properties make this uniquely powerful for symbolic & relational memory:
  1. **Exact norm preservation (Hurwitz / Lagrange):** ``||a * b|| == ||a|| * ||b||`` per 8D block
     at every angle (dot covers alignment, 7D cross covers orthogonality: cos^2 + sin^2 == 1).
  2. **Order sensitivity (non-commutativity):** ``a * b != b * a`` because ``v1 x_7 v2 = -(v2 x_7 v1)``,
     so ``subject * object`` is strictly distinct from ``object * subject`` with zero shift tags.
  3. **Exact O(1) leaf peeling via Moufang alternativity:** even though octonions are non-associative,
     every 2-generated subalgebra is associative (Artin's theorem), so for block-unit vectors:
         conj(a) * (a * b) == b      and      (a * b) * conj(b) == a
     to machine precision (~1e-15).
  4. **Free parse-tree bracketing encoding (non-associativity):** because ``(a * b) * c != a * (b * c)``,
     right-peeling ``c`` cleanly recovers ``a * b`` ONLY for left-bracketed ``((a * b) * c)``,
     while left-peeling ``a`` cleanly recovers ``b * c`` ONLY for right-bracketed ``(a * (b * c))``!
     Neither HRR (commutative & associative) nor quaternions/matrices (associative) can distinguish
     tree bracketing inside a single flat fixed-width vector without extra structural tags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

# Standard oriented Fano-plane triples (i, j, k) with e_i * e_j = +e_k on imaginary axes 0..6
FANO_TRIPLES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 3, 4),
    (0, 6, 5),
    (1, 3, 5),
    (1, 4, 6),
    (2, 3, 6),
    (2, 5, 4),
)


def _build_fano_tensor() -> np.ndarray:
    """Exact totally-antisymmetric 7x7x7 Fano structure constant tensor phi_{ijk}."""
    C = np.zeros((7, 7, 7), dtype=np.float64)
    for i, j, k in FANO_TRIPLES:
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            C[a, b, c] = 1.0
        for a, b, c in ((j, i, k), (k, j, i), (i, k, j)):
            C[a, b, c] = -1.0
    return C


FANO_STRUCTURE_TENSOR: np.ndarray = _build_fano_tensor()


def _check_octonion_dim(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] % 8 != 0:
        raise ValueError(f"Last dimension must be a multiple of 8, got shape {a.shape}")
    return a


def normalize_octonion_blocks(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize each 8D octonion block to unit norm (required for exact Moufang O(1) unbinding)."""
    a = _check_octonion_dim(x)
    blocks = a.reshape(*a.shape[:-1], -1, 8)
    norms = np.maximum(np.linalg.norm(blocks, axis=-1, keepdims=True), eps)
    return (blocks / norms).reshape(a.shape)


def random_unit_octonion_vector(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a block-unit vector in R^{dim} (dim % 8 == 0) scaled so global norm is 1."""
    if dim <= 0 or dim % 8 != 0:
        raise ValueError(f"dim must be a positive multiple of 8, got {dim}")
    raw = rng.standard_normal(dim)
    return normalize_octonion_blocks(raw)


def octonion_cross_7d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact vectorized Fano-plane 7D cross product u x_7 v for arrays [..., 7].

    Satisfies:
      - Antisymmetry: u x_7 v == -(v x_7 u)
      - Orthogonality: (u x_7 v) . u == 0 and (u x_7 v) . v == 0
      - Lagrange identity: ||u x_7 v||^2 == ||u||^2 ||v||^2 - (u . v)^2
      - Cyclic triple product: (u x_7 v) . w == (w x_7 u) . v
    """
    ua = np.asarray(u, dtype=np.float64)
    va = np.asarray(v, dtype=np.float64)
    if ua.shape[-1] != 7 or va.shape[-1] != 7:
        raise ValueError(f"Expected trailing dim 7, got {ua.shape} and {va.shape}")
    # Direct unrolled 7-component Fano formula (fast, zero intermediate 7x7x7 broadcast!)
    u0, u1, u2, u3, u4, u5, u6 = [ua[..., i] for i in range(7)]
    v0, v1, v2, v3, v4, v5, v6 = [va[..., i] for i in range(7)]
    out = np.empty(np.broadcast_shapes(ua.shape, va.shape), dtype=np.float64)
    # Using FANO_TRIPLES: (0,1,2), (0,3,4), (0,6,5), (1,3,5), (1,4,6), (2,3,6), (2,5,4)
    out[..., 0] = (u1 * v2 - u2 * v1) + (u3 * v4 - u4 * v3) + (u6 * v5 - u5 * v6)
    out[..., 1] = (u2 * v0 - u0 * v2) + (u3 * v5 - u5 * v3) + (u4 * v6 - u6 * v4)
    out[..., 2] = (u0 * v1 - u1 * v0) + (u3 * v6 - u6 * v3) + (u5 * v4 - u4 * v5)
    out[..., 3] = (u4 * v0 - u0 * v4) + (u5 * v1 - u1 * v5) + (u6 * v2 - u2 * v6)
    out[..., 4] = (u0 * v3 - u3 * v0) + (u6 * v1 - u1 * v6) + (u2 * v5 - u5 * v2)
    out[..., 5] = (u0 * v6 - u6 * v0) + (u1 * v3 - u3 * v1) + (u4 * v2 - u2 * v4)
    out[..., 6] = (u5 * v0 - u0 * v5) + (u1 * v4 - u4 * v1) + (u2 * v3 - u3 * v2)
    return out


def conj_octonion(x: np.ndarray) -> np.ndarray:
    """Blockwise octonion conjugate (s, v) -> (s, -v) on [..., 8H]. Exact inverse for block-unit vectors."""
    a = _check_octonion_dim(x)
    blocks = a.reshape(*a.shape[:-1], -1, 8).copy()
    blocks[..., 1:] = -blocks[..., 1:]
    return blocks.reshape(a.shape)


def bind_octonion(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Blockwise 8D octonion geometric product (1 dot + 7 cross) on [..., 8H]."""
    aa = _check_octonion_dim(a)
    bb = _check_octonion_dim(b)
    pa = aa.reshape(*aa.shape[:-1], -1, 8)
    pb = bb.reshape(*bb.shape[:-1], -1, 8)
    s1, v1 = pa[..., :1], pa[..., 1:]
    s2, v2 = pb[..., :1], pb[..., 1:]
    dot = np.sum(v1 * v2, axis=-1, keepdims=True)
    s = s1 * s2 - dot
    v = s1 * v2 + s2 * v1 + octonion_cross_7d(v1, v2)
    out = np.concatenate([s, v], axis=-1)
    return out.reshape(np.broadcast_shapes(aa.shape, bb.shape))


def unbind_octonion_left(a: np.ndarray, bound: np.ndarray) -> np.ndarray:
    """Exact O(1) left-unbinding: conj(a) * (a * b) == b for block-unit `a` (Moufang alternativity)."""
    return bind_octonion(conj_octonion(a), bound)


def unbind_octonion_right(bound: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact O(1) right-unbinding: (a * b) * conj(b) == a for block-unit `b` (Moufang alternativity)."""
    return bind_octonion(bound, conj_octonion(b))


def octonion_associator(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact octonion associator [a, b, c] = (a * b) * c - a * (b * c) (zero iff associative)."""
    return bind_octonion(bind_octonion(a, b), c) - bind_octonion(a, bind_octonion(b, c))


def block_cosine(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Standard cosine similarity between two flat vectors."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    denom = max(float(np.linalg.norm(xa) * np.linalg.norm(ya)), eps)
    return float(np.dot(xa, ya) / denom)


@dataclass(frozen=True)
class TreeBracketDecodeResult:
    """Result of decoding parse-tree bracketing ((a*b)*c) vs (a*(b*c)) from a flat octonion vector."""

    predicted_bracketing: Literal["left", "right"]
    left_peel_score: float    # cos(conj(a) * vec, b * c)  -> ~1.0 if right-bracketed a*(b*c)
    right_peel_score: float   # cos(vec * conj(c), a * b)  -> ~1.0 if left-bracketed (a*b)*c
    margin: float


class OctonionRelationalMemory:
    """Zero-tag non-commutative & non-associative holographic memory using 8D octonion (1 dot + 7 cross) binding.

    Stores arbitrary role-ordered pairs ``a * b`` and binary syntax trees ``((a*b)*c)`` vs ``(a*(b*c))``
    in a single fixed-width ``dim``-dimensional vector (``dim % 8 == 0``) with ZERO extra shift or position metadata.
    """

    def __init__(self, dim: int = 256, seed: int = 1575) -> None:
        if dim <= 0 or dim % 8 != 0:
            raise ValueError(f"dim must be a positive multiple of 8, got {dim}")
        self.dim = dim
        self._rng = np.random.default_rng(seed)
        self._vocab: Dict[str, np.ndarray] = {}
        self._trace = np.zeros(dim, dtype=np.float64)
        self._n_items = 0

    def get_symbol(self, name: str) -> np.ndarray:
        if name not in self._vocab:
            self._vocab[name] = random_unit_octonion_vector(self.dim, self._rng)
        return self._vocab[name]

    def encode_pair(self, left: str, right: str) -> np.ndarray:
        return bind_octonion(self.get_symbol(left), self.get_symbol(right))

    def encode_tree(self, a: str, b: str, c: str, bracketing: Literal["left", "right"]) -> np.ndarray:
        ea, eb, ec = self.get_symbol(a), self.get_symbol(b), self.get_symbol(c)
        if bracketing == "left":
            return bind_octonion(bind_octonion(ea, eb), ec)
        if bracketing == "right":
            return bind_octonion(ea, bind_octonion(eb, ec))
        raise ValueError(f"bracketing must be 'left' or 'right', got {bracketing!r}")

    def store_vector(self, vec: np.ndarray) -> None:
        self._trace = self._trace + np.asarray(vec, dtype=np.float64)
        self._n_items += 1

    def store_pair(self, left: str, right: str) -> np.ndarray:
        v = self.encode_pair(left, right)
        self.store_vector(v)
        return v

    def store_tree(self, a: str, b: str, c: str, bracketing: Literal["left", "right"]) -> np.ndarray:
        v = self.encode_tree(a, b, c, bracketing)
        self.store_vector(v)
        return v

    def query_right_partner(self, left: str, memory_vec: Optional[np.ndarray] = None) -> Tuple[str, float]:
        """Given left symbol `left`, unbind from the left to recover its right partner `right`."""
        mem = self._trace if memory_vec is None else np.asarray(memory_vec, dtype=np.float64)
        cand = unbind_octonion_left(self.get_symbol(left), mem)
        best_name, best_sim = "", -2.0
        for name, vec in self._vocab.items():
            sim = block_cosine(cand, vec)
            if sim > best_sim:
                best_sim = sim
                best_name = name
        return best_name, best_sim

    def query_left_partner(self, right: str, memory_vec: Optional[np.ndarray] = None) -> Tuple[str, float]:
        """Given right symbol `right`, unbind from the right to recover its left partner `left`."""
        mem = self._trace if memory_vec is None else np.asarray(memory_vec, dtype=np.float64)
        cand = unbind_octonion_right(mem, self.get_symbol(right))
        best_name, best_sim = "", -2.0
        for name, vec in self._vocab.items():
            sim = block_cosine(cand, vec)
            if sim > best_sim:
                best_sim = sim
                best_name = name
        return best_name, best_sim

    def decode_tree_bracketing(
        self,
        a: str,
        b: str,
        c: str,
        memory_vec: Optional[np.ndarray] = None,
    ) -> TreeBracketDecodeResult:
        """Read out whether (a, b, c) was stored as left-bracketed ((a*b)*c) or right-bracketed (a*(b*c))."""
        mem = self._trace if memory_vec is None else np.asarray(memory_vec, dtype=np.float64)
        ea, eb, ec = self.get_symbol(a), self.get_symbol(b), self.get_symbol(c)
        ab = bind_octonion(ea, eb)
        bc = bind_octonion(eb, ec)
        right_peel = block_cosine(unbind_octonion_right(mem, ec), ab)
        left_peel = block_cosine(unbind_octonion_left(ea, mem), bc)
        pred: Literal["left", "right"] = "left" if right_peel >= left_peel else "right"
        return TreeBracketDecodeResult(
            predicted_bracketing=pred,
            left_peel_score=left_peel,
            right_peel_score=right_peel,
            margin=abs(right_peel - left_peel),
        )


__all__ = [
    "FANO_STRUCTURE_TENSOR",
    "FANO_TRIPLES",
    "OctonionRelationalMemory",
    "TreeBracketDecodeResult",
    "bind_octonion",
    "block_cosine",
    "conj_octonion",
    "normalize_octonion_blocks",
    "octonion_associator",
    "octonion_cross_7d",
    "random_unit_octonion_vector",
    "unbind_octonion_left",
    "unbind_octonion_right",
]
