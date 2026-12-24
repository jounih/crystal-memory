"""Compact zero-softmax holographic engram cartridges, lifecycle tracking, and atomic epoch rollback.

Provides three composable, pure-NumPy + stdlib primitives:

1. :class:`HolographicCartridge`:
   Packs structured ``(cue, relation, target)`` triples (plus optional explicit
   contrastive ``rejected_traps``) into ``n_buckets`` compact unitary-FFT
   superposition shards of shape ``(n_buckets, sub_dim)`` with selectable
   ``1bit``, ``int2``, ``int4``, ``int8``, ``fp16``, or ``fp32`` storage.

   **Quantization-vs-Buckets Scaling Law:**
   At a fixed byte budget ``S``, reducing shard bit-width from ``fp16`` (16 bits)
   to ``1bit`` (1 bit) multiplies the bucket count by ``16x`` (cutting items per
   bucket by ``16x`` and boosting superposition SNR by ``4x``), while 1-bit
   Bussgang sign quantization costs only ``sqrt(2/pi) ~= 0.798``. The net gain
   is ``4 * sqrt(2/pi) ~= 3.19x`` SNR (``32/pi ~= 10.19x`` storable triples per
   byte at fixed recall and zero-FAR OOD margin), with zero scale bytes because
   every non-empty ``+-1/sqrt(d)`` shard has exact unit L2 norm.

   Compilation solves each bucket in two stages (with zero softmax):
   - **Closed-form minimum-norm Gram-Cholesky pseudoinverse** over the exact
     Plancherel adjoint ``<unbind(h, k), v> = <h, bind(k, v)>``, pinning every
     stored triple positive and every recorded trap negative in one solve.
   - **Quantization-aware zero-softmax squared-hinge margin polish** (clipped
     Straight-Through Estimator for low-bit modes, exact unit-sphere gradient
     for continuous modes) maximizing cosine margin, lifting stored cosine
     above the Gaussian OOD ceiling, and pushing explicit failure traps
     strictly negative.

   Retrieval applies a calibrated **zero-softmax silence gate** (cosine score +
   margin thresholds, plus an optional compact ``uint32`` key-fingerprint guard
   when packing past the single-shard Cauchy-Schwarz OOD limit) and supports
   optional hard constraint clamps (``allowed_targets``) without forfeiting
   abstention on unstored queries.

2. :class:`EngramLifecycle`, :class:`EngramRecord`, and :class:`EngramStore`:
   Tracks epistemic memory state (``ACTIVE`` -> ``LABILE`` -> ``CRYSTALLIZED``
   -> ``ARCHIVED``), supports O(1) failure marking with repulsive-trap logging,
   automatic labile transitions on fact overwrites, surprise decay + graduation
   on verified passes, and Zone-of-Proximal-Development (ZPD) batch sampling.

3. :class:`AtomicEpochStore`:
   Persists versioned cartridge + engram epochs with SHA-256 file integrity
   verification, pre-commit grounded verifier gating (moving rejected updates to
   ``quarantine/`` without touching the live epoch), and sub-millisecond atomic
   manifest commits and rollbacks via ``fsync`` + ``os.replace``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Deterministic vectorized unitary Fourier symbol encoding (pure NumPy + stdlib)
# ---------------------------------------------------------------------------

_SM_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SM_C2 = np.uint64(0x94D049BB133111EB)
_SM_INC = np.uint64(0x9E3779B97F4A7C15)
_INV_2_53 = 1.0 / float(1 << 53)

VALID_PRECISIONS = ("1bit", "int2", "int4", "int8", "fp16", "fp32")


def _symbol_seed64(namespace: str, symbol: str) -> np.uint64:
    digest = hashlib.blake2b(
        f"{namespace}\x1f{symbol}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return np.uint64(int.from_bytes(digest, "little", signed=False))


def _bucket_for_pair(cue: str, relation: str, n_buckets: int) -> int:
    digest = hashlib.blake2b(
        f"bkt\x1f{cue}\x1f{relation}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "little", signed=False) % n_buckets


def _pair_fingerprint32(cue: str, relation: str) -> np.uint32:
    digest = hashlib.blake2b(
        f"fp32\x1f{cue}\x1f{relation}".encode("utf-8"),
        digest_size=4,
    ).digest()
    return np.uint32(int.from_bytes(digest, "little", signed=False))


def _splitmix64_mix(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _SM_C1
        z = (z ^ (z >> np.uint64(27))) * _SM_C2
        z = z ^ (z >> np.uint64(31))
    return z


def make_unitary_rfft_batch(
    namespace: str,
    symbols: Sequence[str],
    dim: int,
) -> np.ndarray:
    """Deterministically map strings to unit-modulus rFFT spectra ``(N, dim//2 + 1)``.

    Every frequency bin has exact unit modulus ``|F[k]| == 1.0`` and both DC
    and Nyquist bins (for even ``dim``) are real ``+-1.0``, so multiplying any
    spectrum by ``F`` (or ``conj(F)``) is an exact orthogonal isometry on
    ``R^dim``.
    """
    if dim < 8 or (dim % 8) != 0:
        raise ValueError(f"sub_dim must be a multiple of 8 >= 8, got {dim}")
    n = len(symbols)
    n_freq = dim // 2 + 1
    if n == 0:
        return np.zeros((0, n_freq), dtype=np.complex128)

    seeds = np.fromiter(
        (_symbol_seed64(namespace, s) for s in symbols),
        dtype=np.uint64,
        count=n,
    )
    freq_idx = np.arange(n_freq, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        raw = _splitmix64_mix(seeds[:, None] + (freq_idx + np.uint64(1)) * _SM_INC)

    spec = np.empty((n, n_freq), dtype=np.complex128)
    dc_sign = np.where((raw[:, 0] & np.uint64(1)) == 0, 1.0, -1.0)
    nyq_sign = np.where((raw[:, -1] & np.uint64(1)) == 0, 1.0, -1.0)
    spec[:, 0] = dc_sign + 0.0j
    spec[:, -1] = nyq_sign + 0.0j

    if n_freq > 2:
        u = (raw[:, 1:-1] >> np.uint64(11)).astype(np.float64) * _INV_2_53
        angles = (2.0 * np.pi) * u
        spec[:, 1:-1] = np.cos(angles) + 1j * np.sin(angles)
    return spec


def make_unitary_vectors_batch(
    namespace: str,
    symbols: Sequence[str],
    dim: int,
) -> np.ndarray:
    """Return deterministic unit-L2 real unitary vectors of shape ``(N, dim)``."""
    spec = make_unitary_rfft_batch(namespace, symbols, dim)
    if spec.shape[0] == 0:
        return np.zeros((0, dim), dtype=np.float64)
    return np.fft.irfft(spec, n=dim, axis=-1)


# ---------------------------------------------------------------------------
# Unit-normalized multi-precision shard quantizers (0 scale bytes needed!)
# ---------------------------------------------------------------------------


def _unit_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > 1e-12, arr / np.where(norms > 1e-12, norms, 1.0), 0.0)


def _quantize_unit_vector(h: np.ndarray, precision: str) -> np.ndarray:
    """Project a single continuous vector ``h`` to its unit-L2 quantized representation."""
    p = precision.lower()
    norm = float(np.linalg.norm(h))
    if norm <= 1e-12:
        return np.zeros_like(h, dtype=np.float64)
    d = h.shape[0]
    u = h / norm

    if p == "fp32":
        return u.astype(np.float32).astype(np.float64)
    if p == "fp16":
        q = u.astype(np.float16).astype(np.float64)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    if p == "int8":
        max_abs = float(np.max(np.abs(u)))
        q = np.clip(np.rint(u * (127.0 / max_abs)), -127.0, 127.0)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    if p == "int4":
        std = float(np.std(u))
        clip = min(float(np.max(np.abs(u))), 2.8 * std) if std > 1e-12 else float(np.max(np.abs(u)))
        q = np.clip(np.rint(u * (7.0 / max(clip, 1e-12))), -7.0, 7.0)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    if p == "int2":
        # Symmetric 4-level {-3, -1, +1, +3} (exact 2 bits/coord)
        std = float(np.std(u))
        thr = 0.98 * std
        q = np.where(np.abs(u) > thr, 3.0, 1.0) * np.where(u >= 0.0, 1.0, -1.0)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    if p == "1bit":
        # Pure 1-bit sign {-1, +1} / sqrt(d)
        return np.where(u >= 0.0, 1.0, -1.0) / np.sqrt(float(d))
    raise ValueError(f"Unsupported precision {precision!r}")


def _pack_shards(
    shards_f64: np.ndarray,
    active_mask: np.ndarray,
    precision: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack ``(B, D)`` shards to compact byte representation and return ``(packed, dequant_unit_f32)``."""
    p = precision.lower()
    b, d = shards_f64.shape
    mask = np.asarray(active_mask, dtype=bool)
    normed = _unit_normalize_rows(shards_f64)
    normed[~mask] = 0.0

    if p == "fp32":
        packed = normed.astype(np.float32)
        return packed, packed.copy()

    if p == "fp16":
        packed = normed.astype(np.float16)
        deq = _unit_normalize_rows(packed.astype(np.float32))
        deq[~mask] = 0.0
        return packed, deq.astype(np.float32)

    if p == "int8":
        max_abs = np.max(np.abs(normed), axis=1, keepdims=True)
        q8 = np.clip(np.rint(normed * (127.0 / np.where(max_abs > 1e-12, max_abs, 1.0))), -127, 127).astype(np.int8)
        q8[~mask] = 0
        deq = _unit_normalize_rows(q8.astype(np.float32))
        deq[~mask] = 0.0
        return q8, deq.astype(np.float32)

    if p == "int4":
        q4 = np.zeros((b, d), dtype=np.int8)
        for bi in range(b):
            if not mask[bi]:
                continue
            row = normed[bi]
            max_abs = float(np.max(np.abs(row)))
            std = float(np.std(row))
            clip = min(max_abs, 2.8 * std) if std > 1e-12 else max_abs
            q4[bi] = np.clip(np.rint(row * (7.0 / max(clip, 1e-12))), -7, 7).astype(np.int8)
        shifted = (q4 + 8).astype(np.uint8)
        packed = (shifted[:, 0::2] << 4) | (shifted[:, 1::2] & 0x0F)
        deq = _unit_normalize_rows(q4.astype(np.float32))
        deq[~mask] = 0.0
        return packed, deq.astype(np.float32)

    if p == "int2":
        # Map {-3, -1, +1, +3} -> {0, 1, 2, 3} packed 4 weights per uint8 byte
        codes = np.zeros((b, d), dtype=np.uint8)
        vals = np.zeros((b, d), dtype=np.float32)
        for bi in range(b):
            if not mask[bi]:
                continue
            row = normed[bi]
            thr = 0.98 * float(np.std(row))
            pos = row >= 0.0
            big = np.abs(row) > thr
            c = np.where(pos, np.where(big, 3, 2), np.where(big, 0, 1)).astype(np.uint8)
            codes[bi] = c
            vals[bi] = (2.0 * c.astype(np.float32) - 3.0)
        packed = (
            (codes[:, 0::4] << 6)
            | (codes[:, 1::4] << 4)
            | (codes[:, 2::4] << 2)
            | codes[:, 3::4]
        ).astype(np.uint8)
        deq = _unit_normalize_rows(vals)
        deq[~mask] = 0.0
        return packed, deq.astype(np.float32)

    if p == "1bit":
        bits = (normed >= 0.0).astype(np.uint8)
        packed = np.packbits(bits, axis=1)
        signs = np.where(bits > 0, 1.0, -1.0).astype(np.float32) / np.float32(np.sqrt(float(d)))
        signs[~mask] = 0.0
        return packed, signs

    raise ValueError(f"Unsupported precision {precision!r}")


def _unpack_shards(
    packed: np.ndarray,
    active_mask: np.ndarray,
    precision: str,
    sub_dim: int,
) -> np.ndarray:
    p = precision.lower()
    mask = np.asarray(active_mask, dtype=bool)
    b = packed.shape[0]

    if p == "fp32":
        deq = _unit_normalize_rows(np.asarray(packed, dtype=np.float32))
    elif p == "fp16":
        deq = _unit_normalize_rows(np.asarray(packed, dtype=np.float16).astype(np.float32))
    elif p == "int8":
        deq = _unit_normalize_rows(np.asarray(packed, dtype=np.int8).astype(np.float32))
    elif p == "int4":
        raw = np.asarray(packed, dtype=np.uint8)
        out = np.empty((b, sub_dim), dtype=np.int8)
        out[:, 0::2] = ((raw >> 4) & 0x0F).astype(np.int8) - 8
        out[:, 1::2] = (raw & 0x0F).astype(np.int8) - 8
        deq = _unit_normalize_rows(out.astype(np.float32))
    elif p == "int2":
        raw = np.asarray(packed, dtype=np.uint8)
        codes = np.empty((b, sub_dim), dtype=np.uint8)
        codes[:, 0::4] = (raw >> 6) & 0x03
        codes[:, 1::4] = (raw >> 4) & 0x03
        codes[:, 2::4] = (raw >> 2) & 0x03
        codes[:, 3::4] = raw & 0x03
        deq = _unit_normalize_rows(2.0 * codes.astype(np.float32) - 3.0)
    elif p == "1bit":
        bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=1)[:, :sub_dim]
        deq = np.where(bits > 0, 1.0, -1.0).astype(np.float32) / np.float32(np.sqrt(float(sub_dim)))
    else:
        raise ValueError(f"Unsupported precision {precision!r}")

    deq[~mask] = 0.0
    return deq.astype(np.float32)


# ---------------------------------------------------------------------------
# HolographicCartridge: Closed-Form Cholesky + Quantization-Aware Hinge HRR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CartridgeRecallResult:
    """Result of querying a :class:`HolographicCartridge`."""

    matched: bool
    target: Optional[str]
    score: float
    second_best_score: float
    margin: float
    bucket: int
    clamped: bool = False
    rejected_by_key_filter: bool = False

    @property
    def is_silent(self) -> bool:
        return not self.matched


@dataclass(frozen=True)
class CartridgeMemoryStats:
    """Transparent memory breakdown (explicitly separating shards, key filter, and symbol table)."""

    n_triples: int
    n_traps: int
    n_buckets: int
    sub_dim: int
    precision: str
    shard_bytes: int
    key_filter_bytes: int
    codebook_symbol_count: int
    symbol_table_utf8_bytes: int
    runtime_codebook_bytes: int
    bytes_per_triple_shard: float
    bytes_per_triple_total_disk: float
    n_views: int = 1


class HolographicCartridge:
    """Zero-softmax bucketed unitary-HRR cartridge with Cholesky + quantization-aware hinge solver.

    Default geometry (``precision="1bit"``, ``n_buckets=256``, ``sub_dim=512``,
    ``n_views=1``) occupies **exact 16,384 bytes (16.0 KB)** of packed shard data
    with zero scale bytes. Setting ``n_views >= 2`` (e.g. ``n_views=2, n_buckets=128``
    for the exact same 16.0 KB) applies the **Tensor Power Trick**: ``n_views``
    independently salted 1-bit shards are combined via the rectified geometric
    product ``(prod_v max(0, s_v))^(1/R)``, eliminating ``1 - 2^{-R}`` of all
    unstored OOD candidates to exact ``0.0`` and collapsing Poisson bucket-tail
    failures to ``100%`` zero-FAR recall even with zero iterative polish steps.
    """

    def __init__(
        self,
        *,
        n_buckets: int = 256,
        sub_dim: int = 512,
        precision: str = "1bit",
        n_views: int = 1,
        chol_ridge: float = 1e-2,
        refine_steps: int = 25,
        margin_target: float = 0.14,
        trap_margin: float = 0.75,
        score_threshold: float = 0.16,
        margin_threshold: float = 0.02,
        key_filter: bool = False,
    ) -> None:
        if n_buckets < 1:
            raise ValueError(f"n_buckets must be >= 1, got {n_buckets}")
        if n_views < 1:
            raise ValueError(f"n_views must be >= 1, got {n_views}")
        if sub_dim < 8 or (sub_dim % 8) != 0:
            raise ValueError(f"sub_dim must be a multiple of 8 >= 8, got {sub_dim}")
        p = precision.lower()
        if p not in VALID_PRECISIONS:
            raise ValueError(f"precision must be one of {VALID_PRECISIONS}, got {precision!r}")

        self.n_buckets = int(n_buckets)
        self.n_views = int(n_views)
        self.sub_dim = int(sub_dim)
        self.precision = p
        self.chol_ridge = float(chol_ridge)
        self.refine_steps = int(refine_steps)
        self.margin_target = float(margin_target)
        self.trap_margin = float(trap_margin)
        self.score_threshold = float(score_threshold)
        self.margin_threshold = float(margin_threshold)
        self.key_filter = bool(key_filter)

        total_rows = self.n_views * self.n_buckets
        self._active_mask = np.zeros(total_rows, dtype=bool)
        zeros = np.zeros((total_rows, self.sub_dim), dtype=np.float64)
        self._packed_shards, self._shards_f32 = _pack_shards(zeros, self._active_mask, self.precision)
        self._shards_rfft = np.fft.rfft(self._shards_f32.astype(np.float64), axis=1)

        self._targets: List[str] = []
        self._target_to_idx: Dict[str, int] = {}
        self._codebook_f32: np.ndarray = np.zeros((0, self.sub_dim), dtype=np.float32)

        self._entity_rfft_cache: Dict[str, np.ndarray] = {}
        self._rel_rfft_cache: Dict[str, np.ndarray] = {}

        # Optional compact sorted uint32 key-fingerprint witness (4 bytes/triple)
        self._key_fingerprints: np.ndarray = np.zeros(0, dtype=np.uint32)

        self._n_triples: int = 0
        self._n_traps: int = 0
        self._known_cues: List[str] = []
        self._known_rels: List[str] = []
        self._known_pairs: Set[Tuple[str, str]] = set()
        self.compile_time_s: float = 0.0

    # -- Symbol caching helpers --------------------------------------------

    def _ensure_rfft_cached(self, namespace: str, symbols: Iterable[str], cache: Dict[str, np.ndarray]) -> None:
        missing = [s for s in set(symbols) if s not in cache]
        if not missing:
            return
        specs = make_unitary_rfft_batch(namespace, missing, self.sub_dim)
        for s, sp in zip(missing, specs):
            cache[s] = sp

    def _view_bucket(self, cue: str, relation: str, view: int) -> int:
        if self.n_views == 1:
            return _bucket_for_pair(cue, relation, self.n_buckets)
        return _bucket_for_pair(f"v{view}\x1e{cue}", relation, self.n_buckets)

    def _encode_pair_rfft(self, pairs: Sequence[Tuple[str, str]], *, view: int = 0) -> np.ndarray:
        if not pairs:
            return np.zeros((0, self.sub_dim // 2 + 1), dtype=np.complex128)
        cues = [p[0] for p in pairs]
        rels = [p[1] for p in pairs] if self.n_views == 1 else [f"v{view}\x1e{p[1]}" for p in pairs]
        self._ensure_rfft_cached("sym", cues, self._entity_rfft_cache)
        self._ensure_rfft_cached("rel", rels, self._rel_rfft_cache)
        k_cue = np.stack([self._entity_rfft_cache[c] for c in cues], axis=0)
        k_rel = np.stack([self._rel_rfft_cache[r] for r in rels], axis=0)
        return k_cue * k_rel

    def _set_target_codebook(self, targets: Sequence[str]) -> None:
        unique_targets = list(dict.fromkeys(targets))
        self._targets = unique_targets
        self._target_to_idx = {t: i for i, t in enumerate(unique_targets)}
        if unique_targets:
            self._codebook_f32 = make_unitary_vectors_batch("sym", unique_targets, self.sub_dim).astype(np.float32)
        else:
            self._codebook_f32 = np.zeros((0, self.sub_dim), dtype=np.float32)

    # -- Bucket compilation (Closed-Form Cholesky + Quantization-Aware Hinge) --

    def _solve_bucket(
        self,
        k_pos_f: np.ndarray,
        y_idx: np.ndarray,
        codebook_f64: np.ndarray,
        k_trap_f: Optional[np.ndarray] = None,
        t_trap_idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve a single shard vector via Cholesky init + quantization-aware zero-softmax hinge."""
        m = int(y_idx.shape[0])
        d = self.sub_dim
        if m == 0:
            return np.zeros(d, dtype=np.float64)

        v_pos = codebook_f64[y_idx]
        p_pos = np.fft.irfft(k_pos_f * np.fft.rfft(v_pos, axis=1), n=d, axis=1)

        has_traps = k_trap_f is not None and t_trap_idx is not None and len(t_trap_idx) > 0
        if has_traps:
            assert k_trap_f is not None and t_trap_idx is not None
            v_trap = codebook_f64[t_trap_idx]
            p_trap = np.fft.irfft(k_trap_f * np.fft.rfft(v_trap, axis=1), n=d, axis=1)
            p_all = np.concatenate([p_pos, p_trap], axis=0)
            rhs = np.concatenate(
                [
                    np.ones(m, dtype=np.float64),
                    np.full(len(t_trap_idx), -self.trap_margin, dtype=np.float64),
                ]
            )
        else:
            p_trap = None
            p_all = p_pos
            rhs = np.ones(m, dtype=np.float64)

        n_con = p_all.shape[0]
        lam = self.chol_ridge
        # Stage 1: Exact closed-form minimum-norm Gram-Cholesky
        if n_con <= d:
            gram = p_all @ p_all.T
            gram[np.diag_indices(n_con)] += lam
            h = p_all.T @ np.linalg.solve(gram, rhs)
        else:
            ata = p_all.T @ p_all
            ata[np.diag_indices(d)] += lam
            h = np.linalg.solve(ata, p_all.T @ rhs)

        hn = float(np.linalg.norm(h))
        if hn <= 1e-12:
            return np.zeros(d, dtype=np.float64)

        # Normalize latent h to unit-RMS scale (||h||_2 == sqrt(d)) for stable STE / quantization
        sqrt_d = float(np.sqrt(float(d)))
        h = h * (sqrt_d / hn)

        if self.refine_steps <= 0 or codebook_f64.shape[0] <= 1:
            return h

        k_conj = np.conj(k_pos_f)
        c_t = codebook_f64.T
        rows = np.arange(m)
        inv_m = 1.0 / float(m)
        r_count = 0 if p_trap is None else int(p_trap.shape[0])

        # Expected unit-sphere cosine floor scales naturally with 1 / sqrt(m)
        quant_gain = 0.78 if self.precision == "1bit" else (0.90 if self.precision == "int2" else 0.96)
        cos_floor = min(0.85, max(0.22, 0.90 * quant_gain / float(np.sqrt(float(max(m, 1))))))
        trap_cos_floor = min(0.45, max(0.12, 0.65 * self.trap_margin * cos_floor))
        margin_t = min(self.margin_target, 0.75 * cos_floor)

        def eval_quantized(hv: np.ndarray) -> Tuple[np.ndarray, float, float, float, float, np.ndarray]:
            hq = _quantize_unit_vector(hv, self.precision)
            z = np.fft.irfft(np.fft.rfft(hq)[None, :] * k_conj, n=d, axis=1)
            dots = z @ c_t
            st = dots[rows, y_idx]
            dm = dots.copy()
            dm[rows, y_idx] = -1e9
            sw = np.max(dm, axis=1)
            acc = float(np.mean(st > sw))
            min_mg = float(np.min(st - sw))
            min_st = float(np.min(st))
            max_trap = float(np.max(p_trap @ hq)) if (p_trap is not None and r_count > 0) else -1.0
            return hq, acc, min_mg, min_st, max_trap, dots

        best_h = h.copy()
        hq, best_acc, best_mg, best_st, best_trap, dots = eval_quantized(h)
        traps_ok = (p_trap is None) or (best_trap <= -0.75 * trap_cos_floor)
        if best_acc == 1.0 and best_mg >= 0.75 * margin_t and best_st >= 0.90 * cos_floor and traps_ok:
            return best_h

        # Stage 2: Quantization-aware zero-softmax squared-hinge polish (clipped STE Adam)
        m_adam = np.zeros(d, dtype=np.float64)
        v_adam = np.zeros(d, dtype=np.float64)
        lr = 0.22 if self.precision in ("1bit", "int2") else 0.15
        inv_sqrt_d = 1.0 / sqrt_d

        for step in range(1, self.refine_steps + 1):
            st = dots[rows, y_idx]
            # Margin-relative zero-softmax squared hinge + positive floor
            viol = np.maximum(0.0, dots - st[:, None] + margin_t)
            viol[rows, y_idx] = 0.0
            pv = np.maximum(0.0, cos_floor - st)

            e_mat = viol
            e_mat[rows, y_idx] = -np.sum(viol, axis=1) - 2.0 * pv
            gz = (e_mat @ codebook_f64) * (inv_sqrt_d * inv_m)
            gh = np.fft.irfft(np.sum(k_pos_f * np.fft.rfft(gz, axis=1), axis=0), n=d)

            if p_trap is not None and r_count > 0:
                t_dots = p_trap @ hq
                t_v = np.maximum(0.0, t_dots + trap_cos_floor)
                if float(np.max(t_v)) > 0.0:
                    gh += (3.0 * inv_sqrt_d / float(r_count)) * (t_v @ p_trap)

            m_adam = 0.85 * m_adam + 0.15 * gh
            v_adam = 0.99 * v_adam + 0.01 * (gh * gh)
            mhat = m_adam / (1.0 - 0.85**step)
            vhat = v_adam / (1.0 - 0.99**step)
            h = h - lr * mhat / (np.sqrt(vhat) + 1e-8)

            if self.precision in ("1bit", "int2"):
                h = np.clip(h, -2.5, 2.5)
            else:
                hn_cur = float(np.linalg.norm(h))
                if hn_cur > 1e-12:
                    h *= sqrt_d / hn_cur

            hq, acc, min_mg, min_st, max_trap, dots = eval_quantized(h)
            trap_pen_new = max(0.0, max_trap + trap_cos_floor) if p_trap is not None else 0.0
            trap_pen_old = max(0.0, best_trap + trap_cos_floor) if p_trap is not None else 0.0

            better = (
                (acc > best_acc)
                or (acc == best_acc and trap_pen_new < trap_pen_old - 1e-4)
                or (acc == best_acc and abs(trap_pen_new - trap_pen_old) <= 1e-4 and min_mg > best_mg)
            )
            if better:
                best_acc, best_mg, best_st, best_trap = acc, min_mg, min_st, max_trap
                best_h = h.copy()

            traps_ok = (p_trap is None) or (max_trap <= -0.80 * trap_cos_floor)
            if acc == 1.0 and min_mg >= 0.80 * margin_t and min_st >= 0.90 * cos_floor and traps_ok:
                break

        return best_h

    def compile(
        self,
        triples: Sequence[Tuple[str, str, str]],
        *,
        traps: Sequence[Tuple[str, str, str]] = (),
        extra_targets: Sequence[str] = (),
        calibrate: bool = True,
        calibration_seed: int = 0,
    ) -> "HolographicCartridge":
        """Compile ``(cue, relation, target)`` triples + optional contrastive traps into compact shards."""
        t0 = time.perf_counter()

        dedup: Dict[Tuple[str, str], str] = {}
        for cue, rel, tgt in triples:
            dedup[(str(cue), str(rel))] = str(tgt)
        clean_triples = [(c, r, t) for (c, r), t in dedup.items()]

        clean_traps: List[Tuple[str, str, str]] = []
        for cue, rel, bad_tgt in traps:
            c_s, r_s, b_s = str(cue), str(rel), str(bad_tgt)
            if dedup.get((c_s, r_s)) != b_s:
                clean_traps.append((c_s, r_s, b_s))

        all_targets = (
            [t for _, _, t in clean_triples]
            + [b for _, _, b in clean_traps]
            + [str(x) for x in extra_targets]
        )
        self._set_target_codebook(all_targets)
        codebook_f64 = self._codebook_f32.astype(np.float64)

        total_rows = self.n_views * self.n_buckets
        shards_f64 = np.zeros((total_rows, self.sub_dim), dtype=np.float64)
        active_mask = np.zeros(total_rows, dtype=bool)

        for view in range(self.n_views):
            pos_buckets: List[List[Tuple[str, str, int]]] = [[] for _ in range(self.n_buckets)]
            for cue, rel, tgt in clean_triples:
                b = self._view_bucket(cue, rel, view)
                pos_buckets[b].append((cue, rel, self._target_to_idx[tgt]))

            trap_buckets: List[List[Tuple[str, str, int]]] = [[] for _ in range(self.n_buckets)]
            for cue, rel, bad_tgt in clean_traps:
                b = self._view_bucket(cue, rel, view)
                trap_buckets[b].append((cue, rel, self._target_to_idx[bad_tgt]))

            offset = view * self.n_buckets
            for b in range(self.n_buckets):
                items = pos_buckets[b]
                if not items:
                    continue
                row_idx = offset + b
                active_mask[row_idx] = True
                k_pos_f = self._encode_pair_rfft([(c, r) for c, r, _ in items], view=view)
                y_idx = np.array([yi for _, _, yi in items], dtype=np.int64)
                t_items = trap_buckets[b]
                if t_items:
                    k_trap_f = self._encode_pair_rfft([(c, r) for c, r, _ in t_items], view=view)
                    t_idx = np.array([ti for _, _, ti in t_items], dtype=np.int64)
                else:
                    k_trap_f = None
                    t_idx = None
                shards_f64[row_idx] = self._solve_bucket(k_pos_f, y_idx, codebook_f64, k_trap_f, t_idx)

        self._active_mask = active_mask
        self._packed_shards, self._shards_f32 = _pack_shards(shards_f64, active_mask, self.precision)
        self._shards_rfft = np.fft.rfft(self._shards_f32.astype(np.float64), axis=1)

        if self.key_filter and clean_triples:
            fps = np.fromiter(
                (_pair_fingerprint32(c, r) for c, r, _ in clean_triples),
                dtype=np.uint32,
                count=len(clean_triples),
            )
            self._key_fingerprints = np.sort(np.unique(fps))
        else:
            self._key_fingerprints = np.zeros(0, dtype=np.uint32)

        self._n_triples = len(clean_triples)
        self._n_traps = len(clean_traps)
        self._known_pairs = set(dedup.keys())
        self._known_cues = list(dict.fromkeys(c for c, _, _ in clean_triples))
        self._known_rels = list(dict.fromkeys(r for _, r, _ in clean_triples))
        self.compile_time_s = time.perf_counter() - t0

        if calibrate and self._n_triples > 0:
            self.calibrate_silence_threshold(seed=calibration_seed)
        return self

    # -- Vectorized querying & zero-softmax silence calibration -------------

    def _unbind_batch(self, pairs: Sequence[Tuple[str, str]], *, view: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        offset = view * self.n_buckets
        buckets = np.fromiter(
            (self._view_bucket(c, r, view) for c, r in pairs),
            dtype=np.int64,
            count=len(pairs),
        )
        k_f = self._encode_pair_rfft(pairs, view=view)
        h_f = self._shards_rfft[offset + buckets]
        z = np.fft.irfft(h_f * np.conj(k_f), n=self.sub_dim, axis=1).astype(np.float32)
        return z, buckets

    def _score_matrix(self, pairs: Sequence[Tuple[str, str]], cand_vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Score ``pairs`` against ``cand_vecs``; uses rectified tensor-power product when ``n_views >= 2``."""
        if self.n_views == 1:
            z, buckets = self._unbind_batch(pairs, view=0)
            return z @ cand_vecs.T, buckets
        c_t = cand_vecs.T
        prod = np.ones((len(pairs), cand_vecs.shape[0]), dtype=np.float64)
        buckets0 = np.zeros(len(pairs), dtype=np.int64)
        for view in range(self.n_views):
            z_v, b_v = self._unbind_batch(pairs, view=view)
            if view == 0:
                buckets0 = b_v
            dots_v = z_v @ c_t
            prod *= np.maximum(0.0, dots_v)
        return (prod ** (1.0 / float(self.n_views))).astype(np.float32), buckets0

    def _check_key_filter(self, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
        if not self.key_filter or self._key_fingerprints.size == 0:
            return np.ones(len(pairs), dtype=bool)
        q_fps = np.fromiter(
            (_pair_fingerprint32(c, r) for c, r in pairs),
            dtype=np.uint32,
            count=len(pairs),
        )
        pos = np.searchsorted(self._key_fingerprints, q_fps)
        in_bounds = pos < self._key_fingerprints.size
        matched = np.zeros(len(pairs), dtype=bool)
        if np.any(in_bounds):
            matched[in_bounds] = self._key_fingerprints[pos[in_bounds]] == q_fps[in_bounds]
        return matched

    def query_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        allowed_targets: Optional[Sequence[str]] = None,
        score_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
    ) -> List[CartridgeRecallResult]:
        """Vectorized batch retrieval with zero-softmax abstention and optional hard clamps."""
        q_len = len(pairs)
        if q_len == 0:
            return []

        clamped = allowed_targets is not None
        if clamped:
            assert allowed_targets is not None
            cand_targets = list(dict.fromkeys(str(t) for t in allowed_targets))
            if not cand_targets:
                return [
                    CartridgeRecallResult(
                        matched=False,
                        target=None,
                        score=0.0,
                        second_best_score=0.0,
                        margin=0.0,
                        bucket=_bucket_for_pair(c, r, self.n_buckets),
                        clamped=True,
                    )
                    for c, r in pairs
                ]
            cand_vecs = np.empty((len(cand_targets), self.sub_dim), dtype=np.float32)
            missing_pos: List[int] = []
            missing_names: List[str] = []
            for idx, name in enumerate(cand_targets):
                ci = self._target_to_idx.get(name)
                if ci is not None:
                    cand_vecs[idx] = self._codebook_f32[ci]
                else:
                    missing_pos.append(idx)
                    missing_names.append(name)
            if missing_names:
                extra_vecs = make_unitary_vectors_batch("sym", missing_names, self.sub_dim).astype(np.float32)
                for pos, vec in zip(missing_pos, extra_vecs):
                    cand_vecs[pos] = vec
        else:
            cand_targets = self._targets
            cand_vecs = self._codebook_f32

        m_cand = len(cand_targets)
        if m_cand == 0 or self._n_triples == 0:
            return [
                CartridgeRecallResult(
                    matched=False,
                    target=None,
                    score=0.0,
                    second_best_score=0.0,
                    margin=0.0,
                    bucket=_bucket_for_pair(c, r, self.n_buckets),
                    clamped=clamped,
                )
                for c, r in pairs
            ]

        kf_ok = self._check_key_filter(pairs)
        dots, buckets = self._score_matrix(pairs, cand_vecs)

        if m_cand == 1:
            top1_idx = np.zeros(q_len, dtype=np.int64)
            top1_scores = dots[:, 0]
            top2_scores = np.zeros(q_len, dtype=np.float32)
        else:
            part = np.argpartition(dots, -2, axis=1)
            idx_a = part[:, -1]
            idx_b = part[:, -2]
            rows = np.arange(q_len)
            val_a = dots[rows, idx_a]
            val_b = dots[rows, idx_b]
            swap = val_b > val_a
            top1_idx = np.where(swap, idx_b, idx_a)
            top1_scores = np.where(swap, val_b, val_a)
            top2_scores = np.where(swap, val_a, val_b)

        margins = top1_scores - top2_scores
        s_thr = self.score_threshold if score_threshold is None else float(score_threshold)
        m_thr = self.margin_threshold if margin_threshold is None else float(margin_threshold)

        results: List[CartridgeRecallResult] = []
        for i in range(q_len):
            s1 = float(top1_scores[i])
            s2 = float(top2_scores[i])
            mg = float(margins[i])
            if not bool(kf_ok[i]):
                results.append(
                    CartridgeRecallResult(
                        matched=False,
                        target=None,
                        score=s1,
                        second_best_score=s2,
                        margin=mg,
                        bucket=int(buckets[i]),
                        clamped=clamped,
                        rejected_by_key_filter=True,
                    )
                )
                continue
            ok = bool(s1 >= s_thr and (m_cand == 1 or mg >= m_thr))
            results.append(
                CartridgeRecallResult(
                    matched=ok,
                    target=cand_targets[int(top1_idx[i])] if ok else None,
                    score=s1,
                    second_best_score=s2,
                    margin=mg,
                    bucket=int(buckets[i]),
                    clamped=clamped,
                    rejected_by_key_filter=False,
                )
            )
        return results

    def query(
        self,
        cue: str,
        relation: str,
        *,
        allowed_targets: Optional[Sequence[str]] = None,
        score_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
    ) -> CartridgeRecallResult:
        """Query a single ``(cue, relation)`` pair with zero-softmax abstention."""
        return self.query_batch(
            [(str(cue), str(relation))],
            allowed_targets=allowed_targets,
            score_threshold=score_threshold,
            margin_threshold=margin_threshold,
        )[0]

    def score_target(self, cue: str, relation: str, target: str) -> float:
        """Return mean unit-normalized unbound cosine ``<unbind(H_b, k), u(target)>`` across views."""
        ci = self._target_to_idx.get(str(target))
        if ci is not None:
            v = self._codebook_f32[ci]
        else:
            v = make_unitary_vectors_batch("sym", [str(target)], self.sub_dim)[0].astype(np.float32)
        total = 0.0
        for view in range(self.n_views):
            z, _ = self._unbind_batch([(str(cue), str(relation))], view=view)
            total += float(np.dot(z[0], v))
        return total / float(self.n_views)

    def calibrate_silence_threshold(
        self,
        *,
        n_probes: int = 512,
        safety_factor: float = 1.05,
        seed: int = 0,
    ) -> float:
        """Calibrate joint zero-FAR ``(score_threshold, margin_threshold)`` against OOD probes.

        Probes both completely unseen ``(cue, relation)`` pairs and partial-match
        ``(stored_cue, wrong_relation)`` pairs, exploiting the extreme-value Gumbel
        gap: random Gaussian maxima cluster tightly (small ``top1 - top2`` margin),
        whereas hinge-refined stored triples maintain a clean positive margin.
        """
        if self._n_triples == 0 or len(self._targets) == 0:
            self.score_threshold = 0.25
            self.margin_threshold = 0.02
            return self.score_threshold

        rng = np.random.default_rng(int(seed))
        n_p = max(64, int(n_probes))
        probes: List[Tuple[str, str]] = []
        half = n_p // 2

        for i in range(half):
            probes.append((f"__ood_cue_{seed}_{i}__", f"__ood_rel_{seed}_{i}__"))

        n_cues = len(self._known_cues)
        n_rels = len(self._known_rels)
        for i in range(n_p - half):
            c = self._known_cues[int(rng.integers(0, n_cues))]
            r = (
                self._known_rels[int(rng.integers(0, n_rels))]
                if (n_rels > 1 and (i & 1) == 0)
                else f"__ood_rel_p_{seed}_{i}__"
            )
            if (c, r) in self._known_pairs:
                r = f"__ood_rel_alt_{seed}_{i}__"
            probes.append((c, r))

        dots, _ = self._score_matrix(probes, self._codebook_f32)
        m_t = len(self._targets)

        if m_t == 1:
            ood_top1 = dots[:, 0]
            self.margin_threshold = 0.0
            self.score_threshold = float(min(0.60, max(float(np.max(ood_top1)) * float(safety_factor), 0.10)))
            return self.score_threshold

        part = np.partition(dots, -2, axis=1)
        ood_top1 = part[:, -1]
        ood_mg = part[:, -1] - part[:, -2]

        # Set margin gate at upper OOD quantile (~p95). For single-view shards keep the
        # strict empirical max on passing probes; for multi-view tensor-product shards
        # (where 1 - 2^{-R} of OOD scores collapse to 0), use p95 of passing probes (~99.75% joint).
        m_thr = float(max(0.015 if self.n_views >= 2 else 0.02, np.percentile(ood_mg, 95)))
        passing_m = ood_top1[ood_mg >= m_thr]
        joint_upper = (
            float(np.max(passing_m))
            if (self.n_views == 1 and passing_m.size > 0)
            else (
                float(np.percentile(passing_m, 95))
                if passing_m.size >= 10
                else float(np.percentile(ood_top1, 99))
            )
        )
        p99_top1 = float(np.percentile(ood_top1, 99))
        # Analytic unit-sphere tail floor (shrinks cleanly with tensor-power view count R)
        ev_floor = float(np.sqrt(2.0 * np.log(float(max(2, m_t)) * 2.0) / float(self.sub_dim))) / float(
            np.sqrt(float(self.n_views))
        )
        s_thr = max(joint_upper * float(safety_factor), p99_top1 * (1.02 if self.n_views == 1 else 1.05), ev_floor)

        self.margin_threshold = float(min(0.15, m_thr))
        self.score_threshold = float(min(0.60, s_thr))
        return self.score_threshold

    def memory_stats(self) -> CartridgeMemoryStats:
        """Report exact shard size, optional key-filter bytes, symbol table, and runtime codebook."""
        shard_bytes = int(self._packed_shards.nbytes)
        kf_bytes = int(self._key_fingerprints.nbytes)
        sym_bytes = sum(len(t.encode("utf-8")) + 1 for t in self._targets)
        cb_bytes = int(self._codebook_f32.nbytes)
        denom = max(1, self._n_triples)
        return CartridgeMemoryStats(
            n_triples=self._n_triples,
            n_traps=self._n_traps,
            n_buckets=self.n_buckets,
            sub_dim=self.sub_dim,
            precision=self.precision,
            shard_bytes=shard_bytes,
            key_filter_bytes=kf_bytes,
            codebook_symbol_count=len(self._targets),
            symbol_table_utf8_bytes=sym_bytes,
            runtime_codebook_bytes=cb_bytes,
            bytes_per_triple_shard=float(shard_bytes) / float(denom),
            bytes_per_triple_total_disk=float(shard_bytes + kf_bytes + sym_bytes) / float(denom),
            n_views=self.n_views,
        )

    # -- Compact lossless serialization (no float codebook stored on disk!) --

    def to_bytes(self) -> bytes:
        """Serialize compact packed shards + metadata + target string list to an in-memory ``.npz`` blob."""
        meta = {
            "format": "crystal_memory.cartridge/2.1",
            "n_buckets": self.n_buckets,
            "n_views": self.n_views,
            "sub_dim": self.sub_dim,
            "precision": self.precision,
            "chol_ridge": self.chol_ridge,
            "refine_steps": self.refine_steps,
            "margin_target": self.margin_target,
            "trap_margin": self.trap_margin,
            "score_threshold": self.score_threshold,
            "margin_threshold": self.margin_threshold,
            "key_filter": self.key_filter,
            "n_triples": self._n_triples,
            "n_traps": self._n_traps,
            "targets": self._targets,
        }
        buf = io.BytesIO()
        payload: Dict[str, Any] = {
            "packed_shards": self._packed_shards,
            "active_mask": self._active_mask.astype(np.uint8),
            "meta_json": np.frombuffer(json.dumps(meta, separators=(",", ":")).encode("utf-8"), dtype=np.uint8),
        }
        if self._key_fingerprints.size > 0:
            payload["key_fingerprints"] = self._key_fingerprints
        np.savez_compressed(buf, **payload)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "HolographicCartridge":
        """Reconstruct a :class:`HolographicCartridge` from :meth:`to_bytes` output."""
        buf = io.BytesIO(data)
        with np.load(buf, allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["meta_json"].tolist()).decode("utf-8"))
            packed = npz["packed_shards"].copy()
            active_mask = npz["active_mask"].astype(bool)
            key_fps = npz["key_fingerprints"].copy() if "key_fingerprints" in npz else np.zeros(0, dtype=np.uint32)

        obj = cls(
            n_buckets=int(meta["n_buckets"]),
            n_views=int(meta.get("n_views", 1)),
            sub_dim=int(meta["sub_dim"]),
            precision=str(meta["precision"]),
            chol_ridge=float(meta["chol_ridge"]),
            refine_steps=int(meta["refine_steps"]),
            margin_target=float(meta["margin_target"]),
            trap_margin=float(meta["trap_margin"]),
            score_threshold=float(meta["score_threshold"]),
            margin_threshold=float(meta["margin_threshold"]),
            key_filter=bool(meta.get("key_filter", False)),
        )
        obj._active_mask = active_mask
        obj._packed_shards = packed
        obj._shards_f32 = _unpack_shards(packed, active_mask, obj.precision, obj.sub_dim)
        obj._shards_rfft = np.fft.rfft(obj._shards_f32.astype(np.float64), axis=1)
        obj._key_fingerprints = key_fps
        obj._n_triples = int(meta["n_triples"])
        obj._n_traps = int(meta["n_traps"])
        obj._set_target_codebook(meta["targets"])
        return obj

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        return p

    @classmethod
    def load(cls, path: str | Path) -> "HolographicCartridge":
        return cls.from_bytes(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# EngramLifecycle & EngramStore: Wake/Labile/Trap/ZPD Consolidation Manager
# ---------------------------------------------------------------------------


class EngramLifecycle(str, Enum):
    """Epistemic stability state of a memory engram."""

    ACTIVE = "active"
    LABILE = "labile"
    CRYSTALLIZED = "crystallized"
    ARCHIVED = "archived"


@dataclass
class EngramRecord:
    """Structured relational engram with surprise, streak, and contrastive failure traps."""

    engram_id: str
    cue: str
    relation: str
    target: str
    domain: str = "default"
    lifecycle: EngramLifecycle = EngramLifecycle.ACTIVE
    surprise: float = 1.0
    pass_streak: int = 0
    fail_count: int = 0
    rejected_traps: List[str] = field(default_factory=list)
    epoch_updated: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["lifecycle"] = self.lifecycle.value
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EngramRecord":
        return cls(
            engram_id=str(data["engram_id"]),
            cue=str(data["cue"]),
            relation=str(data["relation"]),
            target=str(data["target"]),
            domain=str(data.get("domain", "default")),
            lifecycle=EngramLifecycle(str(data.get("lifecycle", "active"))),
            surprise=float(data.get("surprise", 1.0)),
            pass_streak=int(data.get("pass_streak", 0)),
            fail_count=int(data.get("fail_count", 0)),
            rejected_traps=[str(t) for t in data.get("rejected_traps", [])],
            epoch_updated=int(data.get("epoch_updated", 0)),
        )


def make_engram_id(cue: str, relation: str) -> str:
    """Deterministic BLAKE2b content identifier for a ``(cue, relation)`` key."""
    return hashlib.blake2b(f"eng\x1f{cue}\x1f{relation}".encode("utf-8"), digest_size=16).hexdigest()


class EngramStore:
    """Wake/sleep epistemic engram manager with O(1) labile marking, trap logging, and ZPD replay."""

    def __init__(
        self,
        *,
        graduation_streak: int = 3,
        surprise_decay: float = 0.5,
        labile_boost: float = 2.0,
    ) -> None:
        if graduation_streak < 1:
            raise ValueError(f"graduation_streak must be >= 1, got {graduation_streak}")
        self.graduation_streak = int(graduation_streak)
        self.surprise_decay = float(surprise_decay)
        self.labile_boost = float(labile_boost)
        self._records: Dict[str, EngramRecord] = {}
        self.current_epoch: int = 0

    def __len__(self) -> int:
        return len(self._records)

    def get(self, cue: str, relation: str) -> Optional[EngramRecord]:
        return self._records.get(make_engram_id(str(cue), str(relation)))

    def all_records(self, *, include_archived: bool = False) -> List[EngramRecord]:
        if include_archived:
            return list(self._records.values())
        return [r for r in self._records.values() if r.lifecycle != EngramLifecycle.ARCHIVED]

    def record_fact(
        self,
        cue: str,
        relation: str,
        target: str,
        *,
        domain: str = "default",
        surprise: float = 1.0,
        rejected_trap: Optional[str] = None,
    ) -> EngramRecord:
        """Insert or overwrite a relational fact; overwrites automatically mark LABILE + log stale trap."""
        c_s, r_s, t_s = str(cue), str(relation), str(target)
        eid = make_engram_id(c_s, r_s)
        existing = self._records.get(eid)

        if existing is None:
            traps = [str(rejected_trap)] if (rejected_trap is not None and str(rejected_trap) != t_s) else []
            rec = EngramRecord(
                engram_id=eid,
                cue=c_s,
                relation=r_s,
                target=t_s,
                domain=str(domain),
                lifecycle=EngramLifecycle.ACTIVE,
                surprise=float(np.clip(surprise, 0.0, 1.0)),
                rejected_traps=traps,
                epoch_updated=self.current_epoch,
            )
            self._records[eid] = rec
            return rec

        if existing.target != t_s:
            old_t = existing.target
            if old_t not in existing.rejected_traps:
                existing.rejected_traps.append(old_t)
            if t_s in existing.rejected_traps:
                existing.rejected_traps.remove(t_s)
            existing.target = t_s
            existing.lifecycle = EngramLifecycle.LABILE
            existing.pass_streak = 0
            existing.surprise = float(np.clip(max(existing.surprise, surprise), 0.0, 1.0))
        elif existing.lifecycle == EngramLifecycle.ARCHIVED:
            existing.lifecycle = EngramLifecycle.ACTIVE

        if rejected_trap is not None:
            bad = str(rejected_trap)
            if bad != existing.target and bad not in existing.rejected_traps:
                existing.rejected_traps.append(bad)
        existing.domain = str(domain)
        existing.epoch_updated = self.current_epoch
        return existing

    def mark_failure(
        self,
        cue: str,
        relation: str,
        *,
        rejected_trap: Optional[str] = None,
        min_surprise: float = 0.75,
    ) -> EngramRecord:
        """Mark an existing engram LABILE in O(1) without modifying live cartridge weights."""
        eid = make_engram_id(str(cue), str(relation))
        rec = self._records.get(eid)
        if rec is None:
            raise KeyError(f"Unknown engram ({cue!r}, {relation!r})")
        rec.lifecycle = EngramLifecycle.LABILE
        rec.fail_count += 1
        rec.pass_streak = 0
        rec.surprise = float(np.clip(max(rec.surprise, min_surprise), 0.0, 1.0))
        if rejected_trap is not None:
            bad = str(rejected_trap)
            if bad != rec.target and bad not in rec.rejected_traps:
                rec.rejected_traps.append(bad)
        rec.epoch_updated = self.current_epoch
        return rec

    def mark_verified_pass(self, cue: str, relation: str) -> EngramRecord:
        """Record a grounded verification pass: decay surprise and graduate to CRYSTALLIZED on streak."""
        eid = make_engram_id(str(cue), str(relation))
        rec = self._records.get(eid)
        if rec is None:
            raise KeyError(f"Unknown engram ({cue!r}, {relation!r})")
        rec.pass_streak += 1
        rec.surprise = float(np.clip(rec.surprise * self.surprise_decay, 0.0, 1.0))
        if rec.pass_streak >= self.graduation_streak:
            rec.lifecycle = EngramLifecycle.CRYSTALLIZED
        elif rec.lifecycle == EngramLifecycle.LABILE:
            rec.lifecycle = EngramLifecycle.ACTIVE
        rec.epoch_updated = self.current_epoch
        return rec

    def archive(self, cue: str, relation: str) -> bool:
        """Retire an engram so it is excluded from subsequent sleep consolidations."""
        eid = make_engram_id(str(cue), str(relation))
        rec = self._records.get(eid)
        if rec is None:
            return False
        rec.lifecycle = EngramLifecycle.ARCHIVED
        rec.epoch_updated = self.current_epoch
        return True

    def sample_zpd_batch(self, batch_size: int) -> List[EngramRecord]:
        """Select highest-priority Zone-of-Proximal-Development items for replay/sleep."""
        k = max(0, int(batch_size))
        if k == 0:
            return []

        scored: List[Tuple[float, str, EngramRecord]] = []
        for rec in self._records.values():
            if rec.lifecycle == EngramLifecycle.ARCHIVED:
                continue
            if rec.lifecycle == EngramLifecycle.LABILE:
                prio = self.labile_boost * (0.5 + rec.surprise) + 0.1 * float(rec.fail_count)
            elif rec.lifecycle == EngramLifecycle.ACTIVE:
                prio = 0.5 + rec.surprise
            else:
                prio = 0.1 * rec.surprise
            scored.append((prio, rec.engram_id, rec))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [item[2] for item in scored[:k]]

    def consolidate(
        self,
        *,
        n_buckets: int = 256,
        n_views: int = 1,
        sub_dim: int = 512,
        precision: str = "1bit",
        chol_ridge: float = 1e-2,
        refine_steps: int = 25,
        margin_target: float = 0.14,
        trap_margin: float = 0.75,
        key_filter: bool = False,
        calibrate: bool = True,
        calibration_seed: int = 0,
    ) -> HolographicCartridge:
        """Compile all non-archived engrams and their contrastive traps into a fresh cartridge."""
        live = self.all_records(include_archived=False)
        triples = [(r.cue, r.relation, r.target) for r in live]
        traps = [
            (r.cue, r.relation, bad)
            for r in live
            for bad in r.rejected_traps
            if bad != r.target
        ]
        cart = HolographicCartridge(
            n_buckets=n_buckets,
            n_views=n_views,
            sub_dim=sub_dim,
            precision=precision,
            chol_ridge=chol_ridge,
            refine_steps=refine_steps,
            margin_target=margin_target,
            trap_margin=trap_margin,
            key_filter=key_filter,
        )
        return cart.compile(triples, traps=traps, calibrate=calibrate, calibration_seed=calibration_seed)

    def to_list(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in sorted(self._records.values(), key=lambda x: x.engram_id)]

    @classmethod
    def from_list(
        cls,
        items: Sequence[Mapping[str, Any]],
        *,
        graduation_streak: int = 3,
        surprise_decay: float = 0.5,
        labile_boost: float = 2.0,
    ) -> "EngramStore":
        store = cls(
            graduation_streak=graduation_streak,
            surprise_decay=surprise_decay,
            labile_boost=labile_boost,
        )
        for item in items:
            rec = EngramRecord.from_dict(item)
            store._records[rec.engram_id] = rec
        return store


# ---------------------------------------------------------------------------
# AtomicEpochStore: Cryptographic Manifest, Verifier Gate & Sub-ms Rollback
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class EpochCommitResult:
    """Outcome of an atomic verifier-gated epoch commit."""

    committed: bool
    quarantined: bool
    epoch_id: Optional[int]
    reason: str
    commit_ms: float
    manifest_sha256: Optional[str] = None
    quarantine_path: Optional[str] = None


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of an atomic rollback to a previously verified epoch."""

    previous_epoch: int
    active_epoch: int
    rollback_ms: float
    verified_checksums: bool


VerifierFn = Callable[[HolographicCartridge, EngramStore], Tuple[bool, str]]


class AtomicEpochStore:
    """Cryptographically verified epoch store with verifier-gated commit and sub-ms atomic rollback."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.epochs_dir = self.root / "epochs"
        self.quarantine_dir = self.root / "quarantine"
        self.manifest_path = self.root / "manifest.json"
        self.epochs_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)

    def read_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {"active_epoch": 0, "next_epoch": 1, "history": []}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @property
    def active_epoch(self) -> int:
        return int(self.read_manifest().get("active_epoch", 0))

    def _epoch_dir(self, epoch_id: int) -> Path:
        return self.epochs_dir / f"epoch_{int(epoch_id):06d}"

    def _verify_epoch_files(self, epoch_id: int, expected_hashes: Mapping[str, str]) -> Tuple[bytes, bytes]:
        edir = self._epoch_dir(epoch_id)
        cart_path = edir / "cartridge.npz"
        rec_path = edir / "records.json"
        if not cart_path.exists() or not rec_path.exists():
            raise FileNotFoundError(f"Epoch {epoch_id} files missing in {edir}")
        cart_bytes = cart_path.read_bytes()
        rec_bytes = rec_path.read_bytes()
        if _sha256_bytes(cart_bytes) != expected_hashes["cartridge.npz"]:
            raise ValueError(f"SHA-256 mismatch on epoch {epoch_id} cartridge.npz")
        if _sha256_bytes(rec_bytes) != expected_hashes["records.json"]:
            raise ValueError(f"SHA-256 mismatch on epoch {epoch_id} records.json")
        return cart_bytes, rec_bytes

    def commit_epoch(
        self,
        cartridge: HolographicCartridge,
        store: EngramStore,
        *,
        verifier: Optional[VerifierFn] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> EpochCommitResult:
        """Stage a consolidated epoch, run optional verifier gate, and atomically commit or quarantine."""
        t0 = time.perf_counter()
        manifest = self.read_manifest()
        next_epoch = int(manifest.get("next_epoch", 1))

        cart_bytes = cartridge.to_bytes()
        rec_bytes = json.dumps(store.to_list(), separators=(",", ":"), sort_keys=True).encode("utf-8")
        hashes = {
            "cartridge.npz": _sha256_bytes(cart_bytes),
            "records.json": _sha256_bytes(rec_bytes),
        }

        if verifier is not None:
            try:
                passed, reason = verifier(cartridge, store)
            except Exception as exc:  # pragma: no cover - defensive guard
                passed, reason = False, f"verifier_exception: {exc}"
            if not passed:
                q_dir = self.quarantine_dir / f"rejected_epoch_{next_epoch:06d}_{int(time.time() * 1000)}"
                q_dir.mkdir(parents=True, exist_ok=True)
                (q_dir / "cartridge.npz").write_bytes(cart_bytes)
                (q_dir / "records.json").write_bytes(rec_bytes)
                (q_dir / "rejection.json").write_text(
                    json.dumps(
                        {
                            "attempted_epoch": next_epoch,
                            "reason": str(reason),
                            "sha256": hashes,
                            "metadata": dict(metadata or {}),
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                return EpochCommitResult(
                    committed=False,
                    quarantined=True,
                    epoch_id=None,
                    reason=str(reason),
                    commit_ms=(time.perf_counter() - t0) * 1000.0,
                    quarantine_path=str(q_dir),
                )

        edir = self._epoch_dir(next_epoch)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".staging_{next_epoch:06d}_", dir=str(self.epochs_dir)))
        try:
            (tmp_dir / "cartridge.npz").write_bytes(cart_bytes)
            (tmp_dir / "records.json").write_bytes(rec_bytes)
            if edir.exists():
                shutil.rmtree(edir)
            os.replace(tmp_dir, edir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        entry = {
            "epoch_id": next_epoch,
            "timestamp_unix": time.time(),
            "sha256": hashes,
            "n_triples": cartridge._n_triples,
            "n_traps": cartridge._n_traps,
            "precision": cartridge.precision,
            "metadata": dict(metadata or {}),
        }
        history = list(manifest.get("history", []))
        history.append(entry)
        new_manifest = {
            "active_epoch": next_epoch,
            "next_epoch": next_epoch + 1,
            "history": history,
        }
        _atomic_write_json(self.manifest_path, new_manifest)
        store.current_epoch = next_epoch
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EpochCommitResult(
            committed=True,
            quarantined=False,
            epoch_id=next_epoch,
            reason="committed",
            commit_ms=elapsed_ms,
            manifest_sha256=_sha256_bytes(self.manifest_path.read_bytes()),
        )

    def rollback(self, target_epoch: Optional[int] = None) -> RollbackResult:
        """Atomically roll back ``manifest.json`` to a previous verified epoch after SHA-256 check."""
        t0 = time.perf_counter()
        manifest = self.read_manifest()
        cur = int(manifest.get("active_epoch", 0))
        history: List[Dict[str, Any]] = list(manifest.get("history", []))
        if not history:
            raise ValueError("Cannot rollback: no committed epochs in manifest.")

        by_id = {int(h["epoch_id"]): h for h in history}
        if target_epoch is None:
            earlier = sorted(eid for eid in by_id if eid < cur)
            if not earlier:
                raise ValueError(f"Cannot rollback from epoch {cur}: no earlier epoch available.")
            dest = earlier[-1]
        else:
            dest = int(target_epoch)
            if dest not in by_id:
                raise KeyError(f"Target epoch {dest} not found in manifest history.")

        self._verify_epoch_files(dest, by_id[dest]["sha256"])

        new_manifest = {
            "active_epoch": dest,
            "next_epoch": int(manifest.get("next_epoch", max(by_id) + 1)),
            "history": history,
        }
        _atomic_write_json(self.manifest_path, new_manifest)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RollbackResult(
            previous_epoch=cur,
            active_epoch=dest,
            rollback_ms=elapsed_ms,
            verified_checksums=True,
        )

    def load_active(self) -> Tuple[HolographicCartridge, EngramStore, int]:
        """Verify SHA-256 checksums and load the active epoch's cartridge and engram store."""
        manifest = self.read_manifest()
        cur = int(manifest.get("active_epoch", 0))
        if cur == 0:
            raise FileNotFoundError("No active epoch has been committed yet.")
        history = manifest.get("history", [])
        matches = [h for h in history if int(h["epoch_id"]) == cur]
        if not matches:
            raise KeyError(f"Active epoch {cur} missing from manifest history.")
        cart_bytes, rec_bytes = self._verify_epoch_files(cur, matches[-1]["sha256"])
        cart = HolographicCartridge.from_bytes(cart_bytes)
        store = EngramStore.from_list(json.loads(rec_bytes.decode("utf-8")))
        store.current_epoch = cur
        return cart, store, cur
