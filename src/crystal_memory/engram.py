"""Hybrid disk-backed mmap static n-gram engrams + writable semantic zero-softmax memory.

Combines two complementary memory tiers:
  1. :class:`MMapNGramEngram`: a disk-backed ``np.memmap`` table of ``int8`` quantized
     rows with ``float16`` per-row scales indexed by deterministic multi-head n-gram
     hashing (bigrams & trigrams). Opens with zero full-table RAM copy and supports
     vectorized sequence lookup plus asynchronous background prefetch.
  2. :class:`HybridEngramSidecar`: fuses :class:`MMapNGramEngram` (massive read-only
     encyclopedic phrasing/fact recall) with a writable :class:`ZeroSoftmaxBank`
     (paraphrased semantic recall, 2-hop multi-step chaining, 0-grad live fact
     overwrites with 0.0 forgetting, and 0% false-alarm silence) behind a single
     1-step asynchronous double-buffered background worker.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .bank import RecallResult, ZeroSoftmaxBank


_META_FILENAME = "meta.json"
_WEIGHTS_FILENAME = "row_weights.int8.bin"
_SCALES_FILENAME = "row_scales.fp16.bin"
_FORMAT_VERSION = 1

_SPLITMIX_C1 = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_C2 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C3 = np.uint64(0x94D049BB133111EB)
_SPLITMIX_POS = np.uint64(0x517CC1B727220A95)


@dataclass
class NGramLookupResult:
    """Output of an :class:`MMapNGramEngram` lookup."""

    values: np.ndarray        # (D,) or (..., D) float32 dequantized engram vectors
    fired: np.ndarray         # () or (...) bool mask (True when an n-gram matched)
    agreement: np.ndarray     # () or (...) float32 multi-head cosine agreement in [-1, 1]
    row_indices: np.ndarray   # (H_tot,) or (..., H_tot) int64 hashed row indices (-1 if unavailable)


@dataclass
class HybridEngramResult:
    """Output of a :class:`HybridEngramSidecar` query."""

    values: np.ndarray                       # (D,) float32 fused memory vector (exact 0.0 when silent)
    fired: bool                              # True if either static or semantic tier fired
    source: str                              # "semantic", "semantic_override", "static", "hybrid", or "silent"
    static_values: np.ndarray                # (D,) float32 static mmap n-gram vector
    static_fired: bool                       # True if static mmap n-gram tier fired
    static_agreement: float                  # Multi-head agreement of static mmap match
    semantic_result: Optional[RecallResult]  # Full ZeroSoftmaxBank recall details (if queried)

    @property
    def is_silent(self) -> bool:
        return not self.fired


@dataclass(frozen=True)
class HybridEngramProfileStats:
    """Measured latency, async overlap hiding, and exact parity for :class:`HybridEngramSidecar`."""

    n_steps: int
    solo_compute_median_ms: float
    solo_lookup_median_ms: float
    sync_median_ms: float
    async_median_ms: float
    overhead_ms: float
    hidden_pct: float
    speedup_vs_sync: float
    max_parity_diff: float


def _quantize_rows_int8(vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization with float16 scales."""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    max_abs = np.max(np.abs(arr), axis=-1)
    scales_f32 = max_abs / np.float32(127.0)
    scales_f16 = scales_f32.astype(np.float16)
    # Recompute from fp16 scale so quantization matches dequantization exactly
    eff_scale = scales_f16.astype(np.float32)
    safe_scale = np.where(eff_scale > np.float32(0.0), eff_scale, np.float32(1.0))
    q = np.rint(np.clip(arr / safe_scale[:, None], -127.0, 127.0)).astype(np.int8)
    q = np.where((eff_scale > np.float32(0.0))[:, None], q, np.int8(0))
    return q, scales_f16


def _head_seeds(seed: int, ngram_orders: Sequence[int], num_heads: int) -> List[int]:
    """Deterministic uint64 seeds for every ``(order, head)`` table partition."""
    rng = np.random.default_rng(int(seed) ^ 0x5A17C0DE)
    total = len(ngram_orders) * int(num_heads)
    raw = rng.integers(1, (1 << 63) - 1, size=total, dtype=np.uint64)
    return [int(x) for x in raw.tolist()]


def _hash_ngram_array(
    ngrams: np.ndarray,
    *,
    head_seeds: Sequence[int],
    head_offsets: Sequence[int],
    rows_per_head: int,
) -> np.ndarray:
    """Vectorized deterministic SplitMix64 multi-head hash for ``(..., order)`` token arrays.

    Returns ``(..., len(head_seeds))`` ``int64`` row indices inside ``[0, num_rows)``.
    """
    toks = np.asarray(ngrams, dtype=np.int64)
    order = int(toks.shape[-1])
    prefix_shape = toks.shape[:-1]
    n_heads = len(head_seeds)
    out = np.empty((*prefix_shape, n_heads), dtype=np.int64)
    mod = np.uint64(rows_per_head)

    with np.errstate(over="ignore"):
        for hi in range(n_heads):
            h = np.full(prefix_shape, np.uint64(head_seeds[hi]), dtype=np.uint64)
            for pos in range(order):
                v = toks[..., pos].astype(np.uint64, copy=False) + np.uint64(1)
                h ^= v * (_SPLITMIX_C1 + np.uint64(pos) * _SPLITMIX_POS)
                h ^= h >> np.uint64(30)
                h *= _SPLITMIX_C2
                h ^= h >> np.uint64(27)
                h *= _SPLITMIX_C3
                h ^= h >> np.uint64(31)
            out[..., hi] = np.int64(head_offsets[hi]) + (h % mod).astype(np.int64)
    return out


class MMapNGramEngram:
    """Disk-backed ``np.memmap`` static n-gram lookup table (``int8`` rows + ``float16`` scales).

    Maps token bigrams and trigrams to dense vectors via deterministic multi-head
    SplitMix64 hashing across disjoint per-head table partitions. Opening an existing
    table maps the binary files lazily (``mode="r"``) with zero full-table RAM copy.

    Args:
        path: Directory containing ``meta.json``, ``row_weights.int8.bin``, and ``row_scales.fp16.bin``.
        consensus_gating: When ``True``, requires multi-head cosine agreement above
            ``consensus_threshold`` so unmatched n-grams in densely populated tables
            output exact ``0.0`` (silent). Set ``False`` for unconditional additive PLE lookup.
        consensus_threshold: Minimum mean pairwise cosine agreement across heads to fire.
        prefer_longest: When ``consensus_gating=True`` and multiple n-gram orders fire
            (e.g. both bigram and trigram), prefer the longest matching order.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        consensus_gating: Optional[bool] = None,
        consensus_threshold: Optional[float] = None,
        prefer_longest: Optional[bool] = None,
    ) -> None:
        self.path = Path(path)
        meta_path = self.path / _META_FILENAME
        if not meta_path.is_file():
            raise FileNotFoundError(f"MMapNGramEngram metadata not found at {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.num_rows: int = int(meta["num_rows"])
        self.dim: int = int(meta["dim"])
        self.ngram_orders: Tuple[int, ...] = tuple(int(x) for x in meta["ngram_orders"])
        self.num_heads: int = int(meta["num_heads"])
        self.total_heads: int = len(self.ngram_orders) * self.num_heads
        self.rows_per_head: int = int(meta["rows_per_head"])
        self.seed: int = int(meta["seed"])
        self._head_seeds: Tuple[int, ...] = tuple(int(x) for x in meta["head_seeds"])
        self._head_offsets: Tuple[int, ...] = tuple(int(x) for x in meta["head_offsets"])
        self.consensus_gating: bool = (
            bool(meta.get("consensus_gating", True)) if consensus_gating is None else bool(consensus_gating)
        )
        self.consensus_threshold: float = (
            float(meta.get("consensus_threshold", 0.35)) if consensus_threshold is None else float(consensus_threshold)
        )
        self.prefer_longest: bool = (
            bool(meta.get("prefer_longest", True)) if prefer_longest is None else bool(prefer_longest)
        )

        self._order_to_slice: Dict[int, Tuple[int, int]] = {}
        for oi, order in enumerate(self.ngram_orders):
            start = oi * self.num_heads
            self._order_to_slice[order] = (start, start + self.num_heads)

        weights_path = self.path / _WEIGHTS_FILENAME
        scales_path = self.path / _SCALES_FILENAME
        self._weights: Optional[np.memmap] = np.memmap(
            weights_path, dtype=np.int8, mode="r", shape=(self.num_rows, self.dim)
        )
        self._scales: Optional[np.memmap] = np.memmap(
            scales_path, dtype=np.float16, mode="r", shape=(self.num_rows,)
        )
        self._prefetch_pool: Optional[ThreadPoolExecutor] = None
        self._closed = False

    @classmethod
    def open(
        cls,
        path: Union[str, Path],
        *,
        consensus_gating: Optional[bool] = None,
        consensus_threshold: Optional[float] = None,
        prefer_longest: Optional[bool] = None,
    ) -> "MMapNGramEngram":
        """Open an existing disk-backed :class:`MMapNGramEngram` with zero full-table RAM copy."""
        return cls(
            path,
            consensus_gating=consensus_gating,
            consensus_threshold=consensus_threshold,
            prefer_longest=prefer_longest,
        )

    @classmethod
    def build(
        cls,
        path: Union[str, Path],
        num_rows: int,
        dim: int,
        *,
        entries: Optional[Iterable[Tuple[Sequence[int], np.ndarray]]] = None,
        ngram_orders: Sequence[int] = (2, 3),
        num_heads: int = 2,
        seed: int = 42,
        fill_random: bool = False,
        fill_scale: float = 1.0,
        consensus_gating: bool = True,
        consensus_threshold: float = 0.35,
        prefer_longest: bool = True,
        chunk_rows: int = 16384,
    ) -> "MMapNGramEngram":
        """Build a disk-backed ``int8`` + ``float16`` n-gram engram table and return it opened read-only.

        Writes directly to disk in bounded ``chunk_rows`` slices so building large tables
        never requires allocating the full dense float32 table in RAM.

        Args:
            path: Target directory for the mmap table files.
            num_rows: Total number of quantized rows across all hash heads.
            dim: Embedding vector dimensionality.
            entries: Optional iterable of ``(token_ngram, vector)`` pairs to store.
                Each ``len(token_ngram)`` must be present in ``ngram_orders``.
            ngram_orders: Supported n-gram lengths (default ``(2, 3)`` for bigrams & trigrams).
            num_heads: Independent hash heads per n-gram order (default ``2`` -> 4 total heads).
            seed: Deterministic seed for hash functions and optional random background fill.
            fill_random: If ``True``, populate every row on disk with dense random unit-norm
                vectors scaled by ``fill_scale`` before writing ``entries`` (simulating a
                100%-dense pretrained SSD table with zero sparse-file holes).
            fill_scale: Norm scaling for ``fill_random=True`` background rows.
            consensus_gating: Default multi-head agreement gating stored in metadata.
            consensus_threshold: Default multi-head cosine agreement threshold.
            prefer_longest: Prefer longest matching n-gram order when multiple orders fire.
            chunk_rows: Chunk size for streaming disk initialization.
        """
        orders = tuple(sorted({int(o) for o in ngram_orders}))
        if not orders or orders[0] < 1:
            raise ValueError(f"ngram_orders must contain positive integers, got {ngram_orders!r}")
        n_heads = int(num_heads)
        if n_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        total_heads = len(orders) * n_heads
        n_rows = int(num_rows)
        d = int(dim)
        if n_rows < total_heads:
            raise ValueError(f"num_rows ({n_rows}) must be >= total_heads ({total_heads})")
        if d < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")

        rows_per_head = n_rows // total_heads
        effective_rows = rows_per_head * total_heads
        head_seeds = _head_seeds(seed, orders, n_heads)
        head_offsets = [hi * rows_per_head for hi in range(total_heads)]

        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / _WEIGHTS_FILENAME
        scales_path = out_dir / _SCALES_FILENAME

        w_mm = np.memmap(weights_path, dtype=np.int8, mode="w+", shape=(effective_rows, d))
        s_mm = np.memmap(scales_path, dtype=np.float16, mode="w+", shape=(effective_rows,))

        try:
            rng = np.random.default_rng(int(seed))
            step = max(1, int(chunk_rows))
            if fill_random:
                fscale = np.float32(fill_scale)
                for start in range(0, effective_rows, step):
                    end = min(start + step, effective_rows)
                    raw = rng.standard_normal((end - start, d), dtype=np.float32)
                    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
                    raw /= np.maximum(norms, np.float32(1e-8))
                    raw *= fscale
                    q_chunk, sc_chunk = _quantize_rows_int8(raw)
                    w_mm[start:end] = q_chunk
                    s_mm[start:end] = sc_chunk
            else:
                for start in range(0, effective_rows, step):
                    end = min(start + step, effective_rows)
                    w_mm[start:end] = 0
                    s_mm[start:end] = np.float16(0.0)

            if entries is not None:
                # Group entries by n-gram order, hash in vectorized batches, and average exact collisions
                order_to_slice = {o: (oi * n_heads, (oi + 1) * n_heads) for oi, o in enumerate(orders)}
                grouped_toks: Dict[int, List[Tuple[int, ...]]] = {o: [] for o in orders}
                grouped_vecs: Dict[int, List[np.ndarray]] = {o: [] for o in orders}
                for raw_toks, raw_vec in entries:
                    tok_tuple = tuple(int(t) for t in raw_toks)
                    o = len(tok_tuple)
                    if o not in order_to_slice:
                        raise ValueError(
                            f"Entry n-gram length {o} not in configured ngram_orders={orders}"
                        )
                    vec = np.asarray(raw_vec, dtype=np.float32).reshape(d)
                    grouped_toks[o].append(tok_tuple)
                    grouped_vecs[o].append(vec)

                row_accum: Dict[int, np.ndarray] = {}
                row_counts: Dict[int, int] = {}
                for o in orders:
                    if not grouped_toks[o]:
                        continue
                    tok_arr = np.asarray(grouped_toks[o], dtype=np.int64)
                    vec_arr = np.stack(grouped_vecs[o], axis=0)
                    h_start, h_end = order_to_slice[o]
                    row_idx = _hash_ngram_array(
                        tok_arr,
                        head_seeds=head_seeds[h_start:h_end],
                        head_offsets=head_offsets[h_start:h_end],
                        rows_per_head=rows_per_head,
                    )
                    for i in range(tok_arr.shape[0]):
                        v_i = vec_arr[i]
                        for hi in range(n_heads):
                            r = int(row_idx[i, hi])
                            if r in row_accum:
                                row_accum[r] += v_i
                                row_counts[r] += 1
                            else:
                                row_accum[r] = v_i.copy()
                                row_counts[r] = 1

                if row_accum:
                    dst_rows = np.asarray(sorted(row_accum.keys()), dtype=np.int64)
                    avg_vecs = np.stack(
                        [row_accum[int(r)] / np.float32(row_counts[int(r)]) for r in dst_rows],
                        axis=0,
                    )
                    q_rows, sc_rows = _quantize_rows_int8(avg_vecs)
                    w_mm[dst_rows] = q_rows
                    s_mm[dst_rows] = sc_rows

            w_mm.flush()
            s_mm.flush()
        finally:
            if w_mm._mmap is not None:
                w_mm._mmap.close()
            if s_mm._mmap is not None:
                s_mm._mmap.close()
            del w_mm, s_mm

        meta = {
            "format_version": _FORMAT_VERSION,
            "num_rows": effective_rows,
            "dim": d,
            "ngram_orders": list(orders),
            "num_heads": n_heads,
            "rows_per_head": rows_per_head,
            "seed": int(seed),
            "head_seeds": head_seeds,
            "head_offsets": head_offsets,
            "consensus_gating": bool(consensus_gating),
            "consensus_threshold": float(consensus_threshold),
            "prefer_longest": bool(prefer_longest),
        }
        (out_dir / _META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return cls.open(out_dir)

    def _ensure_open(self) -> Tuple[np.memmap, np.memmap]:
        if self._closed or self._weights is None or self._scales is None:
            raise RuntimeError("MMapNGramEngram is closed")
        return self._weights, self._scales

    def disk_bytes(self) -> int:
        """Total bytes occupied on disk by weights, scales, and metadata."""
        total = 0
        for fname in (_WEIGHTS_FILENAME, _SCALES_FILENAME, _META_FILENAME):
            p = self.path / fname
            if p.is_file():
                total += p.stat().st_size
        return int(total)

    def hash_ngrams(self, ngrams: Union[Sequence[int], np.ndarray], order: Optional[int] = None) -> np.ndarray:
        """Compute deterministic multi-head row indices for ``(..., order)`` token n-grams."""
        arr = np.asarray(ngrams, dtype=np.int64)
        o = int(arr.shape[-1]) if order is None else int(order)
        if o not in self._order_to_slice:
            raise ValueError(f"Unsupported n-gram order {o}; configured orders={self.ngram_orders}")
        h_start, h_end = self._order_to_slice[o]
        return _hash_ngram_array(
            arr,
            head_seeds=self._head_seeds[h_start:h_end],
            head_offsets=self._head_offsets[h_start:h_end],
            rows_per_head=self.rows_per_head,
        )

    def _dequantize_rows(self, row_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fetch and dequantize arbitrary-shape ``row_indices`` directly from disk-backed memmaps."""
        weights_mm, scales_mm = self._ensure_open()
        flat_idx = row_indices.reshape(-1)
        q = weights_mm[flat_idx].astype(np.float32)
        sc = scales_mm[flat_idx].astype(np.float32)
        q *= sc[:, None]
        vecs = q.reshape(*row_indices.shape, self.dim)
        active = (sc > np.float32(0.0)).reshape(row_indices.shape)
        return vecs, active

    def _aggregate_order_heads(
        self,
        vecs: np.ndarray,
        active: np.ndarray,
        *,
        consensus_gating: bool,
        consensus_threshold: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aggregate ``(..., H, D)`` head vectors for a single n-gram order.

        Returns ``(order_vec [..., D], order_fired [...], order_agreement [...])``.
        """
        h_count = int(vecs.shape[-2])
        if h_count == 1:
            fired = active[..., 0]
            agree = fired.astype(np.float32)
            out = np.where(fired[..., None], vecs[..., 0, :], np.float32(0.0))
            return out, fired, agree

        norms = np.linalg.norm(vecs, axis=-1)  # (..., H)
        valid_h = active & (norms > np.float32(1e-8))
        n_active = np.sum(valid_h, axis=-1)  # (...)

        if consensus_gating:
            # Exact O(H*D) mean pairwise cosine across heads: (||sum_h u_h||^2 - H) / (H * (H - 1))
            safe_norms = np.where(valid_h, norms, np.float32(1.0))
            unit = np.where(valid_h[..., None], vecs / safe_norms[..., None], np.float32(0.0))
            sum_u = np.sum(unit, axis=-2)
            sq_norm = np.sum(sum_u * sum_u, axis=-1)
            all_active = n_active == h_count
            agree = np.where(
                all_active,
                (sq_norm - np.float32(h_count)) / np.float32(h_count * (h_count - 1)),
                np.float32(0.0),
            )
            agree = np.clip(agree, np.float32(-1.0), np.float32(1.0))
            fired = all_active & (agree >= np.float32(consensus_threshold))
            mean_v = np.mean(vecs, axis=-2, dtype=np.float32)
            out = np.where(fired[..., None], mean_v, np.float32(0.0))
            return out, fired, agree

        # Unconditional additive PLE averaging over all non-empty heads
        fired = n_active > 0
        denom = np.maximum(n_active, 1).astype(np.float32)
        out = np.sum(vecs, axis=-2, dtype=np.float32) / denom[..., None]
        out = np.where(fired[..., None], out, np.float32(0.0))
        agree = np.where(fired, np.float32(1.0), np.float32(0.0))
        return out, fired, agree

    def lookup_ngram(
        self,
        tokens: Union[Sequence[int], np.ndarray],
        *,
        consensus_gating: Optional[bool] = None,
        consensus_threshold: Optional[float] = None,
        prefer_longest: Optional[bool] = None,
    ) -> NGramLookupResult:
        """Look up the trailing n-gram(s) of a single token context ``[... , t_{-1}, t_0]``."""
        arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
        t_len = int(arr.shape[0])
        use_cg = self.consensus_gating if consensus_gating is None else bool(consensus_gating)
        cg_thr = self.consensus_threshold if consensus_threshold is None else float(consensus_threshold)
        pref_long = self.prefer_longest if prefer_longest is None else bool(prefer_longest)

        all_rows = np.full((self.total_heads,), -1, dtype=np.int64)
        order_outputs: List[Tuple[int, np.ndarray, bool, float]] = []

        for order in self.ngram_orders:
            if t_len < order:
                continue
            h_start, h_end = self._order_to_slice[order]
            r_idx = self.hash_ngrams(arr[-order:], order=order)
            all_rows[h_start:h_end] = r_idx
            vecs, active = self._dequantize_rows(r_idx)
            o_vec, o_fired, o_agree = self._aggregate_order_heads(
                vecs,
                active,
                consensus_gating=use_cg,
                consensus_threshold=cg_thr,
            )
            order_outputs.append((order, o_vec, bool(o_fired), float(o_agree)))

        if not order_outputs:
            return NGramLookupResult(
                values=np.zeros((self.dim,), dtype=np.float32),
                fired=np.asarray(False),
                agreement=np.asarray(0.0, dtype=np.float32),
                row_indices=all_rows,
            )

        firing = [item for item in order_outputs if item[2]]
        if not firing:
            best_ag = max(item[3] for item in order_outputs)
            return NGramLookupResult(
                values=np.zeros((self.dim,), dtype=np.float32),
                fired=np.asarray(False),
                agreement=np.asarray(best_ag, dtype=np.float32),
                row_indices=all_rows,
            )

        if use_cg and pref_long:
            # Longest firing n-gram order wins (e.g. trigram overrides bigram)
            _, chosen_v, _, chosen_ag = max(firing, key=lambda x: (x[0], x[3]))
            return NGramLookupResult(
                values=chosen_v.astype(np.float32, copy=False),
                fired=np.asarray(True),
                agreement=np.asarray(chosen_ag, dtype=np.float32),
                row_indices=all_rows,
            )

        mean_v = np.mean(np.stack([item[1] for item in firing], axis=0), axis=0, dtype=np.float32)
        mean_ag = float(np.mean([item[3] for item in firing]))
        return NGramLookupResult(
            values=mean_v,
            fired=np.asarray(True),
            agreement=np.asarray(mean_ag, dtype=np.float32),
            row_indices=all_rows,
        )

    def lookup_batch(
        self,
        ngrams: Union[Sequence[Sequence[int]], np.ndarray],
        *,
        consensus_gating: Optional[bool] = None,
        consensus_threshold: Optional[float] = None,
        prefer_longest: Optional[bool] = None,
    ) -> NGramLookupResult:
        """Vectorized lookup for a batch of fixed-length token contexts ``(B, L)``."""
        arr = np.asarray(ngrams, dtype=np.int64)
        if arr.ndim == 1:
            return self.lookup_ngram(
                arr,
                consensus_gating=consensus_gating,
                consensus_threshold=consensus_threshold,
                prefer_longest=prefer_longest,
            )
        if arr.ndim != 2:
            raise ValueError(f"lookup_batch expects 2D array (B, L), got shape {arr.shape}")
        bsz, seq_len = int(arr.shape[0]), int(arr.shape[1])
        use_cg = self.consensus_gating if consensus_gating is None else bool(consensus_gating)
        cg_thr = self.consensus_threshold if consensus_threshold is None else float(consensus_threshold)
        pref_long = self.prefer_longest if prefer_longest is None else bool(prefer_longest)

        all_rows = np.full((bsz, self.total_heads), -1, dtype=np.int64)
        out_vals = np.zeros((bsz, self.dim), dtype=np.float32)
        out_fired = np.zeros((bsz,), dtype=bool)
        out_agree = np.zeros((bsz,), dtype=np.float32)
        fire_counts = np.zeros((bsz,), dtype=np.float32)

        for order in self.ngram_orders:
            if seq_len < order:
                continue
            h_start, h_end = self._order_to_slice[order]
            r_idx = self.hash_ngrams(arr[:, -order:], order=order)
            all_rows[:, h_start:h_end] = r_idx
            vecs, active = self._dequantize_rows(r_idx)
            o_vec, o_fired, o_agree = self._aggregate_order_heads(
                vecs,
                active,
                consensus_gating=use_cg,
                consensus_threshold=cg_thr,
            )
            if use_cg and pref_long:
                # Orders are sorted ascending, so later (longer) firing orders cleanly override shorter ones
                out_vals = np.where(o_fired[:, None], o_vec, out_vals)
                out_agree = np.where(o_fired, o_agree, np.maximum(out_agree, o_agree))
                out_fired = out_fired | o_fired
            else:
                out_vals += np.where(o_fired[:, None], o_vec, np.float32(0.0))
                out_agree += np.where(o_fired, o_agree, np.float32(0.0))
                fire_counts += o_fired.astype(np.float32)
                out_fired = out_fired | o_fired

        if not (use_cg and pref_long):
            denom = np.maximum(fire_counts, np.float32(1.0))
            out_vals /= denom[:, None]
            out_agree = np.where(out_fired, out_agree / denom, np.float32(0.0))

        return NGramLookupResult(
            values=out_vals,
            fired=out_fired,
            agreement=out_agree,
            row_indices=all_rows,
        )

    def lookup_tokens(
        self,
        token_ids: Union[Sequence[int], np.ndarray],
        *,
        consensus_gating: Optional[bool] = None,
        consensus_threshold: Optional[float] = None,
        prefer_longest: Optional[bool] = None,
    ) -> NGramLookupResult:
        """Vectorized causal sequence lookup for ``(T,)`` or ``(B, T)`` token IDs.

        At every position ``t``, hashes the causal trailing n-gram(s) ``[t-n+1, ..., t]``
        directly against the disk-backed memmap with zero Python per-token loops.
        Positions ``t < min(ngram_orders) - 1`` return exact ``0.0`` and ``fired=False``.
        """
        toks = np.asarray(token_ids, dtype=np.int64)
        squeeze_batch = toks.ndim == 1
        if squeeze_batch:
            toks = toks[None, :]
        if toks.ndim != 2:
            raise ValueError(f"lookup_tokens expects 1D (T,) or 2D (B, T) token_ids, got shape {toks.shape}")

        bsz, t_len = int(toks.shape[0]), int(toks.shape[1])
        use_cg = self.consensus_gating if consensus_gating is None else bool(consensus_gating)
        cg_thr = self.consensus_threshold if consensus_threshold is None else float(consensus_threshold)
        pref_long = self.prefer_longest if prefer_longest is None else bool(prefer_longest)

        all_rows = np.full((bsz, t_len, self.total_heads), -1, dtype=np.int64)
        out_vals = np.zeros((bsz, t_len, self.dim), dtype=np.float32)
        out_fired = np.zeros((bsz, t_len), dtype=bool)
        out_agree = np.zeros((bsz, t_len), dtype=np.float32)
        fire_counts = np.zeros((bsz, t_len), dtype=np.float32)

        for order in self.ngram_orders:
            if t_len < order:
                continue
            # Build causal sliding windows of shape (B, T - order + 1, order) with zero-copy strides
            windows = np.lib.stride_tricks.sliding_window_view(toks, window_shape=order, axis=1)
            h_start, h_end = self._order_to_slice[order]
            r_idx = self.hash_ngrams(windows, order=order)  # (B, T - order + 1, H)
            t_start = order - 1
            all_rows[:, t_start:, h_start:h_end] = r_idx
            vecs, active = self._dequantize_rows(r_idx)
            o_vec, o_fired, o_agree = self._aggregate_order_heads(
                vecs,
                active,
                consensus_gating=use_cg,
                consensus_threshold=cg_thr,
            )
            if use_cg and pref_long:
                out_vals[:, t_start:, :] = np.where(o_fired[:, :, None], o_vec, out_vals[:, t_start:, :])
                out_agree[:, t_start:] = np.where(
                    o_fired, o_agree, np.maximum(out_agree[:, t_start:], o_agree)
                )
                out_fired[:, t_start:] = out_fired[:, t_start:] | o_fired
            else:
                out_vals[:, t_start:, :] += np.where(o_fired[:, :, None], o_vec, np.float32(0.0))
                out_agree[:, t_start:] += np.where(o_fired, o_agree, np.float32(0.0))
                fire_counts[:, t_start:] += o_fired.astype(np.float32)
                out_fired[:, t_start:] = out_fired[:, t_start:] | o_fired

        if not (use_cg and pref_long):
            denom = np.maximum(fire_counts, np.float32(1.0))
            out_vals /= denom[:, :, None]
            out_agree = np.where(out_fired, out_agree / denom, np.float32(0.0))

        if squeeze_batch:
            return NGramLookupResult(
                values=out_vals[0],
                fired=out_fired[0],
                agreement=out_agree[0],
                row_indices=all_rows[0],
            )
        return NGramLookupResult(
            values=out_vals,
            fired=out_fired,
            agreement=out_agree,
            row_indices=all_rows,
        )

    def prefetch_async(
        self,
        tokens: Union[Sequence[int], np.ndarray],
        *,
        sequence_mode: bool = False,
        consensus_gating: Optional[bool] = None,
        consensus_threshold: Optional[float] = None,
        prefer_longest: Optional[bool] = None,
    ) -> Future[NGramLookupResult]:
        """Asynchronously fault mmap pages and dequantize n-gram vectors on a background thread."""
        self._ensure_open()
        if self._prefetch_pool is None:
            self._prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram-prefetch")
        tok_copy = np.array(tokens, dtype=np.int64, copy=True)
        fn = self.lookup_tokens if sequence_mode else self.lookup_ngram
        return self._prefetch_pool.submit(
            fn,
            tok_copy,
            consensus_gating=consensus_gating,
            consensus_threshold=consensus_threshold,
            prefer_longest=prefer_longest,
        )

    def close(self) -> None:
        """Close the background prefetcher and release memory-mapped file handles."""
        if self._closed:
            return
        self._closed = True
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=True)
            self._prefetch_pool = None
        for attr in ("_weights", "_scales"):
            mm = getattr(self, attr, None)
            if mm is not None:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
                setattr(self, attr, None)

    def __enter__(self) -> "MMapNGramEngram":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class _HybridPingPongSlot:
    """Reusable request/response slot for lock-free double-buffered hybrid lookups."""

    __slots__ = ("req_event", "done_event", "tokens", "semantic_query", "kwargs", "result", "error", "lookup_ms")

    def __init__(self) -> None:
        self.req_event = threading.Event()
        self.done_event = threading.Event()
        self.tokens: Optional[np.ndarray] = None
        self.semantic_query: Optional[np.ndarray] = None
        self.kwargs: Dict[str, Any] = {}
        self.result: Optional[HybridEngramResult] = None
        self.error: Optional[BaseException] = None
        self.lookup_ms: float = 0.0


class HybridEngramSidecar:
    """Hybrid static ``mmap`` n-gram engram + writable zero-softmax semantic sidecar.

    Unifies:
      - Fast disk-backed :class:`MMapNGramEngram` lookups for large read-only tables,
      - Writable :class:`ZeroSoftmaxBank` semantic recall (paraphrases, 2-hop chains,
        live 0-grad overwrites with 0.0 forgetting, and 0% false alarms), and
      - 1-step asynchronous double-buffered background execution overlapping both
        tiers with main-thread compute.

    Default ``fusion_mode="semantic_override"`` lets any firing writable semantic fact
    cleanly supersede a stale read-only static ``mmap`` entry, while staying completely
    silent (exact ``0.0``) when neither tier matches.
    """

    def __init__(
        self,
        *,
        static_engram: Optional[MMapNGramEngram] = None,
        semantic_bank: Optional[ZeroSoftmaxBank] = None,
        fusion_mode: str = "semantic_override",
        static_weight: float = 0.5,
        semantic_weight: float = 0.5,
        default_query_kwargs: Optional[Dict[str, Any]] = None,
        start_worker: bool = True,
    ) -> None:
        if static_engram is None and semantic_bank is None:
            raise ValueError("Provide at least one of static_engram or semantic_bank")
        if fusion_mode not in ("semantic_override", "blend", "static_only", "semantic_only"):
            raise ValueError(
                f"fusion_mode must be 'semantic_override', 'blend', 'static_only', or 'semantic_only', got {fusion_mode!r}"
            )
        if static_engram is not None and semantic_bank is not None and static_engram.dim != semantic_bank.val_dim:
            raise ValueError(
                f"static_engram.dim ({static_engram.dim}) must equal semantic_bank.val_dim ({semantic_bank.val_dim})"
            )

        self.static_engram = static_engram
        self.semantic_bank = semantic_bank
        self.dim: int = static_engram.dim if static_engram is not None else int(semantic_bank.val_dim)  # type: ignore[union-attr]
        self.fusion_mode = fusion_mode
        self.static_weight = float(static_weight)
        self.semantic_weight = float(semantic_weight)
        self.default_query_kwargs: Dict[str, Any] = dict(default_query_kwargs or {})

        self._slots = (_HybridPingPongSlot(), _HybridPingPongSlot())
        self._stop_event = threading.Event()
        self._next_submit_slot = 0
        self._inflight_slot: Optional[int] = None
        self._step_count = 0
        self._last_lookup_ms: float = 0.0
        self._lookup_times_ms: List[float] = []
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        if start_worker:
            self._ensure_worker()

    def _ensure_worker(self) -> None:
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._worker_loop, name="crystal-hybrid-engram", daemon=True)
            self._thread.start()

    def _silent_result(self) -> HybridEngramResult:
        z = np.zeros((self.dim,), dtype=np.float32)
        return HybridEngramResult(
            values=z,
            fired=False,
            source="silent",
            static_values=z.copy(),
            static_fired=False,
            static_agreement=0.0,
            semantic_result=None,
        )

    def write_fact(
        self,
        key: np.ndarray,
        value: np.ndarray,
        *,
        key_id: Optional[str] = None,
        valence: float = 1.0,
        surprise: float = 1.0,
        pinned: bool = False,
    ) -> int:
        """Write a live semantic fact into the writable :class:`ZeroSoftmaxBank` (0 grad steps)."""
        if self.semantic_bank is None:
            raise RuntimeError("No writable semantic_bank attached to this HybridEngramSidecar")
        return int(
            self.semantic_bank.write(
                key,
                value,
                valence=valence,
                surprise=surprise,
                pinned=pinned,
                key_ids=[key_id] if key_id is not None else None,
                force=True,
            )
        )

    def overwrite_fact(
        self,
        slot_or_id: Union[int, str],
        key: np.ndarray,
        value: np.ndarray,
        *,
        valence: Optional[float] = None,
        surprise: Optional[float] = None,
        pinned: Optional[bool] = None,
    ) -> int:
        """Live 1-shot overwrite in the writable bank (supersedes stale static mmap entries too)."""
        if self.semantic_bank is None:
            raise RuntimeError("No writable semantic_bank attached to this HybridEngramSidecar")
        return self.semantic_bank.overwrite(
            slot_or_id,
            key,
            value,
            valence=valence,
            surprise=surprise,
            pinned=pinned,
        )

    def query(
        self,
        tokens: Optional[Union[Sequence[int], np.ndarray]] = None,
        semantic_query: Optional[np.ndarray] = None,
        *,
        fusion_mode: Optional[str] = None,
        hops: int = 1,
        top_k: int = 2,
        **semantic_kwargs: Any,
    ) -> HybridEngramResult:
        """Synchronously query both the disk-backed static n-gram table and writable semantic bank."""
        mode = self.fusion_mode if fusion_mode is None else fusion_mode
        static_vec = np.zeros((self.dim,), dtype=np.float32)
        static_fired = False
        static_agree = 0.0
        sem_res: Optional[RecallResult] = None
        sem_fired = False

        if mode != "semantic_only" and self.static_engram is not None and tokens is not None:
            st = self.static_engram.lookup_ngram(tokens)
            static_vec = st.values
            static_fired = bool(st.fired)
            static_agree = float(st.agreement)

        if mode != "static_only" and self.semantic_bank is not None and semantic_query is not None:
            sem_res = self.semantic_bank.query(semantic_query, hops=hops, top_k=top_k, **semantic_kwargs)
            sem_fired = bool(sem_res.fired)

        if mode == "static_only":
            return HybridEngramResult(
                values=static_vec if static_fired else np.zeros((self.dim,), dtype=np.float32),
                fired=static_fired,
                source="static" if static_fired else "silent",
                static_values=static_vec,
                static_fired=static_fired,
                static_agreement=static_agree,
                semantic_result=None,
            )

        if mode == "semantic_only":
            val = sem_res.values if (sem_res is not None and sem_fired) else np.zeros((self.dim,), dtype=np.float32)
            return HybridEngramResult(
                values=val,
                fired=sem_fired,
                source="semantic" if sem_fired else "silent",
                static_values=static_vec,
                static_fired=False,
                static_agreement=0.0,
                semantic_result=sem_res,
            )

        if mode == "semantic_override":
            if sem_fired and sem_res is not None:
                return HybridEngramResult(
                    values=sem_res.values,
                    fired=True,
                    source="semantic_override" if static_fired else "semantic",
                    static_values=static_vec,
                    static_fired=static_fired,
                    static_agreement=static_agree,
                    semantic_result=sem_res,
                )
            if static_fired:
                return HybridEngramResult(
                    values=static_vec,
                    fired=True,
                    source="static",
                    static_values=static_vec,
                    static_fired=True,
                    static_agreement=static_agree,
                    semantic_result=sem_res,
                )
            return HybridEngramResult(
                values=np.zeros((self.dim,), dtype=np.float32),
                fired=False,
                source="silent",
                static_values=static_vec,
                static_fired=False,
                static_agreement=static_agree,
                semantic_result=sem_res,
            )

        # mode == "blend"
        if sem_fired and static_fired and sem_res is not None:
            w_tot = max(self.static_weight + self.semantic_weight, 1e-8)
            blended = (
                np.float32(self.static_weight / w_tot) * static_vec
                + np.float32(self.semantic_weight / w_tot) * sem_res.values
            )
            return HybridEngramResult(
                values=blended,
                fired=True,
                source="hybrid",
                static_values=static_vec,
                static_fired=True,
                static_agreement=static_agree,
                semantic_result=sem_res,
            )
        if sem_fired and sem_res is not None:
            return HybridEngramResult(
                values=sem_res.values,
                fired=True,
                source="semantic",
                static_values=static_vec,
                static_fired=False,
                static_agreement=static_agree,
                semantic_result=sem_res,
            )
        if static_fired:
            return HybridEngramResult(
                values=static_vec,
                fired=True,
                source="static",
                static_values=static_vec,
                static_fired=True,
                static_agreement=static_agree,
                semantic_result=sem_res,
            )
        return HybridEngramResult(
            values=np.zeros((self.dim,), dtype=np.float32),
            fired=False,
            source="silent",
            static_values=static_vec,
            static_fired=False,
            static_agreement=static_agree,
            semantic_result=sem_res,
        )

    def _worker_loop(self) -> None:
        slot_idx = 0
        while not self._stop_event.is_set():
            slot = self._slots[slot_idx]
            if not slot.req_event.wait(timeout=0.05):
                continue
            slot.req_event.clear()
            if self._stop_event.is_set():
                slot.done_event.set()
                break
            try:
                t0 = time.perf_counter()
                slot.result = self.query(slot.tokens, slot.semantic_query, **slot.kwargs)
                slot.lookup_ms = (time.perf_counter() - t0) * 1000.0
                slot.error = None
            except BaseException as exc:  # pragma: no cover
                slot.result = None
                slot.error = exc
            finally:
                slot.done_event.set()
            slot_idx ^= 1

    def submit(
        self,
        tokens: Optional[Union[Sequence[int], np.ndarray]] = None,
        semantic_query: Optional[np.ndarray] = None,
        **query_kwargs: Any,
    ) -> None:
        """Enqueue a hybrid (mmap + semantic) lookup on the background worker thread."""
        if self._closed:
            raise RuntimeError("HybridEngramSidecar is closed")
        self._ensure_worker()
        slot_idx = self._next_submit_slot
        slot = self._slots[slot_idx]
        merged = dict(self.default_query_kwargs)
        merged.update(query_kwargs)
        slot.tokens = None if tokens is None else np.asarray(tokens, dtype=np.int64)
        slot.semantic_query = None if semantic_query is None else np.asarray(semantic_query, dtype=np.float32)
        slot.kwargs = merged
        slot.result = None
        slot.error = None
        slot.done_event.clear()
        self._inflight_slot = slot_idx
        self._next_submit_slot ^= 1
        slot.req_event.set()

    def collect(self) -> HybridEngramResult:
        """Collect the previously submitted hybrid lookup (or exact zero/silent if none in flight)."""
        if self._inflight_slot is None:
            return self._silent_result()
        slot = self._slots[self._inflight_slot]
        slot.done_event.wait()
        self._inflight_slot = None
        if slot.error is not None:
            raise slot.error
        self._last_lookup_ms = slot.lookup_ms
        self._lookup_times_ms.append(slot.lookup_ms)
        assert slot.result is not None
        return slot.result

    def step(
        self,
        tokens: Optional[Union[Sequence[int], np.ndarray]] = None,
        semantic_query: Optional[np.ndarray] = None,
        compute_fn: Optional[Callable[[HybridEngramResult], Any]] = None,
        **query_kwargs: Any,
    ) -> Tuple[HybridEngramResult, Any]:
        """Execute one deterministic 1-step shifted asynchronous hybrid cycle."""
        y_prev = self.collect()
        self.submit(tokens=tokens, semantic_query=semantic_query, **query_kwargs)
        compute_out = compute_fn(y_prev) if compute_fn is not None else None
        self._step_count += 1
        return y_prev, compute_out

    def reset(self) -> None:
        """Flush any in-flight request and reset step counters."""
        if self._inflight_slot is not None:
            self.collect()
        self._step_count = 0
        self._lookup_times_ms.clear()

    @property
    def last_lookup_ms(self) -> float:
        return self._last_lookup_ms

    @property
    def lookup_times_ms(self) -> List[float]:
        return list(self._lookup_times_ms)

    def benchmark_overlap(
        self,
        token_windows: Optional[np.ndarray],
        semantic_queries: Optional[np.ndarray],
        *,
        compute_fn: Optional[Callable[[int, HybridEngramResult], Any]] = None,
        compute_ms: float = 2.0,
        warmup: int = 5,
        **query_kwargs: Any,
    ) -> HybridEngramProfileStats:
        """Profile solo compute, synchronous hybrid lookup+compute, and 1-step async overlap."""
        if token_windows is None and semantic_queries is None:
            raise ValueError("Provide token_windows and/or semantic_queries")
        tok_arr = None if token_windows is None else np.asarray(token_windows, dtype=np.int64)
        q_arr = None if semantic_queries is None else np.asarray(semantic_queries, dtype=np.float32)
        t_total = int(tok_arr.shape[0]) if tok_arr is not None else int(q_arr.shape[0])  # type: ignore[union-attr]
        if t_total < warmup + 2:
            raise ValueError(f"Need at least warmup + 2 = {warmup + 2} steps, got {t_total}")

        merged_kw = dict(self.default_query_kwargs)
        merged_kw.update(query_kwargs)

        if compute_fn is None:
            rng = np.random.default_rng(2026)
            probe_n = 131072
            probe_vec = rng.standard_normal((probe_n,), dtype=np.float32)
            probe_out = np.empty_like(probe_vec)
            np.tanh(probe_vec, out=probe_out)
            t_cal0 = time.perf_counter()
            np.tanh(probe_vec, out=probe_out)
            one_ms = max((time.perf_counter() - t_cal0) * 1000.0, 0.02)
            target_n = int(np.clip(round(probe_n * (float(compute_ms) / one_ms)), 65536, 4_194_304))
            work_vec = rng.standard_normal((target_n,), dtype=np.float32)
            out_buf = np.empty_like(work_vec)

            def _default_compute(_step: int, _mem: HybridEngramResult) -> np.ndarray:
                np.tanh(work_vec, out=out_buf)
                return out_buf

            work_fn = _default_compute
        else:
            work_fn = compute_fn

        silent = self._silent_result()
        _ = self.query(
            None if tok_arr is None else tok_arr[0],
            None if q_arr is None else q_arr[0],
            **merged_kw,
        )

        # 1. Solo compute
        solo_c: List[float] = []
        for t in range(t_total):
            t0 = time.perf_counter()
            work_fn(t, silent)
            dt = (time.perf_counter() - t0) * 1000.0
            if t >= warmup:
                solo_c.append(dt)

        # 2. Synchronous (hybrid lookup + compute)
        sync_times: List[float] = []
        solo_l: List[float] = []
        sync_vals: List[np.ndarray] = []
        for t in range(t_total):
            tk = None if tok_arr is None else tok_arr[t]
            sq = None if q_arr is None else q_arr[t]
            t0 = time.perf_counter()
            tl0 = time.perf_counter()
            rec = self.query(tk, sq, **merged_kw)
            tl_ms = (time.perf_counter() - tl0) * 1000.0
            work_fn(t, rec)
            dt = (time.perf_counter() - t0) * 1000.0
            sync_vals.append(rec.values.copy())
            if t >= warmup:
                sync_times.append(dt)
                solo_l.append(tl_ms)

        # 3. 1-step Async overlap
        self.reset()
        async_times: List[float] = []
        async_vals: List[np.ndarray] = []
        for t in range(t_total):
            tk = None if tok_arr is None else tok_arr[t]
            sq = None if q_arr is None else q_arr[t]
            t0 = time.perf_counter()
            y_prev, _ = self.step(
                tokens=tk,
                semantic_query=sq,
                compute_fn=lambda mem, step_idx=t: work_fn(step_idx, mem),
                **merged_kw,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            async_vals.append(y_prev.values.copy())
            if t >= warmup:
                async_times.append(dt)
        self.reset()

        max_diff = float(np.max(np.abs(async_vals[0])))
        for t in range(1, t_total):
            d = float(np.max(np.abs(async_vals[t] - sync_vals[t - 1])))
            if d > max_diff:
                max_diff = d

        med_c = float(np.median(solo_c))
        med_l = float(np.median(solo_l))
        med_sync = float(np.median(sync_times))
        med_async = float(np.median(async_times))
        overhead = med_async - med_c
        sync_stall = max(med_sync - med_c, 1e-6)
        hidden_pct = float(np.clip((1.0 - max(overhead, 0.0) / sync_stall) * 100.0, 0.0, 100.0))
        speedup = med_sync / max(med_async, 1e-6)

        return HybridEngramProfileStats(
            n_steps=t_total - warmup,
            solo_compute_median_ms=med_c,
            solo_lookup_median_ms=med_l,
            sync_median_ms=med_sync,
            async_median_ms=med_async,
            overhead_ms=overhead,
            hidden_pct=hidden_pct,
            speedup_vs_sync=speedup,
            max_parity_diff=max_diff,
        )

    def close(self) -> None:
        """Stop the background worker thread (does not close caller-owned static_engram)."""
        if self._closed:
            return
        if self._inflight_slot is not None:
            try:
                self.collect()
            except BaseException:
                pass
        self._closed = True
        self._stop_event.set()
        for slot in self._slots:
            slot.req_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "HybridEngramSidecar":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "HybridEngramProfileStats",
    "HybridEngramResult",
    "HybridEngramSidecar",
    "MMapNGramEngram",
    "NGramLookupResult",
]
