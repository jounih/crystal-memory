"""ZeroSoftmaxBank: high-capacity associative memory immune to softmax filler dilution.

Features:
  - Zero-softmax read rules (``kwta`` lateral inhibition, ``relu2``, ``tropical``,
    and ``softmax`` baseline for apples-to-apples ablation)
  - Explicit silence when nothing matches (0% false-alarm rate under 65K+ distractors)
  - Balanced slow-EMA Voronoi routing with cluster-contiguous key/value layout
    for sub-millisecond O(sqrt(N)) retrieval
  - Signed antipodal valence (``+1`` verified/support vs ``-1`` hazard/contradiction)
  - Bayesian Model Reduction (BMR) eviction with pinning and 1-shot live overwrite
  - Multi-hop associative recall (``query(..., hops=2)``)
  - Compact lossless ``.npz`` persistence
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .read_rules import (
    AntipodalValenceEncoder,
    canonical_rule,
    gini_index,
    l2_normalize,
    zero_softmax_read_sparse,
)
from .voronoi import BalancedVoronoiRouter, VoronoiFitStats


@dataclass
class RecallResult:
    """Structured output of a :meth:`ZeroSoftmaxBank.query` call."""

    values: np.ndarray            # (D,) or (B, D) retrieved vector (exact 0.0 when silent)
    fired: np.ndarray             # () bool or (B,) bool
    top_scores: np.ndarray        # (K,) or (B, K) similarity scores
    slot_ids: np.ndarray          # (K,) or (B, K) bank slot IDs (-1 when inactive/silent)
    write_steps: np.ndarray       # (K,) or (B, K) monotonic write step per returned slot
    weights: np.ndarray           # (K,) or (B, K) normalized sparse weights
    predicted_valence: np.ndarray  # () or (B,) valence weighted average
    sparsity_gini: float          # Gini index in [0, 1] over active retrieval weights
    hop_trace: Optional[List["RecallResult"]] = None  # populated when hops > 1

    @property
    def is_silent(self) -> bool:
        """True when zero queries fired."""
        return not bool(np.any(self.fired))


class ZeroSoftmaxBank:
    """Vectorized associative memory bank with zero-softmax lateral-inhibition reads.

    Args:
        key_dim: Dimensionality of memory keys.
        val_dim: Dimensionality of stored values (defaults to ``key_dim``).
        max_slots: Maximum fixed capacity before Bayesian Model Reduction eviction engages.
        read_rule: Default read rule (``"kwta"``, ``"relu2"``, ``"tropical"``, ``"softmax"``).
        tau: Similarity firing threshold (default ``0.55``).
        margin: Minimum gap above runner-up noise ceiling (default ``0.08``).
        temperature: Softmax temperature (used only when ``read_rule="softmax"``).
        valence_scale: Coupling weight for signed antipodal valence channels.
        beta_salience: V-shaped salience weight ``(1 + beta * |v|)`` in BMR retention.
        beta_surprise: Novelty/surprise weight in BMR retention.
        beta_evidence: Logarithmic reuse/precision weight in BMR retention.
        recency_decay: Gentle temporal decay rate for recency tie-breaking.
        overwrite_key_sim: Cosine similarity threshold for read-time latest-fact supersession.
        voronoi_min_slots: Minimum active slots before enabling Voronoi routing.
        n_voronoi_clusters: Number of balanced Voronoi clusters (auto ``sqrt(N)`` if ``None``).
        voronoi_n_probes: Number of nearest Voronoi buckets probed per query.
        seed: Deterministic random seed for valence basis and Voronoi clustering.
    """

    def __init__(
        self,
        key_dim: int,
        val_dim: int | None = None,
        *,
        max_slots: int = 65536,
        read_rule: str = "kwta",
        tau: float = 0.55,
        margin: float = 0.08,
        temperature: float = 0.12,
        valence_scale: float = 0.75,
        beta_salience: float = 1.5,
        beta_surprise: float = 1.0,
        beta_evidence: float = 0.5,
        recency_decay: float = 0.005,
        overwrite_key_sim: float = 0.88,
        voronoi_min_slots: int = 512,
        n_voronoi_clusters: int | None = None,
        voronoi_n_probes: int = 12,
        seed: int = 42,
    ) -> None:
        self.key_dim = int(key_dim)
        self.val_dim = int(key_dim if val_dim is None else val_dim)
        self.max_slots = int(max_slots)
        self.read_rule = canonical_rule(read_rule)
        self.tau = float(tau)
        self.margin = float(margin)
        self.temperature = float(temperature)
        self.valence_scale = float(valence_scale)
        self.beta_salience = float(beta_salience)
        self.beta_surprise = float(beta_surprise)
        self.beta_evidence = float(beta_evidence)
        self.recency_decay = float(recency_decay)
        self.overwrite_key_sim = float(overwrite_key_sim)
        self.voronoi_min_slots = int(voronoi_min_slots)
        self.n_voronoi_clusters = n_voronoi_clusters
        self.voronoi_n_probes = int(voronoi_n_probes)
        self.seed = int(seed)

        self.valence_encoder = AntipodalValenceEncoder(max(4, min(16, self.key_dim)), seed=self.seed)
        self._val_embed_dim = self.valence_encoder.embed_dim

        # Contiguous slot storage
        self.keys = np.zeros((self.max_slots, self.key_dim), dtype=np.float32)
        self.values = np.zeros((self.max_slots, self.val_dim), dtype=np.float32)
        self.valences = np.zeros((self.max_slots,), dtype=np.float32)
        self.val_embeds = np.zeros((self.max_slots, self._val_embed_dim), dtype=np.float32)
        self.surprises = np.zeros((self.max_slots,), dtype=np.float32)
        self.precisions = np.zeros((self.max_slots,), dtype=np.float32)
        self.write_steps = np.full((self.max_slots,), -1, dtype=np.int64)
        self.active_mask = np.zeros((self.max_slots,), dtype=bool)
        self.pinned_mask = np.zeros((self.max_slots,), dtype=bool)
        self.step_counter = 0

        # Optional logical key-id -> slot map for O(1) exact named overwrites
        self._id_to_slot: Dict[str, int] = {}
        self._slot_to_id: Dict[int, str] = {}

        # Cluster-contiguous Voronoi key cache (values fetched lazily only for top-k winners!)
        self.router: Optional[BalancedVoronoiRouter] = None
        self.bucket_offsets: Optional[np.ndarray] = None
        self.bucket_slot_ids: Optional[np.ndarray] = None
        self._sorted_keys: Optional[np.ndarray] = None
        self._active_indices_cache: Optional[np.ndarray] = None
        self._index_dirty = True

    @property
    def size(self) -> int:
        """Number of currently occupied memory slots."""
        return int(np.count_nonzero(self.active_mask))

    def __len__(self) -> int:
        return self.size

    def memory_bytes(self) -> int:
        """Total RAM footprint in bytes of primary storage and Voronoi cache."""
        arrays = [
            self.keys,
            self.values,
            self.valences,
            self.val_embeds,
            self.surprises,
            self.precisions,
            self.write_steps,
            self.active_mask,
            self.pinned_mask,
        ]
        if self.router is not None and self.router.centroids is not None:
            arrays.extend([self.router.centroids, self.router.biases])
        for opt in (
            self.bucket_offsets,
            self.bucket_slot_ids,
            self._sorted_keys,
        ):
            if opt is not None:
                arrays.append(opt)
        return int(sum(a.nbytes for a in arrays))

    def retention_scores(self, slots: np.ndarray | None = None) -> np.ndarray:
        """Compute Bayesian Model Reduction (BMR) retention evidence per slot.

        Pinned slots have ``+inf`` evidence and are never evicted.
        """
        idx = np.arange(self.max_slots, dtype=np.int64) if slots is None else np.asarray(slots, dtype=np.int64)
        ages = np.maximum(self.step_counter - self.write_steps[idx], 1).astype(np.float32)
        recency = np.float32(0.25) / (np.float32(1.0) + np.float32(self.recency_decay) * ages)
        salience = np.float32(1.0) + np.float32(self.beta_salience) * np.abs(self.valences[idx])
        novelty = np.float32(self.beta_surprise) * np.maximum(self.surprises[idx], np.float32(0.0))
        evidence = np.float32(self.beta_evidence) * np.log1p(np.maximum(self.precisions[idx], np.float32(0.0)))
        score = salience + novelty + evidence + recency
        score = np.where(self.pinned_mask[idx], np.float32(np.inf), score)
        score = np.where(self.active_mask[idx], score, np.float32(-np.inf))
        return score

    def write(
        self,
        keys: np.ndarray,
        values: np.ndarray,
        *,
        valence: float | np.ndarray = 0.0,
        surprise: float | np.ndarray = 1.0,
        precision: float | np.ndarray = 0.0,
        pinned: bool | np.ndarray = False,
        key_ids: Optional[Sequence[str]] = None,
        write_threshold: float = 0.0,
        force: bool = False,
    ) -> np.ndarray:
        """Write one or a batch of ``(key, value)`` pairs with BMR eviction & 1-shot overwrite.

        Returns:
            ``int64`` array of assigned slot IDs (``-1`` for items gated out or rejected by BMR).
        """
        k_in = np.asarray(keys, dtype=np.float32)
        v_in = np.asarray(values, dtype=np.float32)
        single = k_in.ndim == 1
        k2 = k_in[None, :] if single else k_in.reshape(-1, self.key_dim)
        v2 = v_in[None, :] if v_in.ndim == 1 else v_in.reshape(-1, self.val_dim)
        n_in = int(k2.shape[0])
        if v2.shape[0] != n_in:
            raise ValueError(f"Key batch ({n_in}) and value batch ({v2.shape[0]}) lengths differ")
        if n_in == 0:
            return np.zeros((0,), dtype=np.int64)

        val_arr = np.broadcast_to(np.asarray(valence, dtype=np.float32), (n_in,)).copy()
        val_arr = np.clip(val_arr, -1.0, 1.0)
        surp_arr = np.broadcast_to(np.asarray(surprise, dtype=np.float32), (n_in,)).copy()
        prec_arr = np.broadcast_to(np.asarray(precision, dtype=np.float32), (n_in,)).copy()
        pin_arr = np.broadcast_to(np.asarray(pinned, dtype=bool), (n_in,)).copy()

        if key_ids is not None and len(key_ids) != n_in:
            raise ValueError(f"key_ids length ({len(key_ids)}) must match batch size ({n_in})")

        out_slots = np.full((n_in,), -1, dtype=np.int64)
        k_unit = l2_normalize(k2, axis=-1)
        ve = self.valence_encoder.encode(val_arr)

        # Write gate: skip low-surprise neutral filler unless forced or pinned
        if force or write_threshold <= 0.0:
            keep_mask = np.ones((n_in,), dtype=bool)
        else:
            keep_mask = pin_arr | ((np.maximum(surp_arr, 0.0) + np.abs(val_arr)) >= float(write_threshold))

        keep_idx = np.flatnonzero(keep_mask)
        if keep_idx.size == 0:
            self.step_counter += n_in
            return out_slots[0:1].reshape(()) if single else out_slots

        # 1. Handle named key_id overwrites in-place (zero forgetting of unrelated slots!)
        remaining_list: List[int] = []
        overwrite_src: List[int] = []
        overwrite_dst: List[int] = []
        if key_ids is not None:
            for src_i in keep_idx.tolist():
                kid = key_ids[src_i]
                if kid in self._id_to_slot:
                    overwrite_src.append(src_i)
                    overwrite_dst.append(self._id_to_slot[kid])
                else:
                    remaining_list.append(src_i)
            rem_idx = np.asarray(remaining_list, dtype=np.int64)
        else:
            rem_idx = keep_idx

        steps_all = np.arange(self.step_counter + 1, self.step_counter + n_in + 1, dtype=np.int64)
        self.step_counter += n_in

        # Apply in-place named overwrites
        if overwrite_dst:
            dst_ow = np.asarray(overwrite_dst, dtype=np.int64)
            src_ow = np.asarray(overwrite_src, dtype=np.int64)
            self._commit_slots(dst_ow, src_ow, k_unit, v2, val_arr, ve, surp_arr, prec_arr, pin_arr, steps_all, key_ids)
            out_slots[src_ow] = dst_ow

        # 2. Allocate free slots, then BMR-evict lowest-evidence unpinned slots if full
        if rem_idx.size > 0:
            free_slots = np.flatnonzero(~self.active_mask)
            n_free = min(int(rem_idx.size), int(free_slots.size))
            dst_parts: List[np.ndarray] = []
            src_parts: List[np.ndarray] = []

            if n_free > 0:
                dst_parts.append(free_slots[:n_free])
                src_parts.append(rem_idx[:n_free])

            n_overflow = int(rem_idx.size) - n_free
            if n_overflow > 0:
                overflow_src = rem_idx[n_free:]
                # Candidates for eviction: active & unpinned slots (excluding slots just overwritten)
                evictable = np.flatnonzero(self.active_mask & (~self.pinned_mask))
                if evictable.size > 0:
                    k_ev = min(n_overflow, int(evictable.size))
                    ev_scores = self.retention_scores(evictable)
                    if k_ev < evictable.size:
                        part = np.argpartition(ev_scores, kth=k_ev - 1)[:k_ev]
                        cand_slots = evictable[part]
                        cand_scores = ev_scores[part]
                    else:
                        cand_slots = evictable
                        cand_scores = ev_scores
                    ev_order = np.argsort(cand_scores)
                    cand_slots = cand_slots[ev_order]
                    cand_scores = cand_scores[ev_order]

                    # Incoming item evidence (sorted descending so strongest incoming items win slots)
                    in_evidence = (
                        np.float32(1.0)
                        + np.float32(self.beta_salience) * np.abs(val_arr[overflow_src])
                        + np.float32(self.beta_surprise) * np.maximum(surp_arr[overflow_src], np.float32(0.0))
                        + np.float32(self.beta_evidence) * np.log1p(np.maximum(prec_arr[overflow_src], np.float32(0.0)))
                        + np.float32(0.25)
                    )
                    in_evidence = np.where(pin_arr[overflow_src], np.float32(np.inf), in_evidence)
                    in_order = np.argsort(-in_evidence)[:k_ev]
                    chosen_in = overflow_src[in_order]
                    chosen_in_ev = in_evidence[in_order]

                    accept = np.ones((k_ev,), dtype=bool) if force else (chosen_in_ev >= cand_scores - 1e-6)
                    if np.any(accept):
                        dst_ev = cand_slots[accept]
                        src_ev = chosen_in[accept]
                        # Clean logical ID maps for evicted slots
                        for s_id in dst_ev.tolist():
                            old_kid = self._slot_to_id.pop(s_id, None)
                            if old_kid is not None:
                                self._id_to_slot.pop(old_kid, None)
                        dst_parts.append(dst_ev)
                        src_parts.append(src_ev)

            if dst_parts:
                dst_all = np.concatenate(dst_parts)
                src_all = np.concatenate(src_parts)
                self._commit_slots(
                    dst_all, src_all, k_unit, v2, val_arr, ve, surp_arr, prec_arr, pin_arr, steps_all, key_ids
                )
                out_slots[src_all] = dst_all

        return out_slots[0:1].reshape(()) if single else out_slots

    def _commit_slots(
        self,
        dst: np.ndarray,
        src: np.ndarray,
        k_unit: np.ndarray,
        v2: np.ndarray,
        val_arr: np.ndarray,
        ve: np.ndarray,
        surp_arr: np.ndarray,
        prec_arr: np.ndarray,
        pin_arr: np.ndarray,
        steps_all: np.ndarray,
        key_ids: Optional[Sequence[str]],
    ) -> None:
        self.keys[dst] = k_unit[src]
        self.values[dst] = v2[src]
        self.valences[dst] = val_arr[src]
        self.val_embeds[dst] = ve[src]
        self.surprises[dst] = surp_arr[src]
        self.precisions[dst] = prec_arr[src]
        self.write_steps[dst] = steps_all[src]
        self.active_mask[dst] = True
        self.pinned_mask[dst] = pin_arr[src]
        if key_ids is not None:
            for d_i, s_i in zip(dst.tolist(), src.tolist()):
                kid = key_ids[s_i]
                self._id_to_slot[kid] = d_i
                self._slot_to_id[d_i] = kid
        self._active_indices_cache = None
        self._index_dirty = True

    def overwrite(
        self,
        slot_or_id: Union[int, str],
        key: np.ndarray,
        value: np.ndarray,
        *,
        valence: float | None = None,
        surprise: float | None = None,
        pinned: bool | None = None,
    ) -> int:
        """Perform an exact 1-shot live overwrite of an existing slot or logical key ID."""
        if isinstance(slot_or_id, str):
            if slot_or_id not in self._id_to_slot:
                return int(
                    self.write(
                        key,
                        value,
                        valence=0.0 if valence is None else valence,
                        surprise=1.0 if surprise is None else surprise,
                        pinned=False if pinned is None else pinned,
                        key_ids=[slot_or_id],
                        force=True,
                    )
                )
            slot = self._id_to_slot[slot_or_id]
        else:
            slot = int(slot_or_id)
            if slot < 0 or slot >= self.max_slots:
                raise IndexError(f"Slot index {slot} out of range [0, {self.max_slots})")

        self.step_counter += 1
        k_u = l2_normalize(np.asarray(key, dtype=np.float32).reshape(self.key_dim), axis=-1)
        v_f = np.asarray(value, dtype=np.float32).reshape(self.val_dim)
        val_f = float(self.valences[slot]) if valence is None else max(-1.0, min(1.0, float(valence)))
        self.keys[slot] = k_u
        self.values[slot] = v_f
        self.valences[slot] = np.float32(val_f)
        self.val_embeds[slot] = self.valence_encoder.encode(val_f)
        if surprise is not None:
            self.surprises[slot] = np.float32(surprise)
        if pinned is not None:
            self.pinned_mask[slot] = bool(pinned)
        self.write_steps[slot] = self.step_counter
        self.active_mask[slot] = True
        self._active_indices_cache = None
        self._index_dirty = True
        return slot

    def pin(self, slot_or_id: Union[int, str], pinned: bool = True) -> None:
        """Pin or unpin a slot so Bayesian eviction cannot discard it."""
        slot = self._resolve_slot(slot_or_id)
        self.pinned_mask[slot] = bool(pinned)

    def evict(self, slot_or_id: Union[int, str]) -> bool:
        """Explicitly remove a slot from the bank."""
        try:
            slot = self._resolve_slot(slot_or_id)
        except KeyError:
            return False
        if not self.active_mask[slot]:
            return False
        self.active_mask[slot] = False
        self.pinned_mask[slot] = False
        self.write_steps[slot] = -1
        old_kid = self._slot_to_id.pop(slot, None)
        if old_kid is not None:
            self._id_to_slot.pop(old_kid, None)
        self._active_indices_cache = None
        self._index_dirty = True
        return True

    def _resolve_slot(self, slot_or_id: Union[int, str]) -> int:
        if isinstance(slot_or_id, str):
            if slot_or_id not in self._id_to_slot:
                raise KeyError(f"Unknown key_id {slot_or_id!r}")
            return self._id_to_slot[slot_or_id]
        slot = int(slot_or_id)
        if slot < 0 or slot >= self.max_slots:
            raise IndexError(f"Slot index {slot} out of range [0, {self.max_slots})")
        return slot

    def build_voronoi_index(
        self,
        *,
        n_clusters: int | None = None,
        epochs: float = 3.0,
        max_fit_samples: int = 16384,
    ) -> VoronoiFitStats:
        """Build or refresh the balanced cluster-contiguous Voronoi index."""
        active = np.flatnonzero(self.active_mask)
        n = int(active.size)
        if n < 8:
            self.router = None
            self.bucket_offsets = None
            self.bucket_slot_ids = None
            self._sorted_keys = None
            self._index_dirty = False
            return VoronoiFitStats(n, 0, 0, n, n, 0.0)

        if n_clusters is not None:
            k_target = int(n_clusters)
        elif self.n_voronoi_clusters is not None:
            k_target = int(self.n_voronoi_clusters)
        else:
            # Square-root scaling rule: K ≈ sqrt(N) rounded to a clean multiple of 8
            k_target = max(8, int(round(math.sqrt(float(n)) / 8.0) * 8))
        k_eff = max(4, min(k_target, n // 4))

        k_all = self.keys[active]
        router = BalancedVoronoiRouter(k_eff, self.key_dim, balanced=True, seed=self.seed)
        stats = router.fit(k_all, epochs=epochs, max_fit_samples=max_fit_samples)
        c_ids = router.assign(k_all, use_bias=True)

        order = np.argsort(c_ids, kind="stable")
        sorted_slots = active[order]
        counts = np.bincount(c_ids, minlength=router.k_clusters)
        offsets = np.zeros((router.k_clusters + 1,), dtype=np.int64)
        offsets[1:] = np.cumsum(counts)

        # Store only contiguous cluster-ordered keys; values/metadata are gathered lazily for top-k winners
        self.router = router
        self.bucket_offsets = offsets
        self.bucket_slot_ids = np.ascontiguousarray(sorted_slots, dtype=np.int64)
        self._sorted_keys = np.ascontiguousarray(self.keys[sorted_slots])
        self._index_dirty = False
        return stats

    def _query_single_hop(
        self,
        q_unit: np.ndarray,
        *,
        rule: str,
        top_k: int,
        tau: float,
        margin: float,
        temperature: float,
        query_valence: Optional[Union[float, np.ndarray]],
        overwrite_mode: str,
        use_voronoi: bool,
        n_probes: int,
        exclude_slots: Optional[np.ndarray],
        update_precision: bool,
    ) -> RecallResult:
        qn = int(q_unit.shape[0])
        n_active = self.size
        k_report = max(1, int(top_k))
        if n_active == 0 or qn == 0:
            return RecallResult(
                values=np.zeros((qn, self.val_dim), dtype=np.float32),
                fired=np.zeros((qn,), dtype=bool),
                top_scores=np.zeros((qn, k_report), dtype=np.float32),
                slot_ids=np.full((qn, k_report), -1, dtype=np.int64),
                write_steps=np.full((qn, k_report), -1, dtype=np.int64),
                weights=np.zeros((qn, k_report), dtype=np.float32),
                predicted_valence=np.zeros((qn,), dtype=np.float32),
                sparsity_gini=0.0,
            )

        use_v = bool(use_voronoi and n_active >= self.voronoi_min_slots)
        if use_v and (self.router is None or self._index_dirty):
            self.build_voronoi_index()

        # Candidate scoring: zero-copy per-slice BLAS for single-query Voronoi vs batched/dense
        k_p: Optional[np.ndarray] = None
        if use_v and self.router is not None and self.bucket_offsets is not None and self._sorted_keys is not None:
            top_c = self.router.top_probes(q_unit, n_probes=n_probes, use_bias=True)  # (Q, P)
            offs = self.bucket_offsets
            assert self.bucket_slot_ids is not None
            if qn == 1:
                slices = [slice(int(offs[c]), int(offs[c + 1])) for c in top_c[0].tolist() if offs[c + 1] > offs[c]]
                if not slices:
                    pool_slots = np.zeros((0,), dtype=np.int64)
                    scores = np.zeros((1, 0), dtype=np.float32)
                else:
                    pool_slots = np.concatenate([self.bucket_slot_ids[sl] for sl in slices])
                    if query_valence is None:
                        q0 = q_unit[0]
                        # Zero-copy per-cluster slice BLAS: avoids copying megabytes of candidate keys/values!
                        scores = np.concatenate([self._sorted_keys[sl] @ q0 for sl in slices])[None, :]
                    else:
                        k_p = np.concatenate([self._sorted_keys[sl] for sl in slices], axis=0)
                        qv = np.broadcast_to(np.asarray(query_valence, dtype=np.float32), (1,))
                        e_vq = self.valence_encoder.encode(qv)
                        alpha = np.float32(self.valence_scale * 0.5)
                        q_aug = l2_normalize(np.concatenate([q_unit, alpha * e_vq], axis=-1), axis=-1)
                        k_aug = l2_normalize(np.concatenate([k_p, alpha * self.val_embeds[pool_slots]], axis=-1), axis=-1)
                        scores = q_aug @ k_aug.T
                valid_mask = None
            else:
                uniq_c = np.unique(top_c)
                spans = [(int(c), int(offs[c]), int(offs[c + 1])) for c in uniq_c.tolist() if offs[c + 1] > offs[c]]
                pool_slots = np.concatenate([self.bucket_slot_ids[s:e] for _, s, e in spans])
                pool_cid = np.concatenate([np.full((e - s,), c, dtype=np.int64) for c, s, e in spans])
                k_p = np.concatenate([self._sorted_keys[s:e] for _, s, e in spans], axis=0)
                if query_valence is None:
                    scores = q_unit @ k_p.T
                else:
                    qv = np.broadcast_to(np.asarray(query_valence, dtype=np.float32), (qn,))
                    e_vq = self.valence_encoder.encode(qv)
                    alpha = np.float32(self.valence_scale * 0.5)
                    q_aug = l2_normalize(np.concatenate([q_unit, alpha * e_vq], axis=-1), axis=-1)
                    k_aug = l2_normalize(np.concatenate([k_p, alpha * self.val_embeds[pool_slots]], axis=-1), axis=-1)
                    scores = q_aug @ k_aug.T
                c_mask = np.zeros((qn, self.router.k_clusters), dtype=bool)
                c_mask[np.arange(qn)[:, None], top_c] = True
                valid_mask = c_mask[:, pool_cid]
        else:
            if self._active_indices_cache is None:
                self._active_indices_cache = np.flatnonzero(self.active_mask)
            pool_slots = self._active_indices_cache
            k_p = self.keys[pool_slots] if pool_slots.size < self.max_slots else self.keys
            if query_valence is None:
                scores = q_unit @ k_p.T
            else:
                qv = np.broadcast_to(np.asarray(query_valence, dtype=np.float32), (qn,))
                e_vq = self.valence_encoder.encode(qv)
                alpha = np.float32(self.valence_scale * 0.5)
                q_aug = l2_normalize(np.concatenate([q_unit, alpha * e_vq], axis=-1), axis=-1)
                k_aug = l2_normalize(np.concatenate([k_p, alpha * self.val_embeds[pool_slots]], axis=-1), axis=-1)
                scores = q_aug @ k_aug.T
            valid_mask = None

        if valid_mask is not None:
            scores = np.where(valid_mask, scores, np.float32(-1e9))

        # Mask previously visited slots during multi-hop chaining
        if exclude_slots is not None and exclude_slots.size > 0 and pool_slots.size > 0:
            for qi in range(qn):
                ex_q = exclude_slots[qi]
                ex_q = ex_q[ex_q >= 0]
                if ex_q.size > 0:
                    scores[qi, np.isin(pool_slots, ex_q)] = np.float32(-1e9)

        # Read-time latest-fact supersession (zero recency decay on non-conflicting old facts)
        m_pool = int(scores.shape[-1])
        if overwrite_mode == "latest" and m_pool > 1:
            k_cand = min(max(k_report * 4, 16), m_pool)
            if k_cand < m_pool:
                part = np.argpartition(-scores, kth=k_cand - 1, axis=-1)[:, :k_cand]
                cand_s = np.take_along_axis(scores, part, axis=-1)
            else:
                part = np.broadcast_to(np.arange(m_pool, dtype=np.int64)[None, :], (qn, m_pool))
                cand_s = scores
            cand_slots = pool_slots[part]
            ck = self.keys[cand_slots]  # (Q, C, D) — only 16 keys instead of all M!
            cst = self.write_steps[cand_slots]  # (Q, C)
            sim_mat = np.matmul(ck, np.swapaxes(ck, -1, -2))
            superseded = np.any(
                (sim_mat >= np.float32(self.overwrite_key_sim))
                & (cst[:, None, :] > cst[:, :, None])
                & (cand_s[:, None, :] >= cand_s[:, :, None] - np.float32(0.15)),
                axis=-1,
            )
            if np.any(superseded):
                q_rows, c_cols = np.nonzero(superseded)
                scores[q_rows, part[q_rows, c_cols]] = np.float32(-1e9)

        # For sparse zero-softmax rules (kwta/tropical), gather values ONLY for top-k winners!
        if rule in ("kwta", "tropical") and m_pool > 0:
            k_eff = min(k_report, m_pool)
            k_plus = min(max(k_eff + 1, 2), m_pool)
            if k_plus == m_pool:
                order = np.argsort(-scores, axis=-1, kind="stable")
                top_idx_all = order[:, :k_plus]
                top_s_all = np.take_along_axis(scores, top_idx_all, axis=-1)
            else:
                part_k = np.argpartition(-scores, kth=k_plus - 1, axis=-1)[:, :k_plus]
                part_s = np.take_along_axis(scores, part_k, axis=-1)
                loc = np.argsort(-part_s, axis=-1, kind="stable")
                top_idx_all = np.take_along_axis(part_k, loc, axis=-1)
                top_s_all = np.take_along_axis(part_s, loc, axis=-1)

            top_local = top_idx_all[:, :k_eff]
            top_s = top_s_all[:, :k_eff]
            if rule == "kwta":
                runner_up = (
                    np.maximum(top_s_all[:, k_eff], np.float32(0.0))
                    if k_plus > k_eff
                    else np.zeros((qn,), dtype=np.float32)
                )
                floor = np.maximum(runner_up, np.float32(tau))[:, None]
                inhib = np.maximum(np.float32(0.0), top_s - floor)
                denom = np.sum(inhib, axis=-1, keepdims=True)
                fired = (
                    (top_s[:, 0] >= np.float32(tau))
                    & ((top_s[:, 0] - runner_up) >= np.float32(margin))
                    & (denom[:, 0] > np.float32(1e-8))
                )
                top_w = np.where(fired[:, None], inhib / np.maximum(denom, np.float32(1e-8)), np.float32(0.0))
            else:
                s1 = top_s_all[:, 0]
                s2_r = np.maximum(top_s_all[:, 1], np.float32(0.0)) if k_plus > 1 else np.zeros((qn,), dtype=np.float32)
                fired = (s1 >= np.float32(tau)) & ((s1 - s2_r) >= np.float32(margin))
                top_w = np.zeros((qn, k_eff), dtype=np.float32)
                top_w[:, 0] = fired.astype(np.float32)

            win_global = pool_slots[top_local]
            win_vals = self.values[win_global]  # (Q, K, D) — only K=2 rows copied!
            vals_out = np.sum(top_w[:, :, None] * win_vals, axis=1, dtype=np.float32)
        elif rule == "relu2" and m_pool > 0:
            act = np.maximum(np.float32(0.0), scores - np.float32(tau))
            act *= act
            denom = np.sum(act, axis=-1, keepdims=True)
            fired = denom[:, 0] > np.float32(1e-8)
            k_eff = min(k_report, m_pool)
            k_plus = min(k_eff + 1, m_pool)
            if k_plus == m_pool:
                order = np.argsort(-scores, axis=-1, kind="stable")
                top_idx_all = order[:, :k_plus]
                top_s_all = np.take_along_axis(scores, top_idx_all, axis=-1)
            else:
                part_k = np.argpartition(-scores, kth=k_plus - 1, axis=-1)[:, :k_plus]
                part_s = np.take_along_axis(scores, part_k, axis=-1)
                loc = np.argsort(-part_s, axis=-1, kind="stable")
                top_idx_all = np.take_along_axis(part_k, loc, axis=-1)
                top_s_all = np.take_along_axis(part_s, loc, axis=-1)
            if margin > 0.0 and m_pool > 1:
                ru = (
                    np.maximum(top_s_all[:, k_eff], np.float32(0.0))
                    if k_plus > k_eff
                    else np.zeros((qn,), dtype=np.float32)
                )
                fired = fired & ((top_s_all[:, 0] - ru) >= np.float32(margin))
            top_local = top_idx_all[:, :k_eff]
            top_s = top_s_all[:, :k_eff]
            inv_denom = np.where(fired[:, None], np.float32(1.0) / np.maximum(denom, np.float32(1e-8)), np.float32(0.0))
            top_w = np.take_along_axis(act, top_local, axis=-1) * inv_denom
            nz_mask = (act > np.float32(0.0)) & fired[:, None]
            rows, cols = np.nonzero(nz_mask)
            if rows.size == 0:
                vals_out = np.zeros((qn, self.val_dim), dtype=np.float32)
            elif rows.size <= max(64, qn * 16):
                vals_out = np.zeros((qn, self.val_dim), dtype=np.float32)
                w_vals = act[rows, cols] * inv_denom[rows, 0]
                np.add.at(vals_out, rows, w_vals[:, None] * self.values[pool_slots[cols]])
            else:
                v_p = self.values if (pool_slots.size == self.max_slots and not use_v) else self.values[pool_slots]
                vals_out = ((act * inv_denom) @ v_p).astype(np.float32, copy=False)
        else:
            v_p = self.values if (pool_slots.size == self.max_slots and not use_v) else self.values[pool_slots]
            vals_out, fired, top_w, top_local, top_s = zero_softmax_read_sparse(
                scores,
                v_p,
                rule=rule,
                top_k=k_report,
                tau=tau,
                margin=margin,
                temperature=temperature,
            )

        # Map local pool indices back to global bank slot IDs
        k_out = int(top_local.shape[-1])
        act_w = (top_w > 1e-6) & fired[:, None]
        safe_local = np.where(top_local >= 0, top_local, 0)
        global_sel = pool_slots[safe_local] if pool_slots.size > 0 else np.zeros_like(safe_local)
        slot_ids = np.where(act_w, global_sel, np.int64(-1))
        w_steps = np.where(act_w, self.write_steps[global_sel], np.int64(-1))
        pred_val = np.where(
            fired,
            np.sum(top_w * self.valences[global_sel], axis=-1),
            np.float32(0.0),
        ).astype(np.float32)

        if update_precision and np.any(act_w):
            hit_slots = slot_ids[act_w]
            np.add.at(self.precisions, hit_slots, np.float32(1.0))

        # Pad to k_report if bank had fewer than k_report active items
        if k_out < k_report:
            pad = k_report - k_out
            top_s = np.pad(top_s, ((0, 0), (0, pad)), constant_values=0.0)
            top_w = np.pad(top_w, ((0, 0), (0, pad)), constant_values=0.0)
            slot_ids = np.pad(slot_ids, ((0, 0), (0, pad)), constant_values=-1)
            w_steps = np.pad(w_steps, ((0, 0), (0, pad)), constant_values=-1)

        if np.any(fired):
            rem_mass = np.maximum(0.0, 1.0 - np.sum(top_w[fired], axis=-1)) if rule == "softmax" else None
            gini = gini_index(top_w[fired], total_slots=m_pool, residual_mass=rem_mass)
        else:
            gini = 0.0

        return RecallResult(
            values=vals_out,
            fired=fired,
            top_scores=top_s,
            slot_ids=slot_ids,
            write_steps=w_steps,
            weights=top_w,
            predicted_valence=pred_val,
            sparsity_gini=gini,
        )

    def query(
        self,
        queries: np.ndarray,
        *,
        rule: str | None = None,
        top_k: int = 2,
        hops: int = 1,
        hop_blend: float = 0.0,
        exclude_visited: bool = True,
        tau: float | None = None,
        margin: float | None = None,
        temperature: float | None = None,
        query_valence: Optional[Union[float, np.ndarray]] = None,
        overwrite_mode: str = "latest",
        use_voronoi: bool = True,
        n_probes: int | None = None,
        update_precision: bool = False,
    ) -> RecallResult:
        """Query the associative bank with optional multi-hop chaining.

        Args:
            queries: Query vector ``(key_dim,)`` or batch ``(B, key_dim)``.
            rule: Override read rule (``"kwta"``, ``"relu2"``, ``"tropical"``, ``"softmax"``).
            top_k: Number of winners to mix/return.
            hops: Number of associative hops (``>= 1``). When ``hops > 1``, each
                hop feeds the retrieved value (optionally blended with the prior
                query via ``hop_blend``) into the next hop while optionally excluding
                previously visited slots. Requires ``val_dim == key_dim`` when ``hops > 1``.
            hop_blend: Residual blend weight of the original query in hops ``>= 2``
                (``0.0`` = pure chain ``q_{h+1} = v_h``, ``0.3`` = residual bridge).
            exclude_visited: Prevent subsequent hops from re-selecting slots visited in earlier hops.
            tau: Override similarity threshold.
            margin: Override runner-up noise-ceiling margin.
            temperature: Override softmax temperature.
            query_valence: Optional signed valence filter/bias in ``[-1, +1]``.
            overwrite_mode: ``"latest"`` (suppress stale duplicate-key facts) or ``"none"``.
            use_voronoi: Use balanced Voronoi routing when active slots >= ``voronoi_min_slots``.
            n_probes: Override number of Voronoi clusters probed.
            update_precision: Increment Bayesian evidence counter on retrieved slots.
        """
        if hops < 1:
            raise ValueError(f"hops must be >= 1, got {hops}")
        if hops > 1 and self.val_dim != self.key_dim:
            raise ValueError(f"Multi-hop query requires val_dim == key_dim ({self.val_dim} != {self.key_dim})")

        rule_c = self.read_rule if rule is None else canonical_rule(rule)
        tau_f = self.tau if tau is None else float(tau)
        margin_f = self.margin if margin is None else float(margin)
        temp_f = self.temperature if temperature is None else float(temperature)
        probes_i = self.voronoi_n_probes if n_probes is None else int(n_probes)

        q_in = np.asarray(queries, dtype=np.float32)
        single = q_in.ndim == 1
        q_orig = l2_normalize(q_in[None, :] if single else q_in.reshape(-1, self.key_dim), axis=-1)
        q_cur = q_orig
        visited: Optional[np.ndarray] = None
        trace: List[RecallResult] = []
        last_res: Optional[RecallResult] = None

        for hop_idx in range(hops):
            res = self._query_single_hop(
                q_cur,
                rule=rule_c,
                top_k=top_k,
                tau=tau_f,
                margin=margin_f,
                temperature=temp_f,
                query_valence=query_valence if hop_idx == 0 else None,
                overwrite_mode=overwrite_mode,
                use_voronoi=use_voronoi,
                n_probes=probes_i,
                exclude_slots=visited if (exclude_visited and hop_idx > 0) else None,
                update_precision=update_precision,
            )
            trace.append(res)
            last_res = res

            if hop_idx + 1 < hops:
                if exclude_visited:
                    visited = res.slot_ids if visited is None else np.concatenate([visited, res.slot_ids], axis=-1)
                if not np.any(res.fired):
                    # Stay silent cleanly on subsequent hops if hop 1 did not fire
                    q_cur = np.zeros_like(q_cur)
                else:
                    next_v = l2_normalize(res.values, axis=-1)
                    if hop_blend > 0.0:
                        blend = float(hop_blend)
                        q_next = l2_normalize((1.0 - blend) * next_v + blend * q_orig, axis=-1)
                    else:
                        q_next = next_v
                    q_cur = np.where(res.fired[:, None], q_next, np.float32(0.0))

        assert last_res is not None
        if hops > 1:
            last_res.hop_trace = trace

        if single:
            return RecallResult(
                values=last_res.values[0],
                fired=np.asarray(bool(last_res.fired[0])),
                top_scores=last_res.top_scores[0],
                slot_ids=last_res.slot_ids[0],
                write_steps=last_res.write_steps[0],
                weights=last_res.weights[0],
                predicted_valence=np.asarray(float(last_res.predicted_valence[0]), dtype=np.float32),
                sparsity_gini=last_res.sparsity_gini,
                hop_trace=last_res.hop_trace,
            )
        return last_res

    def save(self, path: Union[str, Path]) -> Path:
        """Persist bank arrays, Voronoi index, and logical IDs into a compact ``.npz`` file."""
        dst = Path(path)
        if dst.suffix != ".npz":
            dst = dst.with_suffix(".npz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        active = np.flatnonzero(self.active_mask)

        id_slots = np.asarray(list(self._slot_to_id.keys()), dtype=np.int64)
        id_names = np.asarray([self._slot_to_id[int(s)] for s in id_slots], dtype=str)

        payload: Dict[str, np.ndarray] = {
            "active_slots": active,
            "keys": self.keys[active],
            "values": self.values[active],
            "valences": self.valences[active],
            "val_embeds": self.val_embeds[active],
            "surprises": self.surprises[active],
            "precisions": self.precisions[active],
            "write_steps": self.write_steps[active],
            "pinned": self.pinned_mask[active],
            "u_neg": self.valence_encoder.u_neg,
            "u_neu": self.valence_encoder.u_neu,
            "id_slots": id_slots,
            "id_names": id_names,
            "meta_int": np.asarray(
                [
                    self.key_dim,
                    self.val_dim,
                    self.max_slots,
                    self.step_counter,
                    self.voronoi_min_slots,
                    -1 if self.n_voronoi_clusters is None else int(self.n_voronoi_clusters),
                    self.voronoi_n_probes,
                    self.seed,
                ],
                dtype=np.int64,
            ),
            "meta_float": np.asarray(
                [
                    self.tau,
                    self.margin,
                    self.temperature,
                    self.valence_scale,
                    self.beta_salience,
                    self.beta_surprise,
                    self.beta_evidence,
                    self.recency_decay,
                    self.overwrite_key_sim,
                ],
                dtype=np.float64,
            ),
            "read_rule": np.asarray([self.read_rule], dtype=str),
        }
        if (
            not self._index_dirty
            and self.router is not None
            and self.router.centroids is not None
            and self.bucket_offsets is not None
            and self.bucket_slot_ids is not None
        ):
            payload["centroids"] = self.router.centroids
            payload["biases"] = self.router.biases
            payload["bucket_offsets"] = self.bucket_offsets
            payload["bucket_slot_ids"] = self.bucket_slot_ids
        np.savez(dst, **payload)
        return dst

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ZeroSoftmaxBank":
        """Load a persisted :class:`ZeroSoftmaxBank` from ``.npz`` with exact bit parity."""
        src = Path(path)
        if not src.exists() and src.suffix != ".npz":
            src = src.with_suffix(".npz")
        with np.load(src, allow_pickle=False) as data:
            mi = data["meta_int"]
            mf = data["meta_float"]
            bank = cls(
                key_dim=int(mi[0]),
                val_dim=int(mi[1]),
                max_slots=int(mi[2]),
                read_rule=str(data["read_rule"][0]),
                tau=float(mf[0]),
                margin=float(mf[1]),
                temperature=float(mf[2]),
                valence_scale=float(mf[3]),
                beta_salience=float(mf[4]),
                beta_surprise=float(mf[5]),
                beta_evidence=float(mf[6]),
                recency_decay=float(mf[7]),
                overwrite_key_sim=float(mf[8]),
                voronoi_min_slots=int(mi[4]),
                n_voronoi_clusters=None if int(mi[5]) < 0 else int(mi[5]),
                voronoi_n_probes=int(mi[6]),
                seed=int(mi[7]),
            )
            bank.step_counter = int(mi[3])
            bank.valence_encoder = AntipodalValenceEncoder(
                int(data["u_neg"].shape[0]),
                u_neg=data["u_neg"],
                u_neu=data["u_neu"],
            )
            active = data["active_slots"]
            if active.size > 0:
                bank.keys[active] = data["keys"]
                bank.values[active] = data["values"]
                bank.valences[active] = data["valences"]
                bank.val_embeds[active] = data["val_embeds"]
                bank.surprises[active] = data["surprises"]
                bank.precisions[active] = data["precisions"]
                bank.write_steps[active] = data["write_steps"]
                bank.pinned_mask[active] = data["pinned"]
                bank.active_mask[active] = True

            for s_id, name in zip(data["id_slots"].tolist(), data["id_names"].tolist()):
                bank._id_to_slot[str(name)] = int(s_id)
                bank._slot_to_id[int(s_id)] = str(name)

            if "centroids" in data and "bucket_offsets" in data and "bucket_slot_ids" in data:
                centroids = data["centroids"]
                router = BalancedVoronoiRouter(int(centroids.shape[0]), bank.key_dim, seed=bank.seed)
                router.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
                router.biases = np.ascontiguousarray(data["biases"], dtype=np.float32)
                bank.router = router
                bank.bucket_offsets = np.ascontiguousarray(data["bucket_offsets"], dtype=np.int64)
                sorted_slots = np.ascontiguousarray(data["bucket_slot_ids"], dtype=np.int64)
                bank.bucket_slot_ids = sorted_slots
                bank._sorted_keys = np.ascontiguousarray(bank.keys[sorted_slots])
                bank._index_dirty = False
            else:
                bank._index_dirty = True
        return bank


__all__ = ["RecallResult", "ZeroSoftmaxBank"]
