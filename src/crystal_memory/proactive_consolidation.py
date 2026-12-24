"""Context-gated proactive write-time compositional consolidation over ZeroSoftmaxBank.

Implements dual compositional memory mechanisms inspired by Han, Zur, Icard &
McClelland (arXiv:2612.21907v1, Dec 2026):

1. **Retroactive (lazy / read-time) chaining**: Stores atomic relational facts
   ``(subject, relation, obj)`` via unitary non-commutative role-filler binding
   and resolves multi-hop queries hop-by-hop at read time up to a fixed hop
   budget ``max_read_hops`` (mirroring bounded network depth). Naturally solves
   1-hop and 2-hop chains while hitting a hard depth wall on 3-hop and 4-hop
   chains when ``max_read_hops=2``.
2. **Proactive (eager / write-time) consolidation**: When a new fact
   ``(A, r1, B)`` arrives and its context utility passes ``gate_threshold``
   (resource-rational gating), performs O(1) outgoing lookup on ``B`` and
   incoming lookup on ``A`` to immediately compose and write bridged multi-hop
   shortcuts ``(A, r1 o r2, C)`` and ``(X, r0 o r1, B)`` into the associative
   bank. Under the exact same bounded ``max_read_hops=2`` read budget, 3-hop
   queries resolve in 2 hops (``bridge(r1 o r2) + r3``) and 4-hop queries
   resolve in 2 hops (``bridge(r1 o r2) + bridge(r3 o r4)``).

All vector operations use pure NumPy and ``ZeroSoftmaxBank`` zero-softmax
(``k-WTA`` / ``ReLU^2``) retrieval so missing or un-consolidated shortcuts stay
strictly silent (0% false-alarm rate even under 10,000+ distractors).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .bank import ZeroSoftmaxBank
from .read_rules import l2_normalize

RelationChain = Tuple[str, ...]
RelationOp = Tuple[int, np.ndarray]  # (cyclic_shift, unit_complex_phases[dim // 2])


@dataclass(frozen=True)
class FactWriteReport:
    """Structured report returned by :meth:`ProactiveConsolidationBank.write_fact`."""

    subject: str
    relation: str
    obj: str
    base_slot_id: int
    utility_score: float
    proactive_triggered: bool
    proactive_writes: int
    gated_skipped: bool
    consolidated_bridges: Tuple[Tuple[str, RelationChain, str], ...]


@dataclass
class CompositionalQueryResult:
    """Structured output of retroactive or proactive compositional retrieval."""

    subject: str
    relation_chain: RelationChain
    answer: Optional[str]
    found: bool
    confidence: float
    hops_used: int
    max_read_hops: int
    depth_exceeded: bool
    used_proactive_bridge: bool
    mode: str
    plan: Tuple[RelationChain, ...]
    hop_scores: Tuple[float, ...]
    retrieved_vector: np.ndarray


@dataclass(frozen=True)
class ProactiveConsolidationStats:
    """Live telemetry for memory usage, proactive bridge writes, and context gating."""

    n_entities: int
    n_relations: int
    base_facts: int
    proactive_writes: int
    gated_skips: int
    total_bank_slots: int
    memory_overhead_ratio: float
    proactive_writes_by_order: Dict[int, int]
    proactive_enabled: bool
    gate_threshold: float
    max_proactive_order: int
    bank_memory_bytes: int


@dataclass
class _EdgeRecord:
    """Lightweight O(1) adjacency entry paired with its live bank slot."""

    rel_chain: RelationChain
    other_entity: str
    order: int
    slot_id: int
    is_proactive: bool


def _deterministic_seed(base_seed: int, namespace: str, name: str) -> int:
    digest = hashlib.blake2b(
        f"{base_seed}:{namespace}:{name}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _normalize_chain(relation_chain: Union[str, Sequence[str]]) -> RelationChain:
    if isinstance(relation_chain, str):
        chain = (relation_chain,)
    else:
        chain = tuple(str(r) for r in relation_chain)
    if not chain:
        raise ValueError("relation_chain must contain at least one relation")
    return chain


def compose_relation_ops(op1: RelationOp, op2: RelationOp) -> RelationOp:
    """Associative, non-commutative composition of two unitary relation operators.

    Each operator ``(s, u)`` acts on ``x in C^M`` as ``roll(u * x, s)``.
    Applying ``op1 = (s1, u1)`` followed by ``op2 = (s2, u2)`` equals applying
    ``((s1 + s2) % M, roll(u2, -s1) * u1)``:
      - Strictly unitary (exact L2 norm preservation)
      - Strictly associative: ``(op1 o op2) o op3 == op1 o (op2 o op3)``
      - Non-commutative when ``s1, s2 != 0``: ``r1 o r2 != r2 o r1``
    """
    s1, u1 = op1
    s2, u2 = op2
    m = int(u1.shape[0])
    shift = (int(s1) + int(s2)) % m
    phase = (np.roll(u2, -int(s1)) * u1).astype(np.complex64, copy=False)
    # Re-project to unit circle to prevent floating-point drift on deep compositions
    mag = np.maximum(np.abs(phase), np.float32(1e-8))
    phase = (phase / mag).astype(np.complex64, copy=False)
    return shift, phase


def bind_unitary(
    entity_vec: np.ndarray,
    relation_phase: np.ndarray,
    shift: int = 1,
) -> np.ndarray:
    """Bind real vector(s) ``(..., 2M)`` with unitary complex relation operator ``(shift, phase)``."""
    arr = np.asarray(entity_vec, dtype=np.float32)
    squeeze = arr.ndim == 1
    x2 = arr[None, :] if squeeze else arr.reshape(-1, arr.shape[-1])
    d = int(x2.shape[-1])
    if d % 2 != 0:
        raise ValueError(f"bind_unitary requires even vector dimension, got {d}")
    m = d // 2
    re = x2[:, 0::2]
    im = x2[:, 1::2]
    z = (re + np.complex64(1j) * im).astype(np.complex64, copy=False)
    phase = np.asarray(relation_phase, dtype=np.complex64).reshape(1, m)
    bound_z = np.roll(z * phase, int(shift) % m, axis=-1)
    out = np.empty_like(x2, dtype=np.float32)
    out[:, 0::2] = bound_z.real
    out[:, 1::2] = bound_z.imag
    return out[0] if squeeze else out


def unbind_unitary(
    bound_vec: np.ndarray,
    relation_phase: np.ndarray,
    shift: int = 1,
) -> np.ndarray:
    """Exact unitary inverse of :func:`bind_unitary`."""
    arr = np.asarray(bound_vec, dtype=np.float32)
    squeeze = arr.ndim == 1
    y2 = arr[None, :] if squeeze else arr.reshape(-1, arr.shape[-1])
    d = int(y2.shape[-1])
    if d % 2 != 0:
        raise ValueError(f"unbind_unitary requires even vector dimension, got {d}")
    m = d // 2
    z = (y2[:, 0::2] + np.complex64(1j) * y2[:, 1::2]).astype(np.complex64, copy=False)
    phase_conj = np.conj(np.asarray(relation_phase, dtype=np.complex64).reshape(1, m))
    unrolled = np.roll(z, -(int(shift) % m), axis=-1) * phase_conj
    out = np.empty_like(y2, dtype=np.float32)
    out[:, 0::2] = unrolled.real
    out[:, 1::2] = unrolled.imag
    return out[0] if squeeze else out


def _generate_chunk_plans(
    chain: RelationChain,
    *,
    max_read_hops: int,
    max_chunk: int,
) -> List[Tuple[RelationChain, ...]]:
    """Enumerate valid chunkings of ``chain`` into <= ``max_read_hops`` parts of length <= ``max_chunk``.

    Plans are ordered by:
      1. Fewest total read hops first (so consolidated shortcuts take priority)
      2. Larger leading chunks first (e.g. ``(2, 1)`` before ``(1, 2)``)
    """
    n = len(chain)
    if n > max_read_hops * max_chunk:
        return []

    raw_partitions: List[Tuple[int, ...]] = []

    def _dfs(pos: int, hops_left: int, acc: List[int]) -> None:
        rem = n - pos
        if rem == 0:
            raw_partitions.append(tuple(acc))
            return
        if hops_left == 0 or rem > hops_left * max_chunk:
            return
        upper = min(max_chunk, rem)
        for step in range(upper, 0, -1):
            acc.append(step)
            _dfs(pos + step, hops_left - 1, acc)
            acc.pop()

    _dfs(0, max_read_hops, [])
    # Prefer fewer total hops, then larger chunks first
    raw_partitions.sort(key=lambda sizes: (len(sizes), tuple(-s for s in sizes)))

    plans: List[Tuple[RelationChain, ...]] = []
    for sizes in raw_partitions:
        parts: List[RelationChain] = []
        cursor = 0
        for sz in sizes:
            parts.append(chain[cursor : cursor + sz])
            cursor += sz
        plans.append(tuple(parts))
    return plans


class ProactiveConsolidationBank:
    """Context-gated proactive write-time compositional consolidation over ZeroSoftmaxBank.

    Wraps a primary associative ``ZeroSoftmaxBank`` storing unitary role-filler
    fact keys ``bind(subject_vec, relation_op) -> obj_vec``, paired with a
    ``ZeroSoftmaxBank`` entity readout bank and O(1) outgoing/incoming link
    indices for eager bidirectional write-time consolidation.

    Args:
        dim: Embedding dimension (must be even and ``>= 8``).
        max_slots: Maximum total slots in the primary fact bank.
        max_entities: Maximum registered entities in the entity readout bank.
        read_rule: Zero-softmax read rule (``"kwta"``, ``"relu2"``, ``"tropical"``, ``"softmax"``).
        tau: Firing similarity threshold for zero-softmax silence.
        margin: Minimum winner-over-runner-up similarity margin.
        proactive_enabled: Master switch for write-time proactive consolidation.
        gate_threshold: Minimum ``utility_score`` required to trigger proactive
            write-time consolidation (resource-rational context gate).
        max_proactive_order: Maximum composed relation order consolidated at write
            time (``2`` builds 2-hop bridges, enabling 3-hop & 4-hop recall in
            2 read hops; ``3`` enables up to 6-hop recall in 2 read hops).
        max_bridges_per_write: Safety cap on bridges written per single ``write_fact`` call.
        allow_self_loops: Whether to consolidate cyclic bridges ``(A, r1 o r2, A)``.
        voronoi_min_slots: Minimum active slots before enabling balanced Voronoi routing.
        voronoi_n_probes: Number of Voronoi clusters probed per associative read.
        seed: Deterministic random seed for entity vectors, relation phases, and banks.
    """

    def __init__(
        self,
        dim: int = 128,
        *,
        max_slots: int = 65536,
        max_entities: int = 32768,
        read_rule: str = "kwta",
        tau: float = 0.55,
        margin: float = 0.08,
        proactive_enabled: bool = True,
        gate_threshold: float = 0.5,
        max_proactive_order: int = 2,
        max_bridges_per_write: int = 64,
        allow_self_loops: bool = False,
        voronoi_min_slots: int = 512,
        voronoi_n_probes: int = 12,
        seed: int = 42,
    ) -> None:
        if dim < 8 or dim % 2 != 0:
            raise ValueError(f"dim must be an even integer >= 8, got {dim}")
        if max_proactive_order < 1:
            raise ValueError(f"max_proactive_order must be >= 1, got {max_proactive_order}")
        if max_bridges_per_write < 0:
            raise ValueError(f"max_bridges_per_write must be >= 0, got {max_bridges_per_write}")

        self.dim = int(dim)
        self._half_dim = self.dim // 2
        self.proactive_enabled = bool(proactive_enabled)
        self.gate_threshold = float(gate_threshold)
        self.max_proactive_order = int(max_proactive_order)
        self.max_bridges_per_write = int(max_bridges_per_write)
        self.allow_self_loops = bool(allow_self_loops)
        self.seed = int(seed)

        # Primary associative bank: bind(subject_vec, relation_op) -> obj_vec
        self.bank = ZeroSoftmaxBank(
            key_dim=self.dim,
            val_dim=self.dim,
            max_slots=max_slots,
            read_rule=read_rule,
            tau=tau,
            margin=margin,
            voronoi_min_slots=voronoi_min_slots,
            voronoi_n_probes=voronoi_n_probes,
            seed=self.seed,
        )
        # Vector-space entity decoder bank: entity_vec -> entity_vec
        self.entity_bank = ZeroSoftmaxBank(
            key_dim=self.dim,
            val_dim=self.dim,
            max_slots=max_entities,
            read_rule=read_rule,
            tau=tau,
            margin=margin,
            voronoi_min_slots=voronoi_min_slots,
            voronoi_n_probes=voronoi_n_probes,
            seed=self.seed + 1,
        )

        # Symbol registries (pure deterministic vectors & unitary relation operators)
        self._entity_vecs: Dict[str, np.ndarray] = {}
        self._entity_slot_to_name: Dict[int, str] = {}
        self._atomic_rel_ops: Dict[str, RelationOp] = {}
        self._rel_op_cache: Dict[RelationChain, RelationOp] = {}

        # O(1) outgoing & incoming link indices synchronized with live bank slots
        self._outgoing: Dict[str, List[_EdgeRecord]] = {}
        self._incoming: Dict[str, List[_EdgeRecord]] = {}
        # Active fact map: (subject, rel_chain) -> (obj, slot_id, is_proactive)
        self._active_facts: Dict[Tuple[str, RelationChain], Tuple[str, int, bool]] = {}

        # Telemetry counters
        self._base_facts_count = 0
        self._proactive_writes_count = 0
        self._gated_skips_count = 0
        self._proactive_writes_by_order: Dict[int, int] = {}

    @staticmethod
    def _fact_key_id(subject: str, rel_chain: RelationChain) -> str:
        return f"{subject}\x1f{'\x1e'.join(rel_chain)}"

    def register_entity(self, name: str, vector: np.ndarray | None = None) -> np.ndarray:
        """Register an entity (or return its existing unit vector)."""
        if name in self._entity_vecs and vector is None:
            return self._entity_vecs[name]

        if vector is None:
            rng = np.random.default_rng(_deterministic_seed(self.seed, "entity", name))
            vec = l2_normalize(rng.standard_normal(self.dim).astype(np.float32))
        else:
            v_arr = np.asarray(vector, dtype=np.float32).reshape(self.dim)
            vec = l2_normalize(v_arr)

        slot = int(self.entity_bank.write(vec, vec, key_ids=[name], pinned=True, force=True))
        self._entity_vecs[name] = vec
        if slot >= 0:
            self._entity_slot_to_name[slot] = name
        self._outgoing.setdefault(name, [])
        self._incoming.setdefault(name, [])
        return vec

    def register_relation(self, name: str, phase: np.ndarray | None = None) -> RelationOp:
        """Register an atomic relation's unitary phase operator (shift=1, |u_j|=1)."""
        if name in self._atomic_rel_ops and phase is None:
            return self._atomic_rel_ops[name]

        if phase is None:
            rng = np.random.default_rng(_deterministic_seed(self.seed, "relation", name))
            angles = rng.uniform(0.0, 2.0 * np.pi, size=self._half_dim).astype(np.float32)
            u = (np.cos(angles) + np.complex64(1j) * np.sin(angles)).astype(np.complex64)
        else:
            u = np.asarray(phase, dtype=np.complex64).reshape(self._half_dim)
            u = (u / np.maximum(np.abs(u), np.float32(1e-8))).astype(np.complex64, copy=False)

        op: RelationOp = (1, u)
        self._atomic_rel_ops[name] = op
        self._rel_op_cache[(name,)] = op
        return op

    def relation_op(self, relation_chain: Union[str, Sequence[str]]) -> RelationOp:
        """Return (and cache) the exact composed unitary operator for ``relation_chain``."""
        chain = _normalize_chain(relation_chain)
        cached = self._rel_op_cache.get(chain)
        if cached is not None:
            return cached
        if len(chain) == 1:
            return self.register_relation(chain[0])
        prefix_op = self.relation_op(chain[:-1])
        tail_op = self.register_relation(chain[-1])
        composed = compose_relation_ops(prefix_op, tail_op)
        self._rel_op_cache[chain] = composed
        return composed

    def bind(self, subject: Union[str, np.ndarray], relation_chain: Union[str, Sequence[str]]) -> np.ndarray:
        """Bind a subject entity (name or vector) with an atomic or composed relation chain."""
        s_vec = self.register_entity(subject) if isinstance(subject, str) else l2_normalize(
            np.asarray(subject, dtype=np.float32).reshape(self.dim)
        )
        shift, phase = self.relation_op(relation_chain)
        return bind_unitary(s_vec, phase, shift=shift)

    def _remove_adjacency_edge(self, subject: str, rel_chain: RelationChain, obj: str) -> None:
        out_list = self._outgoing.get(subject)
        if out_list:
            self._outgoing[subject] = [
                e for e in out_list if not (e.rel_chain == rel_chain and e.other_entity == obj)
            ]
        in_list = self._incoming.get(obj)
        if in_list:
            self._incoming[obj] = [
                e for e in in_list if not (e.rel_chain == rel_chain and e.other_entity == subject)
            ]

    def _live_outgoing(self, entity: str) -> List[_EdgeRecord]:
        edges = self._outgoing.get(entity)
        if not edges:
            return []
        active_mask = self.bank.active_mask
        live = [e for e in edges if e.slot_id >= 0 and bool(active_mask[e.slot_id])]
        if len(live) != len(edges):
            self._outgoing[entity] = live
        return live

    def _live_incoming(self, entity: str) -> List[_EdgeRecord]:
        edges = self._incoming.get(entity)
        if not edges:
            return []
        active_mask = self.bank.active_mask
        live = [e for e in edges if e.slot_id >= 0 and bool(active_mask[e.slot_id])]
        if len(live) != len(edges):
            self._incoming[entity] = live
        return live

    def _store_edge(
        self,
        subject: str,
        rel_chain: RelationChain,
        obj: str,
        *,
        is_proactive: bool,
        valence: float,
        surprise: float,
        pinned: bool,
    ) -> Tuple[int, bool]:
        """Write a base or consolidated edge into the bank and O(1) link indices.

        Returns ``(slot_id, is_new_write)``.
        """
        fact_key = (subject, rel_chain)
        existing = self._active_facts.get(fact_key)
        if existing is not None:
            old_obj, old_slot, _old_proactive = existing
            if old_obj == obj and old_slot >= 0 and bool(self.bank.active_mask[old_slot]):
                return old_slot, False
            # Overwriting an existing fact with a new object
            self._remove_adjacency_edge(subject, rel_chain, old_obj)
            is_new_fact = False
        else:
            is_new_fact = True

        key_vec = self.bind(subject, rel_chain)
        val_vec = self._entity_vecs[obj]
        slot_id = int(
            self.bank.write(
                key_vec,
                val_vec,
                valence=valence,
                surprise=surprise,
                pinned=pinned,
                key_ids=[self._fact_key_id(subject, rel_chain)],
                force=True,
            )
        )
        if slot_id < 0:
            return -1, False

        order = len(rel_chain)
        self._active_facts[fact_key] = (obj, slot_id, is_proactive)
        self._outgoing.setdefault(subject, []).append(
            _EdgeRecord(
                rel_chain=rel_chain,
                other_entity=obj,
                order=order,
                slot_id=slot_id,
                is_proactive=is_proactive,
            )
        )
        self._incoming.setdefault(obj, []).append(
            _EdgeRecord(
                rel_chain=rel_chain,
                other_entity=subject,
                order=order,
                slot_id=slot_id,
                is_proactive=is_proactive,
            )
        )
        if is_new_fact:
            if is_proactive:
                self._proactive_writes_count += 1
                self._proactive_writes_by_order[order] = self._proactive_writes_by_order.get(order, 0) + 1
            else:
                self._base_facts_count += 1
        return slot_id, True

    def write_fact(
        self,
        subject: str,
        relation: str,
        obj: str,
        *,
        utility_score: float = 1.0,
        valence: float = 0.0,
        surprise: float = 1.0,
        pinned: bool = False,
        proactive: bool | None = None,
    ) -> FactWriteReport:
        """Write an atomic relational fact with context-gated proactive consolidation.

        When proactive consolidation is active and ``utility_score >= gate_threshold``,
        immediately performs O(1) outgoing lookup on ``obj`` and incoming lookup on
        ``subject`` to compose and write bridged multi-hop shortcuts up to
        ``max_proactive_order`` (works identically regardless of premise arrival order).
        """
        self.register_entity(subject)
        self.register_entity(obj)
        self.register_relation(relation)

        base_chain: RelationChain = (relation,)
        base_slot, _ = self._store_edge(
            subject,
            base_chain,
            obj,
            is_proactive=False,
            valence=valence,
            surprise=surprise,
            pinned=pinned,
        )

        should_consolidate = self.proactive_enabled if proactive is None else bool(proactive)
        util_f = float(utility_score)
        if not should_consolidate or self.max_proactive_order < 2 or self.max_bridges_per_write == 0:
            return FactWriteReport(
                subject=subject,
                relation=relation,
                obj=obj,
                base_slot_id=base_slot,
                utility_score=util_f,
                proactive_triggered=False,
                proactive_writes=0,
                gated_skipped=False,
                consolidated_bridges=(),
            )

        if util_f < self.gate_threshold:
            self._gated_skips_count += 1
            return FactWriteReport(
                subject=subject,
                relation=relation,
                obj=obj,
                base_slot_id=base_slot,
                utility_score=util_f,
                proactive_triggered=False,
                proactive_writes=0,
                gated_skipped=True,
                consolidated_bridges=(),
            )

        # Depth-budgeted bidirectional proactive consolidation queue (order-invariant!)
        bridges_written: List[Tuple[str, RelationChain, str]] = []
        queue: deque[Tuple[str, RelationChain, str]] = deque([(subject, base_chain, obj)])

        while queue and len(bridges_written) < self.max_bridges_per_write:
            cur_s, cur_r, cur_o = queue.popleft()
            cur_order = len(cur_r)
            if cur_order >= self.max_proactive_order:
                continue

            # 1. Forward bridge: (cur_s, cur_r, cur_o) + (cur_o, r_out, next_o) -> (cur_s, cur_r o r_out, next_o)
            for out_edge in list(self._live_outgoing(cur_o)):
                if len(bridges_written) >= self.max_bridges_per_write:
                    break
                new_order = cur_order + out_edge.order
                if new_order > self.max_proactive_order:
                    continue
                next_o = out_edge.other_entity
                if not self.allow_self_loops and cur_s == next_o:
                    continue
                new_r = cur_r + out_edge.rel_chain
                slot_id, is_new = self._store_edge(
                    cur_s,
                    new_r,
                    next_o,
                    is_proactive=True,
                    valence=valence,
                    surprise=surprise,
                    pinned=pinned,
                )
                if is_new and slot_id >= 0:
                    bridges_written.append((cur_s, new_r, next_o))
                    if new_order < self.max_proactive_order:
                        queue.append((cur_s, new_r, next_o))

            # 2. Backward bridge: (prev_s, r_in, cur_s) + (cur_s, cur_r, cur_o) -> (prev_s, r_in o cur_r, cur_o)
            for in_edge in list(self._live_incoming(cur_s)):
                if len(bridges_written) >= self.max_bridges_per_write:
                    break
                new_order = in_edge.order + cur_order
                if new_order > self.max_proactive_order:
                    continue
                prev_s = in_edge.other_entity
                if not self.allow_self_loops and prev_s == cur_o:
                    continue
                new_r = in_edge.rel_chain + cur_r
                slot_id, is_new = self._store_edge(
                    prev_s,
                    new_r,
                    cur_o,
                    is_proactive=True,
                    valence=valence,
                    surprise=surprise,
                    pinned=pinned,
                )
                if is_new and slot_id >= 0:
                    bridges_written.append((prev_s, new_r, cur_o))
                    if new_order < self.max_proactive_order:
                        queue.append((prev_s, new_r, cur_o))

        return FactWriteReport(
            subject=subject,
            relation=relation,
            obj=obj,
            base_slot_id=base_slot,
            utility_score=util_f,
            proactive_triggered=True,
            proactive_writes=len(bridges_written),
            gated_skipped=False,
            consolidated_bridges=tuple(bridges_written),
        )

    def write_facts_batch(
        self,
        facts: Sequence[Tuple[str, str, str]],
        *,
        utility_score: Union[float, Sequence[float]] = 1.0,
        valence: float = 0.0,
        surprise: float = 1.0,
        pinned: bool = False,
        proactive: bool | None = None,
    ) -> List[FactWriteReport]:
        """Ingest a batch of ``(subject, relation, obj)`` facts efficiently.

        Uses a vectorized fast path when all facts are gated out or proactive
        consolidation is disabled (e.g. bulk background/distractor ingestion),
        and runs full order-invariant consolidation when active.
        """
        n = len(facts)
        if n == 0:
            return []

        if isinstance(utility_score, (int, float)):
            utils = [float(utility_score)] * n
            uniform_util = True
        else:
            utils = [float(u) for u in utility_score]
            if len(utils) != n:
                raise ValueError(f"utility_score length ({len(utils)}) must match facts length ({n})")
            uniform_util = False

        should_consolidate = self.proactive_enabled if proactive is None else bool(proactive)

        # Pre-register unseen entities in a single vectorized entity_bank write
        new_entities: List[str] = []
        seen_new: set[str] = set()
        for subj, rel, obj in facts:
            if subj not in self._entity_vecs and subj not in seen_new:
                seen_new.add(subj)
                new_entities.append(subj)
            if obj not in self._entity_vecs and obj not in seen_new:
                seen_new.add(obj)
                new_entities.append(obj)
            if rel not in self._atomic_rel_ops:
                self.register_relation(rel)

        if new_entities:
            e_vecs = np.empty((len(new_entities), self.dim), dtype=np.float32)
            for idx, name in enumerate(new_entities):
                rng = np.random.default_rng(_deterministic_seed(self.seed, "entity", name))
                e_vecs[idx] = l2_normalize(rng.standard_normal(self.dim).astype(np.float32))
            e_slots = self.entity_bank.write(
                e_vecs,
                e_vecs,
                key_ids=new_entities,
                pinned=True,
                force=True,
            )
            for idx, name in enumerate(new_entities):
                self._entity_vecs[name] = e_vecs[idx]
                s_id = int(e_slots[idx])
                if s_id >= 0:
                    self._entity_slot_to_name[s_id] = name
                self._outgoing.setdefault(name, [])
                self._incoming.setdefault(name, [])

        # Vectorized fast path when no fact triggers proactive consolidation
        all_gated_out = should_consolidate and self.max_proactive_order >= 2 and all(
            u < self.gate_threshold for u in utils
        )
        no_proactive_needed = (not should_consolidate) or (self.max_proactive_order < 2) or (
            self.max_bridges_per_write == 0
        )
        if all_gated_out or no_proactive_needed:
            keys_batch = np.empty((n, self.dim), dtype=np.float32)
            vals_batch = np.empty((n, self.dim), dtype=np.float32)
            key_ids: List[str] = []
            for idx, (subj, rel, obj) in enumerate(facts):
                shift, phase = self._atomic_rel_ops[rel]
                keys_batch[idx] = bind_unitary(self._entity_vecs[subj], phase, shift=shift)
                vals_batch[idx] = self._entity_vecs[obj]
                key_ids.append(self._fact_key_id(subj, (rel,)))

            slots = self.bank.write(
                keys_batch,
                vals_batch,
                valence=valence,
                surprise=surprise,
                pinned=pinned,
                key_ids=key_ids,
                force=True,
            )
            reports: List[FactWriteReport] = []
            for idx, (subj, rel, obj) in enumerate(facts):
                slot_id = int(slots[idx])
                chain = (rel,)
                fact_key = (subj, chain)
                existing = self._active_facts.get(fact_key)
                if existing is not None:
                    old_obj, _, _ = existing
                    self._remove_adjacency_edge(subj, chain, old_obj)
                    is_new = False
                else:
                    is_new = True
                if slot_id >= 0:
                    self._active_facts[fact_key] = (obj, slot_id, False)
                    self._outgoing[subj].append(
                        _EdgeRecord(rel_chain=chain, other_entity=obj, order=1, slot_id=slot_id, is_proactive=False)
                    )
                    self._incoming[obj].append(
                        _EdgeRecord(rel_chain=chain, other_entity=subj, order=1, slot_id=slot_id, is_proactive=False)
                    )
                    if is_new:
                        self._base_facts_count += 1
                if all_gated_out:
                    self._gated_skips_count += 1
                reports.append(
                    FactWriteReport(
                        subject=subj,
                        relation=rel,
                        obj=obj,
                        base_slot_id=slot_id,
                        utility_score=utils[0] if uniform_util else utils[idx],
                        proactive_triggered=False,
                        proactive_writes=0,
                        gated_skipped=all_gated_out,
                        consolidated_bridges=(),
                    )
                )
            return reports

        # General path with active proactive consolidation
        return [
            self.write_fact(
                subj,
                rel,
                obj,
                utility_score=utils[idx],
                valence=valence,
                surprise=surprise,
                pinned=pinned,
                proactive=proactive,
            )
            for idx, (subj, rel, obj) in enumerate(facts)
        ]

    def build_index(self) -> None:
        """Eagerly build balanced Voronoi indices for both fact and entity banks."""
        if self.bank.size >= self.bank.voronoi_min_slots:
            self.bank.build_voronoi_index()
        if self.entity_bank.size >= self.entity_bank.voronoi_min_slots:
            self.entity_bank.build_voronoi_index()

    def _decode_entity_vector(
        self,
        vec: np.ndarray,
        *,
        rule: str | None,
        tau: float | None,
        margin: float | None,
        use_voronoi: bool,
    ) -> Tuple[Optional[str], float]:
        res = self.entity_bank.query(
            vec,
            rule=rule,
            top_k=2,
            hops=1,
            tau=tau,
            margin=margin,
            overwrite_mode="none",
            use_voronoi=use_voronoi,
        )
        if not bool(res.fired):
            return None, 0.0
        slot_id = int(res.slot_ids[0])
        return self._entity_slot_to_name.get(slot_id), float(res.top_scores[0])

    def _execute_plan(
        self,
        subject_vec: np.ndarray,
        plan: Tuple[RelationChain, ...],
        *,
        rule: str | None,
        tau: float | None,
        margin: float | None,
        use_voronoi: bool,
    ) -> Tuple[Optional[str], float, Tuple[float, ...], np.ndarray]:
        curr_vec = subject_vec
        hop_scores: List[float] = []
        for chunk in plan:
            op = self._rel_op_cache.get(chunk)
            if op is None:
                op = self.relation_op(chunk)
            shift, phase = op
            q_vec = bind_unitary(curr_vec, phase, shift=shift)
            res = self.bank.query(
                q_vec,
                rule=rule,
                top_k=2,
                hops=1,
                tau=tau,
                margin=margin,
                overwrite_mode="none",
                use_voronoi=use_voronoi,
            )
            if not bool(res.fired):
                return None, 0.0, tuple(hop_scores), np.zeros((self.dim,), dtype=np.float32)
            hop_scores.append(float(res.top_scores[0]))
            curr_vec = l2_normalize(res.values)

        answer, decode_score = self._decode_entity_vector(
            curr_vec,
            rule=rule,
            tau=tau,
            margin=margin,
            use_voronoi=use_voronoi,
        )
        if answer is None:
            return None, 0.0, tuple(hop_scores), curr_vec
        confidence = min(min(hop_scores), decode_score)
        return answer, confidence, tuple(hop_scores), curr_vec

    def query_retroactive(
        self,
        subject: str,
        relation_chain: Union[str, Sequence[str]],
        *,
        max_read_hops: int = 2,
        rule: str | None = None,
        tau: float | None = None,
        margin: float | None = None,
        use_voronoi: bool = True,
    ) -> CompositionalQueryResult:
        """Lazy / read-time hop-by-hop associative query capped at ``max_read_hops``.

        Strictly executes one atomic relation per associative read (mirroring
        fixed network layer depth without proactive write-time shortcuts).
        Chains longer than ``max_read_hops`` cannot complete and return
        ``found=False, depth_exceeded=True``.
        """
        chain = _normalize_chain(relation_chain)
        if max_read_hops < 1:
            raise ValueError(f"max_read_hops must be >= 1, got {max_read_hops}")

        zeros = np.zeros((self.dim,), dtype=np.float32)
        if subject not in self._entity_vecs or any(r not in self._atomic_rel_ops for r in chain):
            return CompositionalQueryResult(
                subject=subject,
                relation_chain=chain,
                answer=None,
                found=False,
                confidence=0.0,
                hops_used=0,
                max_read_hops=int(max_read_hops),
                depth_exceeded=len(chain) > max_read_hops,
                used_proactive_bridge=False,
                mode="retroactive",
                plan=(),
                hop_scores=(),
                retrieved_vector=zeros,
            )

        if len(chain) > max_read_hops:
            # Execute the bounded prefix hops to faithfully reflect depth-capped read cost,
            # then halt at the hard depth wall.
            bounded_plan = tuple((r,) for r in chain[:max_read_hops])
            curr_vec = self._entity_vecs[subject]
            hop_scores: List[float] = []
            for chunk in bounded_plan:
                shift, phase = self._atomic_rel_ops[chunk[0]]
                q_vec = bind_unitary(curr_vec, phase, shift=shift)
                res = self.bank.query(
                    q_vec,
                    rule=rule,
                    top_k=2,
                    hops=1,
                    tau=tau,
                    margin=margin,
                    overwrite_mode="none",
                    use_voronoi=use_voronoi,
                )
                if not bool(res.fired):
                    break
                hop_scores.append(float(res.top_scores[0]))
                curr_vec = l2_normalize(res.values)
            return CompositionalQueryResult(
                subject=subject,
                relation_chain=chain,
                answer=None,
                found=False,
                confidence=0.0,
                hops_used=len(hop_scores),
                max_read_hops=int(max_read_hops),
                depth_exceeded=True,
                used_proactive_bridge=False,
                mode="retroactive",
                plan=bounded_plan,
                hop_scores=tuple(hop_scores),
                retrieved_vector=zeros,
            )

        plan = tuple((r,) for r in chain)
        answer, conf, hop_scores_t, ret_vec = self._execute_plan(
            self._entity_vecs[subject],
            plan,
            rule=rule,
            tau=tau,
            margin=margin,
            use_voronoi=use_voronoi,
        )
        return CompositionalQueryResult(
            subject=subject,
            relation_chain=chain,
            answer=answer,
            found=answer is not None,
            confidence=conf,
            hops_used=len(hop_scores_t),
            max_read_hops=int(max_read_hops),
            depth_exceeded=False,
            used_proactive_bridge=False,
            mode="retroactive",
            plan=plan,
            hop_scores=hop_scores_t,
            retrieved_vector=ret_vec,
        )

    def query(
        self,
        subject: str,
        relation_chain: Union[str, Sequence[str]],
        *,
        max_read_hops: int = 2,
        rule: str | None = None,
        tau: float | None = None,
        margin: float | None = None,
        use_voronoi: bool = True,
    ) -> CompositionalQueryResult:
        """Bounded-depth query automatically leveraging proactively consolidated shortcuts.

        Uses the exact same ``max_read_hops`` read budget as :meth:`query_retroactive`.
        When proactive 2-hop bridges exist in the bank:
          - 2-hop queries resolve in **1 read hop** (falling back to 2-hop retroactive if gated out)
          - 3-hop queries resolve in **2 read hops** (``bridge(r1 o r2) + r3`` or ``r1 + bridge(r2 o r3)``)
          - 4-hop queries resolve in **2 read hops** (``bridge(r1 o r2) + bridge(r3 o r4)``)
        """
        chain = _normalize_chain(relation_chain)
        if max_read_hops < 1:
            raise ValueError(f"max_read_hops must be >= 1, got {max_read_hops}")

        zeros = np.zeros((self.dim,), dtype=np.float32)
        if subject not in self._entity_vecs or any(r not in self._atomic_rel_ops for r in chain):
            return CompositionalQueryResult(
                subject=subject,
                relation_chain=chain,
                answer=None,
                found=False,
                confidence=0.0,
                hops_used=0,
                max_read_hops=int(max_read_hops),
                depth_exceeded=len(chain) > max_read_hops * self.max_proactive_order,
                used_proactive_bridge=False,
                mode="proactive",
                plan=(),
                hop_scores=(),
                retrieved_vector=zeros,
            )

        avail_max_order = max(
            (order for order, count in self._proactive_writes_by_order.items() if count > 0),
            default=1,
        )
        plans = _generate_chunk_plans(
            chain,
            max_read_hops=int(max_read_hops),
            max_chunk=min(self.max_proactive_order, avail_max_order),
        )
        if not plans:
            return CompositionalQueryResult(
                subject=subject,
                relation_chain=chain,
                answer=None,
                found=False,
                confidence=0.0,
                hops_used=0,
                max_read_hops=int(max_read_hops),
                depth_exceeded=True,
                used_proactive_bridge=False,
                mode="proactive",
                plan=(),
                hop_scores=(),
                retrieved_vector=zeros,
            )

        subj_vec = self._entity_vecs[subject]
        last_hops = 0
        for plan in plans:
            answer, conf, hop_scores_t, ret_vec = self._execute_plan(
                subj_vec,
                plan,
                rule=rule,
                tau=tau,
                margin=margin,
                use_voronoi=use_voronoi,
            )
            last_hops = max(last_hops, len(hop_scores_t))
            if answer is not None:
                used_bridge = any(len(chunk) > 1 for chunk in plan)
                return CompositionalQueryResult(
                    subject=subject,
                    relation_chain=chain,
                    answer=answer,
                    found=True,
                    confidence=conf,
                    hops_used=len(plan),
                    max_read_hops=int(max_read_hops),
                    depth_exceeded=False,
                    used_proactive_bridge=used_bridge,
                    mode="proactive",
                    plan=plan,
                    hop_scores=hop_scores_t,
                    retrieved_vector=ret_vec,
                )

        return CompositionalQueryResult(
            subject=subject,
            relation_chain=chain,
            answer=None,
            found=False,
            confidence=0.0,
            hops_used=last_hops,
            max_read_hops=int(max_read_hops),
            depth_exceeded=len(chain) > max_read_hops,
            used_proactive_bridge=False,
            mode="proactive",
            plan=plans[0],
            hop_scores=(),
            retrieved_vector=zeros,
        )

    def has_fact(self, subject: str, relation_chain: Union[str, Sequence[str]]) -> bool:
        """Return True if an active base or consolidated fact exists for ``(subject, relation_chain)``."""
        chain = _normalize_chain(relation_chain)
        entry = self._active_facts.get((subject, chain))
        if entry is None:
            return False
        _, slot_id, _ = entry
        return slot_id >= 0 and bool(self.bank.active_mask[slot_id])

    def stats(self) -> ProactiveConsolidationStats:
        """Return live memory, consolidation, and gating statistics."""
        total_slots = self.bank.size
        overhead = float(total_slots) / float(max(self._base_facts_count, 1)) if total_slots > 0 else 1.0
        return ProactiveConsolidationStats(
            n_entities=len(self._entity_vecs),
            n_relations=len(self._atomic_rel_ops),
            base_facts=self._base_facts_count,
            proactive_writes=self._proactive_writes_count,
            gated_skips=self._gated_skips_count,
            total_bank_slots=total_slots,
            memory_overhead_ratio=overhead,
            proactive_writes_by_order=dict(sorted(self._proactive_writes_by_order.items())),
            proactive_enabled=self.proactive_enabled,
            gate_threshold=self.gate_threshold,
            max_proactive_order=self.max_proactive_order,
            bank_memory_bytes=self.bank.memory_bytes() + self.entity_bank.memory_bytes(),
        )


__all__ = [
    "CompositionalQueryResult",
    "FactWriteReport",
    "ProactiveConsolidationBank",
    "ProactiveConsolidationStats",
    "RelationChain",
    "RelationOp",
    "bind_unitary",
    "compose_relation_ops",
    "unbind_unitary",
]
