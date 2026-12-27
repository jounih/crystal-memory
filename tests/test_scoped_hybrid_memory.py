"""Unit tests for MIT-clean ScopedHybridMemory (Conserved Registers + Exact-Partition Memory)."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from crystal_memory import (
    CalibratedGlobalRetriever,
    ConservedRegisterBank,
    ExactPartitionVoronoiMemory,
    RAGChunk,
    ScopedHybridMemory,
    discover_conservation_grammar,
    splitmix64_scope_code,
)


def _generate_multithread_scoped_stream(
    T: int = 8192,
    num_threads: int = 4,
    num_pairs: int = 4,
    target_depth: int = 64,
    d_sem: int = 32,
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], List[Tuple[np.ndarray, int, int, int]]]:
    """Generate an unlabeled 4-thread interleaved stream with deep nesting and shadowed variable facts."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(256)
    true_lut = np.zeros((256,), dtype=np.int16)
    open_syms = [int(perm[2 * c]) for c in range(num_pairs)]
    close_syms = [int(perm[2 * c + 1]) for c in range(num_pairs)]
    for c in range(num_pairs):
        true_lut[open_syms[c]] = c + 1
        true_lut[close_syms[c]] = -(c + 1)

    decoy_escape = (int(perm[2 * num_pairs]), int(perm[2 * num_pairs + 1]))
    sem_syms = perm[2 * num_pairs + 2 :]

    # Orthonormal variable key bank & value prototypes
    q_mat, _ = np.linalg.qr(rng.standard_normal((d_sem, d_sem)))
    var_keys = q_mat[:16].copy()
    recency_axis = q_mat[16].copy()
    val_protos = q_mat[:16].copy() * math.sqrt(float(d_sem))

    per_thr = T // num_threads
    thr_toks: List[np.ndarray] = []
    thr_embs: List[np.ndarray] = []
    thr_vals: List[np.ndarray] = []
    thr_texts: List[List[str]] = []

    queries_meta: List[Tuple[np.ndarray, int, int, int, int]] = []
    # Each item: (query_vec, thread_id, true_outer_cls, decoy_inner_cls, inner_active_step)

    for b in range(num_threads):
        toks = np.empty((per_thr,), dtype=np.int32)
        embs = 0.15 * rng.standard_normal((per_thr, d_sem))
        vals = 0.15 * rng.standard_normal((per_thr, d_sem))
        texts = ["bg"] * per_thr
        stack: List[int] = []
        cur = 0

        # Open 2 outer scopes
        for _ in range(2):
            c = int(rng.integers(0, num_pairs))
            stack.append(c)
            toks[cur] = open_syms[c]
            texts[cur] = "open"
            cur += 1

        # Bind 3 outer variables for thread b (with slight early-context drift -0.04 along recency_axis)
        thr_meta_indices: List[int] = []
        for k_loc in range(3):
            vid = (b * 3 + k_loc) % 16
            cls_out = vid
            cls_dec = (vid + 5) % 16
            toks[cur] = int(sem_syms[int(rng.integers(0, sem_syms.size))])
            k_early = var_keys[vid] - 0.04 * recency_axis
            embs[cur] = k_early / np.linalg.norm(k_early)
            vals[cur] = val_protos[cls_out]
            texts[cur] = f"outer_thr{b}_var{vid}"
            q_probe = var_keys[vid] + 0.04 * recency_axis
            q_probe = q_probe / np.linalg.norm(q_probe)
            thr_meta_indices.append(len(queries_meta))
            queries_meta.append((q_probe, b, cls_out, cls_dec, 0))
            cur += 1

        # Balanced nested micro-blocks `(+c1, +c2, sem, -c2, -c1)` + gradual climb to `target_depth`
        unwind_at = per_thr - (target_depth + 20)
        climb_start = per_thr // 2
        shadowed_once = False
        while cur < unwind_at:
            if cur < climb_start:
                # Stationary nested call traffic (depth 2..10) with rich ++-- LIFO motifs
                if cur + 5 < climb_start and float(rng.random()) < 0.42:
                    c1 = int(rng.integers(0, num_pairs))
                    c2 = int(rng.integers(0, num_pairs))
                    toks[cur] = open_syms[c1]
                    texts[cur] = "open"
                    toks[cur + 1] = open_syms[c2]
                    texts[cur + 1] = "open"
                    toks[cur + 2] = int(sem_syms[int(rng.integers(0, sem_syms.size))])
                    embs[cur + 2] /= max(float(np.linalg.norm(embs[cur + 2])), 1e-12)
                    texts[cur + 2] = "sem_filler"
                    toks[cur + 3] = close_syms[c2]
                    texts[cur + 3] = "close"
                    toks[cur + 4] = close_syms[c1]
                    texts[cur + 4] = "close"
                    cur += 5
                else:
                    toks[cur] = int(sem_syms[int(rng.integers(0, sem_syms.size))])
                    embs[cur] /= max(float(np.linalg.norm(embs[cur])), 1e-12)
                    texts[cur] = "sem_filler"
                    cur += 1
            elif len(stack) < target_depth and (cur % 3 != 2):
                c = int(rng.integers(0, num_pairs))
                stack.append(c)
                toks[cur] = open_syms[c]
                texts[cur] = "open"
                cur += 1
            elif len(stack) >= min(12, target_depth) and not shadowed_once and cur + 5 < unwind_at:
                for k_loc in range(3):
                    vid = (b * 3 + k_loc) % 16
                    cls_dec = (vid + 5) % 16
                    toks[cur] = int(sem_syms[int(rng.integers(0, sem_syms.size))])
                    k_recent = var_keys[vid] + 0.04 * recency_axis
                    embs[cur] = k_recent / np.linalg.norm(k_recent)
                    vals[cur] = val_protos[cls_dec]
                    texts[cur] = f"inner_shadow_thr{b}_var{vid}"
                    cur += 1
                # Record an in-scope semantic slot right after all 3 inner shadow bindings!
                toks[cur] = int(sem_syms[int(rng.integers(0, sem_syms.size))])
                embs[cur] /= max(float(np.linalg.norm(embs[cur])), 1e-12)
                texts[cur] = "in_scope_probe"
                in_scope_step = cur
                for m_idx in thr_meta_indices:
                    qv, tb, co, cd, _ = queries_meta[m_idx]
                    queries_meta[m_idx] = (qv, tb, co, cd, in_scope_step * num_threads + b)
                cur += 1
                shadowed_once = True
            elif len(stack) >= 6 and cur + 4 < unwind_at and float(rng.random()) < 0.35:
                c1 = stack.pop()
                c2 = stack.pop()
                toks[cur] = close_syms[c1]
                texts[cur] = "close"
                toks[cur + 1] = close_syms[c2]
                texts[cur + 1] = "close"
                c3 = int(rng.integers(0, num_pairs))
                c4 = int(rng.integers(0, num_pairs))
                stack.append(c3)
                stack.append(c4)
                toks[cur + 2] = open_syms[c3]
                texts[cur + 2] = "open"
                toks[cur + 3] = open_syms[c4]
                texts[cur + 3] = "open"
                cur += 4
            else:
                toks[cur] = int(sem_syms[int(rng.integers(0, sem_syms.size))])
                embs[cur] /= max(float(np.linalg.norm(embs[cur])), 1e-12)
                texts[cur] = "sem_filler"
                cur += 1

        # Unwind deep stack back to outer depth 2, then open & close one fresh recent sibling scope!
        late_sibling_done = False
        while cur < per_thr:
            if len(stack) > 2:
                c = stack.pop()
                toks[cur] = close_syms[c]
                texts[cur] = "close"
                cur += 1
            elif not late_sibling_done and cur + 5 < per_thr:
                c_sib = int(rng.integers(0, num_pairs))
                toks[cur] = open_syms[c_sib]
                texts[cur] = "open"
                vid0 = (b * 3) % 16
                cls_dec0 = (vid0 + 5) % 16
                k_recent = var_keys[vid0] + 0.05 * recency_axis
                toks[cur + 1] = int(sem_syms[0])
                embs[cur + 1] = k_recent / np.linalg.norm(k_recent)
                vals[cur + 1] = val_protos[cls_dec0]
                texts[cur + 1] = f"late_shadow_thr{b}_var{vid0}"
                toks[cur + 2] = close_syms[c_sib]
                texts[cur + 2] = "close"
                cur += 3
                late_sibling_done = True
            else:
                toks[cur] = int(sem_syms[int(rng.integers(0, sem_syms.size))])
                embs[cur] /= max(float(np.linalg.norm(embs[cur])), 1e-12)
                texts[cur] = "terminal_outer"
                cur += 1

        thr_toks.append(toks)
        thr_embs.append(embs)
        thr_vals.append(vals)
        thr_texts.append(texts)

    raw_tokens = np.stack(thr_toks, axis=1).ravel()
    embeddings = np.stack(thr_embs, axis=1).reshape(T, d_sem)
    values = np.stack(thr_vals, axis=1).reshape(T, d_sem)
    flat_texts = [thr_texts[b][s] for s in range(per_thr) for b in range(num_threads)]

    # Inject lag-1 decoy pair on semantic filler slots
    sem_adj = np.flatnonzero((true_lut[raw_tokens[:-1]] == 0) & (true_lut[raw_tokens[1:]] == 0))
    for p in sem_adj[:: max(1, sem_adj.size // 90)][:60]:
        idx = int(p)
        if flat_texts[idx] == "sem_filler" and flat_texts[idx + 1] == "sem_filler":
            raw_tokens[idx] = decoy_escape[0]
            raw_tokens[idx + 1] = decoy_escape[1]

    return raw_tokens, true_lut, embeddings, values, flat_texts, queries_meta


def test_zero_parser_discovery_and_depth_128_registers() -> None:
    raw, true_lut, _, _, _, _ = _generate_multithread_scoped_stream(T=16384, target_depth=128)
    grammar = discover_conservation_grammar(raw)

    expected_pairs = {
        (int(np.flatnonzero(true_lut == c)[0]), int(np.flatnonzero(true_lut == -c)[0]))
        for c in range(1, 5)
    }
    assert grammar.num_pairs == 4
    assert set(grammar.open_close_pairs) == expected_pairs
    assert grammar.num_threads == 4
    assert grammar.is_lifo is True

    bank = ConservedRegisterBank(grammar, max_depth=256)
    trace = bank.run_stream(raw)
    assert trace.register_bytes == 3920
    assert trace.register_bytes < 4096
    assert trace.peak_depth >= 120
    assert trace.return_accuracy == 1.0
    assert trace.structural_count + trace.semantic_count == raw.size


def test_scoped_hybrid_disambiguation_and_exact_partition() -> None:
    raw, _, embs, vals, texts, queries_meta = _generate_multithread_scoped_stream(
        T=16384, target_depth=64, d_sem=32
    )
    hybrid = ScopedHybridMemory(
        raw,
        embs,
        vals,
        chunks=texts,
        scope_dims=16,
        scope_write_gamma=0.50,
        scope_query_gamma=1.25,
        num_cells=24,
        rag_scale=22.0,
    )
    fp = hybrid.memory_footprint_bytes()
    assert fp["register_bytes"] < 4096
    assert fp["semantic_slots_indexed"] + fp["structural_tokens_filtered"] == raw.size

    # Compare against flat unscoped CalibratedGlobalRetriever on the exact same semantic items
    sem_idx = hybrid.semantic_indices
    flat_rag = CalibratedGlobalRetriever(
        embs[sem_idx],
        chunks=[texts[int(i)] for i in sem_idx],
        values=vals[sem_idx],
        num_cells=24,
        scale=22.0,
    )

    hybrid_outer_hits = 0
    hybrid_in_scope_hits = 0
    flat_outer_hits = 0
    for q_vec, thr_id, _, _, in_scope_pos in queries_meta:
        # 1. While inside the deep child scope, active inner shadow wins!
        in_res = hybrid.retrieve(q_vec, query_position=in_scope_pos, scope_bound=True, top_k=8)
        if in_res.rag_result.chunks[0].text.startswith(f"inner_shadow_thr{thr_id}_"):
            hybrid_in_scope_hits += 1

        # 2. Once child scopes pop back to outer depth, outer binding is restored!
        q_pos = raw.size - 4 + thr_id
        h_res = hybrid.retrieve(q_vec, query_position=q_pos, scope_bound=True, top_k=8)
        f_res = flat_rag.retrieve(q_vec, top_k=8)
        if h_res.rag_result.chunks[0].text.startswith(f"outer_thr{thr_id}_"):
            hybrid_outer_hits += 1
        if f_res.chunks[0].text.startswith(f"outer_thr{thr_id}_"):
            flat_outer_hits += 1

        # Exact partition conservation across fine + cold chunks
        assert h_res.rag_result.effective_top_k + h_res.rag_result.cold_chunk_count == fp["semantic_slots_indexed"]

    assert hybrid_in_scope_hits == len(queries_meta)
    assert hybrid_outer_hits == len(queries_meta)
    assert flat_outer_hits == 0

    # Test ExactPartitionVoronoiMemory read path & partition conservation
    q_batch = np.stack([qm[0] for qm in queries_meta[:4]], axis=0)
    p_batch = [raw.size - 4 + qm[1] for qm in queries_meta[:4]]
    read_res = hybrid.read(q_batch, query_positions=p_batch, top_k=16, scale=14.0, mode="m_projection")
    assert read_res.fine_count + read_res.cold_token_count == fp["semantic_slots_indexed"]
    assert read_res.output.shape == (4, 32)


def test_clock_loss_auto_shutdown_and_corrupt_bracket_resilience() -> None:
    raw, true_lut, embs, vals, _, _ = _generate_multithread_scoped_stream(T=16384, target_depth=48)
    grammar = discover_conservation_grammar(raw)

    # 1. Inject 2% corrupted closing brackets: 1-slot repair beats unrepaired brittle stack
    rng = np.random.default_rng(77)
    corrupted = raw.copy()
    close_syms = [int(np.flatnonzero(true_lut == -c)[0]) for c in range(1, 5)]
    sem_pos = np.flatnonzero(true_lut[corrupted] == 0)
    flip_pos = rng.choice(sem_pos[32:-32], size=120, replace=False)
    corrupted[flip_pos] = rng.choice(close_syms, size=120, replace=True)

    brittle = ConservedRegisterBank(grammar, enable_auto_resync=False, enable_bracket_repair=False).run_stream(corrupted)
    resilient = ConservedRegisterBank(grammar, enable_auto_resync=True, enable_bracket_repair=True).run_stream(corrupted)
    assert resilient.repaired_corruptions >= 50
    assert resilient.return_accuracy > brittle.return_accuracy

    # 2. Unclocked random permutation of thread arrivals triggers Ville clock-confidence shutdown
    per_thr = raw.size // 4
    thr_parts = [raw[b::4] for b in range(4)]
    sched = np.repeat(np.arange(4), per_thr)
    rng.shuffle(sched)
    jitter_raw = np.empty_like(raw)
    cursors = [0, 0, 0, 0]
    for t in range(raw.size):
        b = int(sched[t])
        jitter_raw[t] = thr_parts[b][cursors[b]]
        cursors[b] += 1

    jitter_mem = ScopedHybridMemory(jitter_raw, embs, vals, grammar=grammar, build_retriever=False)
    # Tail clock confidence drops near zero, shutting off stale scope coordinates cleanly
    assert float(np.mean(jitter_mem.trace.clock_confidence[-512:])) < 0.10
    q_aug, gates = jitter_mem.encode_queries(embs[:4], query_positions=[raw.size - 1] * 4, scope_bound=True)
    assert np.all(gates < 0.15)
    assert np.max(np.abs(q_aug[:, 32:])) < 0.5
    assert splitmix64_scope_code(0, 1, 16).shape == (16,)
    assert isinstance(jitter_mem.voronoi, ExactPartitionVoronoiMemory)
