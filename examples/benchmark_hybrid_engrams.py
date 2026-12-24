#!/usr/bin/env python3
"""End-to-end benchmark for crystal-memory v0.2.0 Hybrid Engrams.

Benchmark 1 — Disk / RAM / Latency / Capability Matrix:
  - 262,144-row dense disk-backed MMapNGramEngram (int8 + fp16, 4 hash heads)
  - 65,536-slot ZeroSoftmaxBank (balanced Voronoi, k-WTA lateral inhibition)
  - Subprocess RSS measurement proving zero full-table RAM copy on mmap open
  - Cold/warm latency + 1-token async overlap hiding + exact 0.0 parity
  - Head-to-head comparison (Static mmap vs Writable Semantic vs Hybrid) on:
      (a) Exact rare-entity n-gram lookup
      (b) Paraphrased / semantically shifted queries
      (c) 2-hop chained facts (A -> B -> C)
      (d) Live 1-shot fact overwrite (0 grad steps, 0.0 forgetting, 0% FAR)

Benchmark 2 — Real PyTorch Layer-2 Offloading Proof:
  - Two matched 4L student Transformers (~2M params) on Compositional Reasoning + Rare-Entity Trivia
  - arm_no_engram vs arm_hybrid_engram (HybridEngramLayer2Adapter at Layer 2)
  - Measures held-out reasoning accuracy, rare encyclopedia entity accuracy,
    zero-shot post-training injection of brand-new entities (exact & paraphrased, 0 grad steps),
    and live post-training fact overwrites superseding stale static mmap rows (0 grad steps).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from crystal_memory import (
    HybridEngramSidecar,
    MMapNGramEngram,
    ZeroSoftmaxBank,
    l2_normalize,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _measure_mmap_rss_subprocess(table_dir: Path, sample_ngrams: List[List[int]]) -> Dict[str, float]:
    """Measure exact process RSS in fresh isolated subprocesses (macOS & Linux)."""
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir

    def _run_probe(mode: str) -> float:
        code = f"""
import json, resource, sys
import numpy as np
from crystal_memory import MMapNGramEngram

def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == 'darwin' else r / 1024.0

mode = {mode!r}
if mode == 'baseline':
    print(rss_mb())
elif mode == 'mmap_open':
    eng = MMapNGramEngram.open({str(table_dir)!r})
    print(rss_mb())
    eng.close()
elif mode == 'mmap_100_lookups':
    eng = MMapNGramEngram.open({str(table_dir)!r})
    ngrams = {sample_ngrams!r}
    for ng in ngrams:
        _ = eng.lookup_ngram(ng)
    print(rss_mb())
    eng.close()
elif mode == 'full_ram_copy':
    eng = MMapNGramEngram.open({str(table_dir)!r})
    # Force materialization of the entire table as float32 in RAM (baseline without mmap/int8)
    full_f32 = eng._weights[:].astype(np.float32) * eng._scales[:].astype(np.float32)[:, None]
    _ = float(full_f32[0, 0])
    print(rss_mb())
    eng.close()
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        return float(proc.stdout.strip().splitlines()[-1])

    rss_base = _run_probe("baseline")
    rss_open = _run_probe("mmap_open")
    rss_100 = _run_probe("mmap_100_lookups")
    rss_copy = _run_probe("full_ram_copy")
    return {
        "baseline_rss_mb": rss_base,
        "mmap_open_rss_mb": rss_open,
        "mmap_open_delta_mb": max(0.0, rss_open - rss_base),
        "mmap_100_lookups_rss_mb": rss_100,
        "mmap_100_lookups_delta_mb": max(0.0, rss_100 - rss_base),
        "full_f32_copy_rss_mb": rss_copy,
        "full_f32_copy_delta_mb": max(0.0, rss_copy - rss_base),
    }


def run_benchmark_1(
    *,
    mmap_rows: int = 262144,
    semantic_slots: int = 65536,
    dim: int = 128,
    n_eval: int = 64,
    n_chains: int = 32,
    n_overwrites: int = 32,
    n_negatives: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark 1: 262,144-row mmap SSD table + 65,536-slot semantic Voronoi distractor matrix."""
    rng = np.random.default_rng(seed)

    # Generate test sets
    # (a) Exact rare-entity bigrams & trigrams stored in static mmap
    exact_ngrams: List[List[int]] = []
    exact_vals = l2_normalize(rng.standard_normal((n_eval, dim)).astype(np.float32), axis=-1)
    for i in range(n_eval):
        if i % 2 == 0:
            exact_ngrams.append([10000 + i * 2, 10001 + i * 2])
        else:
            exact_ngrams.append([20000 + i * 3, 20001 + i * 3, 20002 + i * 3])

    # (b) Paraphrased semantic facts (stored under base key, queried with shifted embedding + different surface tokens)
    para_keys = l2_normalize(rng.standard_normal((n_eval, dim)).astype(np.float32), axis=-1)
    para_vals = l2_normalize(rng.standard_normal((n_eval, dim)).astype(np.float32), axis=-1)
    para_noise = l2_normalize(rng.standard_normal((n_eval, dim)).astype(np.float32), axis=-1)
    para_queries = l2_normalize(0.92 * para_keys + 0.392 * para_noise, axis=-1)
    para_surface_tokens = [[30000 + i * 3, 30001 + i * 3, 30002 + i * 3] for i in range(n_eval)]

    # (c) 2-hop chained facts A -> B -> C
    hop_a = l2_normalize(rng.standard_normal((n_chains, dim)).astype(np.float32), axis=-1)
    hop_b = l2_normalize(rng.standard_normal((n_chains, dim)).astype(np.float32), axis=-1)
    hop_c = l2_normalize(rng.standard_normal((n_chains, dim)).astype(np.float32), axis=-1)
    hop_tokens = [[40000 + i * 3, 40001 + i * 3, 40002 + i * 3] for i in range(n_chains)]

    # (d) Live 1-shot overwrites: originally in static mmap (STALE) + untouched controls in semantic bank
    ow_tokens = [[50000 + i * 3, 50001 + i * 3, 50002 + i * 3] for i in range(n_overwrites)]
    ow_keys = l2_normalize(rng.standard_normal((n_overwrites, dim)).astype(np.float32), axis=-1)
    ow_stale_vals = l2_normalize(rng.standard_normal((n_overwrites, dim)).astype(np.float32), axis=-1)
    ow_new_vals = l2_normalize(rng.standard_normal((n_overwrites, dim)).astype(np.float32), axis=-1)

    ctrl_keys = l2_normalize(rng.standard_normal((n_overwrites, dim)).astype(np.float32), axis=-1)
    ctrl_vals = l2_normalize(rng.standard_normal((n_overwrites, dim)).astype(np.float32), axis=-1)

    neg_tokens = [[70000 + i * 3, 70001 + i * 3, 70002 + i * 3] for i in range(n_negatives)]
    neg_queries = l2_normalize(rng.standard_normal((n_negatives, dim)).astype(np.float32), axis=-1)
    unrelated_sem = l2_normalize(rng.standard_normal((n_eval, dim)).astype(np.float32), axis=-1)

    with tempfile.TemporaryDirectory(prefix="crystal_engram_b1_") as tmpdir:
        table_dir = Path(tmpdir) / "static_engram_262k"
        entries = [(exact_ngrams[i], exact_vals[i]) for i in range(n_eval)]
        entries.extend([(ow_tokens[i], ow_stale_vals[i]) for i in range(n_overwrites)])

        t_build0 = time.perf_counter()
        eng = MMapNGramEngram.build(
            table_dir,
            num_rows=mmap_rows,
            dim=dim,
            entries=entries,
            ngram_orders=(2, 3),
            num_heads=2,
            fill_random=True,
            seed=seed,
        )
        build_mmap_ms = (time.perf_counter() - t_build0) * 1000.0
        disk_mb = eng.disk_bytes() / (1024.0 * 1024.0)
        eng.close()

        # Measure fresh-subprocess RSS (baseline vs mmap open vs 100 lookups vs full fp32 RAM copy)
        sample_100 = (exact_ngrams + neg_tokens)[:100]
        rss_stats = _measure_mmap_rss_subprocess(table_dir, sample_100)

        # Open read-only and measure cold vs warm single-query mmap latency
        t_open0 = time.perf_counter()
        eng = MMapNGramEngram.open(table_dir)
        open_mmap_ms = (time.perf_counter() - t_open0) * 1000.0

        cold_times: List[float] = []
        for ng in exact_ngrams:
            t0 = time.perf_counter()
            _ = eng.lookup_ngram(ng)
            cold_times.append((time.perf_counter() - t0) * 1000.0)

        warm_times: List[float] = []
        for _ in range(3):
            for ng in exact_ngrams:
                t0 = time.perf_counter()
                _ = eng.lookup_ngram(ng)
                warm_times.append((time.perf_counter() - t0) * 1000.0)

        # Build 65,536-slot semantic ZeroSoftmaxBank with realistic near-miss + anisotropic distractors
        reserved = n_eval + 2 * n_chains + 2 * n_overwrites
        n_bg = max(0, semantic_slots - reserved)
        bank = ZeroSoftmaxBank(
            key_dim=dim,
            val_dim=dim,
            max_slots=semantic_slots,
            read_rule="kwta",
            tau=0.55,
            margin=0.08,
            voronoi_n_probes=20,
            seed=seed,
        )
        if n_bg > 0:
            shared_dir = l2_normalize(rng.standard_normal(dim).astype(np.float32))
            bg_k = rng.standard_normal((n_bg, dim)).astype(np.float32)
            bg_k = l2_normalize(bg_k + 0.15 * shared_dir[None, :], axis=-1)
            # 20% near-miss distractors at cos ~ 0.35 to paraphrase/overwrite keys
            n_near = n_bg // 5
            anchors = np.concatenate([para_keys, ow_keys, hop_a], axis=0)
            a_idx = rng.integers(0, anchors.shape[0], size=n_near)
            bg_k[:n_near] = l2_normalize(0.35 * anchors[a_idx] + math.sqrt(1.0 - 0.35 * 0.35) * bg_k[:n_near], axis=-1)
            bg_v = l2_normalize(rng.standard_normal((n_bg, dim)).astype(np.float32), axis=-1)
            bank.write(bg_k, bg_v, valence=0.0, surprise=0.2)

        bank.write(para_keys, para_vals, valence=1.0, surprise=2.0, pinned=True)
        bank.write(hop_a, hop_b, valence=1.0, surprise=2.0, pinned=True)
        bank.write(hop_b, hop_c, valence=1.0, surprise=2.0, pinned=True)
        bank.write(
            ctrl_keys,
            ctrl_vals,
            valence=1.0,
            surprise=2.0,
            pinned=True,
            key_ids=[f"ctrl-{i}" for i in range(n_overwrites)],
        )
        t_v0 = time.perf_counter()
        v_stats = bank.build_voronoi_index()
        voronoi_build_ms = (time.perf_counter() - t_v0) * 1000.0

        with eng, HybridEngramSidecar(static_engram=eng, semantic_bank=bank) as sidecar:
            # Snapshot untouched control vectors BEFORE live overwrites
            ctrl_before = [sidecar.query(tokens=neg_tokens[i % n_negatives], semantic_query=ctrl_keys[i]).values.copy() for i in range(n_overwrites)]

            # Perform live 1-shot overwrites (0 grad steps!) superseding stale static mmap entries
            for i in range(n_overwrites):
                sidecar.overwrite_fact(f"ow-{i}", ow_keys[i], ow_new_vals[i], valence=1.0, pinned=True)
            bank.build_voronoi_index()

            # Evaluate all three systems head-to-head: static_only, semantic_only, hybrid (semantic_override)
            arms: Dict[str, Dict[str, Any]] = {}
            for mode in ("static_only", "semantic_only", "semantic_override"):
                # (a) Exact rare-entity n-gram recall
                ex_cos: List[float] = []
                ex_hits = 0
                for i in range(n_eval):
                    r = sidecar.query(tokens=exact_ngrams[i], semantic_query=unrelated_sem[i], fusion_mode=mode)
                    c = _cosine(r.values, exact_vals[i]) if r.fired else 0.0
                    ex_cos.append(c)
                    if r.fired and c >= 0.90:
                        ex_hits += 1

                # (b) Paraphrased semantic queries (different surface tokens!)
                pa_cos: List[float] = []
                pa_hits = 0
                for i in range(n_eval):
                    r = sidecar.query(tokens=para_surface_tokens[i], semantic_query=para_queries[i], fusion_mode=mode)
                    c = _cosine(r.values, para_vals[i]) if r.fired else 0.0
                    pa_cos.append(c)
                    if r.fired and c >= 0.90:
                        pa_hits += 1

                # (c) 2-hop chained facts A -> B -> C
                h2_hits = 0
                for i in range(n_chains):
                    r = sidecar.query(
                        tokens=hop_tokens[i],
                        semantic_query=hop_a[i],
                        fusion_mode=mode,
                        hops=2,
                        top_k=1,
                    )
                    if r.fired and _cosine(r.values, hop_c[i]) >= 0.90:
                        h2_hits += 1

                # (d) Live 1-shot fact overwrite (superseding stale mmap facts) + untouched control drift
                ow_hits = 0
                for i in range(n_overwrites):
                    r = sidecar.query(tokens=ow_tokens[i], semantic_query=ow_keys[i], fusion_mode=mode)
                    if r.fired and _cosine(r.values, ow_new_vals[i]) >= 0.90:
                        ow_hits += 1

                ctrl_max_drift = 0.0
                for i in range(n_overwrites):
                    r = sidecar.query(tokens=neg_tokens[i % n_negatives], semantic_query=ctrl_keys[i], fusion_mode=mode)
                    if mode != "static_only":
                        d = float(np.max(np.abs(r.values - ctrl_before[i])))
                        if d > ctrl_max_drift:
                            ctrl_max_drift = d

                # (e) False alarm rate on 100 unrelated negative queries
                far_count = 0
                lat_ms: List[float] = []
                for i in range(n_negatives):
                    t0 = time.perf_counter()
                    r = sidecar.query(tokens=neg_tokens[i], semantic_query=neg_queries[i], fusion_mode=mode)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    if r.fired:
                        far_count += 1

                arms[mode] = {
                    "exact_ngram_acc": ex_hits / float(n_eval),
                    "exact_ngram_cos": float(np.mean(ex_cos)),
                    "paraphrase_acc": pa_hits / float(n_eval),
                    "paraphrase_cos": float(np.mean(pa_cos)),
                    "two_hop_acc": h2_hits / float(n_chains),
                    "live_overwrite_acc": ow_hits / float(n_overwrites),
                    "untouched_max_drift": ctrl_max_drift,
                    "false_alarms": far_count,
                    "false_alarm_rate": far_count / float(n_negatives),
                    "median_query_ms": float(np.median(lat_ms)),
                }

            # 1-token asynchronous overlap profiling (mmap + 65k Voronoi semantic in background)
            tok_stream = np.array([ow_tokens[i % n_overwrites] if i % 2 == 0 else exact_ngrams[i % n_eval][:2] + [0] for i in range(48)], dtype=np.int64)
            q_stream = np.stack([para_queries[i % n_eval] if i % 2 == 0 else neg_queries[i % n_negatives] for i in range(48)], axis=0)
            async_stats = sidecar.benchmark_overlap(tok_stream, q_stream, compute_ms=2.0, warmup=8)

    return {
        "mmap_rows": mmap_rows,
        "semantic_slots": semantic_slots,
        "dim": dim,
        "mmap_disk_mb": disk_mb,
        "mmap_build_ms": build_mmap_ms,
        "mmap_open_ms": open_mmap_ms,
        "mmap_cold_median_ms": float(np.median(cold_times)),
        "mmap_warm_median_ms": float(np.median(warm_times)),
        "rss": rss_stats,
        "semantic_ram_mb": bank.memory_bytes() / (1024.0 * 1024.0),
        "voronoi_clusters": int(v_stats.k_clusters),
        "voronoi_dead_clusters": int(v_stats.dead_clusters),
        "voronoi_cv": float(v_stats.balance_cv),
        "voronoi_build_ms": voronoi_build_ms,
        "arms": arms,
        "async_overlap": {
            "solo_compute_ms": async_stats.solo_compute_median_ms,
            "solo_lookup_ms": async_stats.solo_lookup_median_ms,
            "sync_ms": async_stats.sync_median_ms,
            "async_ms": async_stats.async_median_ms,
            "overhead_ms": async_stats.overhead_ms,
            "hidden_pct": async_stats.hidden_pct,
            "speedup_vs_sync": async_stats.speedup_vs_sync,
            "max_parity_diff": async_stats.max_parity_diff,
        },
    }


def run_benchmark_2_torch(
    *,
    train_steps: int = 1200,
    batch_size: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark 2: Real 4L PyTorch student LM Layer-2 offloading & 0-grad post-training injection."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from crystal_memory.torch_bridge import HybridEngramLayer2Adapter

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Task geometry: 2,048 rare entities = 32 prefix tokens x 64 body tokens
    # Neither token alone identifies the entity — true bigram resolution is required!
    n_prefixes = 32
    n_bodies = 64
    n_entities = n_prefixes * n_bodies  # 2048
    n_train_ent = 1536
    n_enc_ent = 256       # Rare encyclopedia entities in static mmap only
    n_new_ent = 256       # Brand-new entities injected into writable semantic bank AFTER training

    # Vocabulary layout
    BOS_TOK = 0
    OP_BASE = 1          # 4 ops: ADD mod 8, MAX, MIN, CROSS_EXTREME
    MOD_BASE = 5         # 2 selectors: GROUP, CODE
    QUERY_TOK = 7
    PREF_BASE = 16       # 16..47
    BODY_BASE = 64       # 64..127
    vocab_size = 160
    n_classes = 8
    engram_dim = 64

    # Ground-truth discrete entity properties: group(e), code(e) in {0..7}
    ent_group = rng.integers(0, n_classes, size=n_entities, dtype=np.int64)
    ent_code = rng.integers(0, n_classes, size=n_entities, dtype=np.int64)

    # Clean shared orthonormal attribute codebooks for engram value vectors (64D = 32D group + 32D code)
    q_g, _ = np.linalg.qr(rng.standard_normal((32, 32)).astype(np.float32))
    q_c, _ = np.linalg.qr(rng.standard_normal((32, 32)).astype(np.float32))
    group_basis = q_g[:n_classes]  # (8, 32)
    code_basis = q_c[:n_classes]   # (8, 32)

    def make_fact_vec(g_arr: np.ndarray, c_arr: np.ndarray) -> np.ndarray:
        v = np.concatenate([group_basis[g_arr], code_basis[c_arr]], axis=-1)
        return l2_normalize(v.astype(np.float32), axis=-1)

    ent_fact_vecs = make_fact_vec(ent_group, ent_code)  # (2048, 64)
    ent_sem_keys = l2_normalize(rng.standard_normal((n_entities, engram_dim)).astype(np.float32), axis=-1)

    def entity_to_bigram(e: int) -> Tuple[int, int]:
        return PREF_BASE + (e // n_bodies), BODY_BASE + (e % n_bodies)

    def compute_target(
        a: np.ndarray,
        b: np.ndarray,
        op: np.ndarray,
        mod: np.ndarray,
        g_tab: np.ndarray,
        c_tab: np.ndarray,
    ) -> np.ndarray:
        pa = np.where(mod == 0, g_tab[a], c_tab[a])
        pb = np.where(mod == 0, g_tab[b], c_tab[b])
        cross_v = np.where(mod == 0, np.maximum(g_tab[a], c_tab[b]), np.minimum(c_tab[a], g_tab[b]))
        ans = np.where(
            op == 0,
            (pa + pb) % n_classes,
            np.where(
                op == 1,
                np.maximum(pa, pb),
                np.where(op == 2, np.minimum(pa, pb), cross_v),
            ),
        )
        return ans.astype(np.int64)

    def sample_batch(
        ent_pool: np.ndarray,
        bsz: int,
        local_rng: np.random.Generator,
        *,
        g_tab: np.ndarray = ent_group,
        c_tab: np.ndarray = ent_code,
        sem_noise_std: float = 0.0,
        provide_sem_queries: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a = local_rng.choice(ent_pool, size=bsz, replace=True)
        b = local_rng.choice(ent_pool, size=bsz, replace=True)
        op = local_rng.integers(0, 4, size=bsz, dtype=np.int64)
        mod = local_rng.integers(0, 2, size=bsz, dtype=np.int64)
        y = compute_target(a, b, op, mod, g_tab, c_tab)

        toks = np.empty((bsz, 8), dtype=np.int64)
        toks[:, 0] = BOS_TOK
        toks[:, 1] = PREF_BASE + (a // n_bodies)
        toks[:, 2] = BODY_BASE + (a % n_bodies)
        toks[:, 3] = OP_BASE + op
        toks[:, 4] = PREF_BASE + (b // n_bodies)
        toks[:, 5] = BODY_BASE + (b % n_bodies)
        toks[:, 6] = MOD_BASE + mod
        toks[:, 7] = QUERY_TOK

        sem_q = np.zeros((bsz, 8, engram_dim), dtype=np.float32)
        if provide_sem_queries:
            qa = ent_sem_keys[a]
            qb = ent_sem_keys[b]
            if sem_noise_std > 0.0:
                na = l2_normalize(local_rng.standard_normal(qa.shape).astype(np.float32), axis=-1)
                nb = l2_normalize(local_rng.standard_normal(qb.shape).astype(np.float32), axis=-1)
                c_sig = math.sqrt(max(1.0 - sem_noise_std * sem_noise_std, 0.01))
                qa = l2_normalize(c_sig * qa + sem_noise_std * na, axis=-1)
                qb = l2_normalize(c_sig * qb + sem_noise_std * nb, axis=-1)
            sem_q[:, 2, :] = qa
            sem_q[:, 5, :] = qb

        return (
            torch.from_numpy(toks).to(device),
            torch.from_numpy(y).to(device),
            torch.from_numpy(sem_q).to(device),
        )

    class StudentBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_ff, bias=False),
                nn.GELU(),
                nn.Linear(d_ff, d_model, bias=False),
            )

        def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
            x = x + a
            return x + self.mlp(self.ln2(x))

    class TinyStudentLM(nn.Module):
        """4-layer ~2M-parameter causal Transformer with optional Layer-2 Hybrid Engram Adapter."""

        def __init__(self, engram_adapter: HybridEngramLayer2Adapter | None = None) -> None:
            super().__init__()
            d_model, n_heads, d_ff = 192, 4, 768
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(8, d_model)
            self.blocks = nn.ModuleList([StudentBlock(d_model, n_heads, d_ff) for _ in range(4)])
            self.engram_adapter = engram_adapter
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, n_classes, bias=False)
            mask = torch.triu(torch.full((8, 8), float("-inf")), diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)

        def forward(self, toks: torch.Tensor, sem_q: torch.Tensor | None = None) -> torch.Tensor:
            b, t = toks.shape
            pos = torch.arange(t, device=toks.device).unsqueeze(0)
            x = self.tok_emb(toks) + self.pos_emb(pos)
            for li, blk in enumerate(self.blocks):
                if li == 1 and self.engram_adapter is not None:
                    # Layer-2 hybrid engram injection (entering Layer 2, before blocks 2..4)
                    x, _ = self.engram_adapter(x, token_ids=toks, semantic_queries=sem_q, use_voronoi=False)
                x = blk(x, self.causal_mask[:t, :t])
            return self.head(self.ln_f(x[:, -1, :]))

    # Build static mmap table on disk containing entities 0..1791 (training + rare encyclopedia)
    # Entities 1792..2047 are EXCLUDED from static mmap and training!
    with tempfile.TemporaryDirectory(prefix="crystal_engram_b2_") as tmpdir:
        mmap_entries = [
            (entity_to_bigram(e), ent_fact_vecs[e])
            for e in range(n_train_ent + n_enc_ent)
        ]
        static_engram = MMapNGramEngram.build(
            Path(tmpdir) / "student_l2_mmap",
            num_rows=65536,
            dim=engram_dim,
            entries=mmap_entries,
            ngram_orders=(2,),
            num_heads=2,
            fill_random=True,
            seed=seed,
        )

        with static_engram:
            adapter = HybridEngramLayer2Adapter(
                d_model=192,
                engram_dim=engram_dim,
                static_engram=static_engram,
                max_slots=2048,
                read_rule="kwta",
                tau=0.55,
                margin=0.08,
                share_value_proj=True,
                semantic_overrides_static=True,
                seed=seed,
            )

            torch.manual_seed(seed)
            arm_no = TinyStudentLM(engram_adapter=None).to(device)
            torch.manual_seed(seed)
            arm_hyb = TinyStudentLM(engram_adapter=adapter).to(device)

            params_no = sum(p.numel() for p in arm_no.parameters())
            params_hyb = sum(p.numel() for p in arm_hyb.parameters())

            train_pool = np.arange(0, n_train_ent, dtype=np.int64)
            enc_pool = np.arange(n_train_ent, n_train_ent + n_enc_ent, dtype=np.int64)
            new_pool = np.arange(n_train_ent + n_enc_ent, n_entities, dtype=np.int64)
            ow_pool = np.arange(0, 64, dtype=np.int64)
            untouched_pool = np.arange(64, 192, dtype=np.int64)

            def train_arm(model: TinyStudentLM, use_sem: bool) -> Tuple[float, float]:
                opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=2e-4)
                tr_rng = np.random.default_rng(seed + 101)
                model.train()
                t0 = time.perf_counter()
                last_loss = 0.0
                for _ in range(train_steps):
                    toks, y, sem_q = sample_batch(train_pool, batch_size, tr_rng, provide_sem_queries=use_sem)
                    logits = model(toks, sem_q if use_sem else None)
                    loss = F.cross_entropy(logits, y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    last_loss = float(loss.item())
                if device.type == "mps":
                    torch.mps.synchronize()
                elif device.type == "cuda":
                    torch.cuda.synchronize()
                return time.perf_counter() - t0, last_loss

            @torch.no_grad()
            def eval_pool(
                model: TinyStudentLM,
                pool: np.ndarray,
                *,
                n_samples: int = 512,
                g_tab: np.ndarray = ent_group,
                c_tab: np.ndarray = ent_code,
                provide_sem: bool = False,
                sem_noise_std: float = 0.0,
                eval_seed: int = 999,
            ) -> float:
                model.eval()
                erng = np.random.default_rng(eval_seed)
                toks, y, sem_q = sample_batch(
                    pool,
                    n_samples,
                    erng,
                    g_tab=g_tab,
                    c_tab=c_tab,
                    provide_sem_queries=provide_sem,
                    sem_noise_std=sem_noise_std,
                )
                logits = model(toks, sem_q if provide_sem else None)
                preds = logits.argmax(dim=-1)
                return float((preds == y).float().mean().item())

            # Train both arms under identical steps, batch size, optimizer, and data stream
            t_no, loss_no = train_arm(arm_no, use_sem=False)
            t_hyb, loss_hyb = train_arm(arm_hyb, use_sem=False)

            # Evaluate BEFORE any post-training writes
            res_no_seen = eval_pool(arm_no, train_pool, eval_seed=1001)
            res_hyb_seen = eval_pool(arm_hyb, train_pool, eval_seed=1001)

            res_no_enc = eval_pool(arm_no, enc_pool, eval_seed=1002)
            res_hyb_enc = eval_pool(arm_hyb, enc_pool, eval_seed=1002)

            # ZERO-GRAD POST-TRAINING INJECTION: write 256 brand-new unseen entities into writable semantic bank
            adapter.write_semantic(
                ent_sem_keys[new_pool],
                ent_fact_vecs[new_pool],
                key_ids=[f"new-{e}" for e in new_pool.tolist()],
                valence=1.0,
                pinned=True,
            )
            res_no_new_exact = eval_pool(arm_no, new_pool, provide_sem=False, eval_seed=1003)
            res_hyb_new_exact = eval_pool(arm_hyb, new_pool, provide_sem=True, sem_noise_std=0.0, eval_seed=1003)
            # Paraphrased / noisy semantic query (noise_std=0.475 => cos ~ 0.88)
            res_hyb_new_para = eval_pool(arm_hyb, new_pool, provide_sem=True, sem_noise_std=0.475, eval_seed=1004)

            # ZERO-GRAD LIVE OVERWRITE: mutate properties of entities 0..63 in writable bank while static mmap stays STALE!
            mut_group = ent_group.copy()
            mut_code = ent_code.copy()
            mut_group[ow_pool] = (mut_group[ow_pool] + 3) % n_classes
            mut_code[ow_pool] = (mut_code[ow_pool] + 5) % n_classes
            mut_vecs = make_fact_vec(mut_group[ow_pool], mut_code[ow_pool])
            for idx, e in enumerate(ow_pool.tolist()):
                adapter.overwrite_semantic(f"mut-{e}", ent_sem_keys[e], mut_vecs[idx], valence=1.0, pinned=True)

            res_no_ow = eval_pool(arm_no, ow_pool, g_tab=mut_group, c_tab=mut_code, eval_seed=1005)
            res_hyb_ow = eval_pool(arm_hyb, ow_pool, g_tab=mut_group, c_tab=mut_code, provide_sem=True, eval_seed=1005)
            res_hyb_untouched = eval_pool(arm_hyb, untouched_pool, provide_sem=True, eval_seed=1006)

    return {
        "device": str(device),
        "train_steps": train_steps,
        "batch_size": batch_size,
        "chance_accuracy": 1.0 / n_classes,
        "arm_no_engram": {
            "params": params_no,
            "train_sec": t_no,
            "final_loss": loss_no,
            "heldout_reasoning_acc": res_no_seen,
            "rare_encyclopedia_acc": res_no_enc,
            "post_train_new_exact_acc": res_no_new_exact,
            "post_train_live_overwrite_acc": res_no_ow,
        },
        "arm_hybrid_engram": {
            "params": params_hyb,
            "adapter_overhead_params": params_hyb - params_no,
            "train_sec": t_hyb,
            "final_loss": loss_hyb,
            "heldout_reasoning_acc": res_hyb_seen,
            "rare_encyclopedia_acc": res_hyb_enc,
            "post_train_new_exact_acc": res_hyb_new_exact,
            "post_train_new_paraphrase_acc": res_hyb_new_para,
            "post_train_live_overwrite_acc": res_hyb_ow,
            "untouched_entities_acc": res_hyb_untouched,
        },
    }


def _print_report(b1: Dict[str, Any], b2: Dict[str, Any] | None) -> None:
    print("=" * 84)
    print("crystal-memory v0.2.0 — Hybrid mmap SSD Static + Writable Semantic Engram Benchmark")
    print("=" * 84)
    rss = b1["rss"]
    print(
        f"\n[Benchmark 1] Disk / RAM / Latency / Capability Matrix "
        f"({b1['mmap_rows']:,} mmap rows + {b1['semantic_slots']:,} semantic slots, D={b1['dim']})"
    )
    print(
        f"  mmap On-Disk Size:     {b1['mmap_disk_mb']:.2f} MB  "
        f"(build: {b1['mmap_build_ms']:.1f} ms | open: {b1['mmap_open_ms']:.2f} ms)"
    )
    print(
        f"  Subprocess RSS Delta:  +{rss['mmap_open_delta_mb']:.2f} MB on open | "
        f"+{rss['mmap_100_lookups_delta_mb']:.2f} MB after 100 lookups "
        f"(vs +{rss['full_f32_copy_delta_mb']:.2f} MB full fp32 RAM copy)"
    )
    print(
        f"  mmap Lookup Latency:   cold {b1['mmap_cold_median_ms']:.3f} ms | "
        f"warm {b1['mmap_warm_median_ms']:.3f} ms"
    )
    print(
        f"  Semantic Voronoi Bank: {b1['semantic_ram_mb']:.2f} MB RAM | "
        f"{b1['voronoi_clusters']} clusters ({b1['voronoi_dead_clusters']} dead, CV={b1['voronoi_cv']:.3f}, "
        f"build {b1['voronoi_build_ms']:.1f} ms)"
    )
    print()
    hdr = f"{'Tier / Mode':<28} {'Exact N-Gram':>12} {'Paraphrase':>12} {'2-Hop Chain':>12} {'Live Overwrite':>14} {'FAR (100)':>10} {'Med ms':>8}"
    print(hdr)
    print("-" * len(hdr))
    labels = {
        "static_only": "Static mmap N-Gram Only",
        "semantic_only": "Writable Semantic k-WTA Only",
        "semantic_override": "Hybrid Engram (mmap + k-WTA)",
    }
    for mode in ("static_only", "semantic_only", "semantic_override"):
        a = b1["arms"][mode]
        print(
            f"{labels[mode]:<28} "
            f"{a['exact_ngram_acc']*100:>11.1f}% "
            f"{a['paraphrase_acc']*100:>11.1f}% "
            f"{a['two_hop_acc']*100:>11.1f}% "
            f"{a['live_overwrite_acc']*100:>13.1f}% "
            f"{a['false_alarms']:>4d}/100   "
            f"{a['median_query_ms']:>7.3f}"
        )
    hyb = b1["arms"]["semantic_override"]
    print(f"\n  Untouched Control Forgetting Drift (after live overwrites): {hyb['untouched_max_drift']:.6f}")
    ov = b1["async_overlap"]
    print(
        f"  1-Token Async Overlap: compute {ov['solo_compute_ms']:.3f} ms | "
        f"hybrid lookup {ov['solo_lookup_ms']:.3f} ms | sync {ov['sync_ms']:.3f} ms | "
        f"async {ov['async_ms']:.3f} ms ({ov['overhead_ms']:+.3f} ms = {ov['hidden_pct']:.1f}% hidden, "
        f"{ov['speedup_vs_sync']:.2f}x vs sync, parity={ov['max_parity_diff']:.1e})"
    )

    if b2 is not None:
        no = b2["arm_no_engram"]
        hb = b2["arm_hybrid_engram"]
        print(
            f"\n[Benchmark 2] Real 4L PyTorch Student LM Layer-2 Offloading "
            f"(device={b2['device']}, {b2['train_steps']} steps, chance={b2['chance_accuracy']*100:.2f}%)"
        )
        print(
            f"  Parameters: arm_no_engram={no['params']:,} ({no['train_sec']:.1f}s) | "
            f"arm_hybrid_engram={hb['params']:,} (+{hb['adapter_overhead_params']:,} adapter, {hb['train_sec']:.1f}s)"
        )
        print()
        hdr2 = f"{'Metric (8-way Compositional Reasoning)':<46} {'arm_no_engram':>14} {'arm_hybrid_engram':>18}"
        print(hdr2)
        print("-" * len(hdr2))
        print(f"{'Held-out Reasoning (seen entities)':<46} {no['heldout_reasoning_acc']*100:>13.1f}% {hb['heldout_reasoning_acc']*100:>17.1f}%")
        print(f"{'Rare Encyclopedia Entities (mmap SSD)':<46} {no['rare_encyclopedia_acc']*100:>13.1f}% {hb['rare_encyclopedia_acc']*100:>17.1f}%")
        print(f"{'Brand-New Post-Train Entities (0 grad, exact)':<46} {no['post_train_new_exact_acc']*100:>13.1f}% {hb['post_train_new_exact_acc']*100:>17.1f}%")
        print(f"{'Brand-New Post-Train Entities (0 grad, para.)':<46} {'(N/A)':>14} {hb['post_train_new_paraphrase_acc']*100:>17.1f}%")
        print(f"{'Live Fact Overwrite vs Stale mmap (0 grad)':<46} {no['post_train_live_overwrite_acc']*100:>13.1f}% {hb['post_train_live_overwrite_acc']*100:>17.1f}%")
        print(f"{'Untouched Entities After Overwrite':<46} {'(N/A)':>14} {hb['untouched_entities_acc']*100:>17.1f}%")
    print("=" * 84)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hybrid mmap SSD + Writable Semantic Engrams.")
    parser.add_argument("--mmap-rows", type=int, default=262144, help="Rows in static mmap n-gram table.")
    parser.add_argument("--semantic-slots", type=int, default=65536, help="Slots in semantic Voronoi bank.")
    parser.add_argument("--dim", type=int, default=128, help="Embedding dimensionality for Benchmark 1.")
    parser.add_argument("--steps", type=int, default=1200, help="Training steps for Benchmark 2 student LMs.")
    parser.add_argument("--skip-torch", action="store_true", help="Run Benchmark 1 only.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = parser.parse_args()

    b1 = run_benchmark_1(
        mmap_rows=args.mmap_rows,
        semantic_slots=args.semantic_slots,
        dim=args.dim,
        seed=args.seed,
    )
    b2 = None if args.skip_torch else run_benchmark_2_torch(train_steps=args.steps, seed=args.seed)
    if args.json:
        print(json.dumps({"benchmark_1": b1, "benchmark_2": b2}, indent=2))
    else:
        _print_report(b1, b2)


if __name__ == "__main__":
    main()
