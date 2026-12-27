"""Comprehensive tests for MMapNGramEngram, HybridEngramSidecar, and HybridEngramLayer2Adapter."""

from __future__ import annotations

import numpy as np
import pytest

import crystal_memory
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


def test_version_is_0_5_0():
    assert crystal_memory.__version__ == "0.5.0"


def test_mmap_ngram_build_open_exact_recall_and_silence(tmp_path):
    rng = np.random.default_rng(7)
    dim = 64
    v_bi = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_tri = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_bi_shared = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_tri_override = l2_normalize(rng.standard_normal(dim).astype(np.float32))

    entries = [
        ([101, 202], v_bi),
        ([303, 404, 505], v_tri),
        ([700, 800], v_bi_shared),
        ([600, 700, 800], v_tri_override),
    ]
    table_dir = tmp_path / "dense_engram"
    # Dense fill_random=True puts real non-zero int8 weights into every row on disk
    with MMapNGramEngram.build(
        table_dir,
        num_rows=16384,
        dim=dim,
        entries=entries,
        ngram_orders=(2, 3),
        num_heads=2,
        fill_random=True,
        seed=42,
    ) as eng:
        assert eng.num_rows == 16384
        assert eng.dim == dim
        assert eng.total_heads == 4
        assert eng.disk_bytes() >= 16384 * (dim + 2)

        # 1. Exact bigram recall (int8 quantization preserves > 0.999 cosine)
        r_bi = eng.lookup_ngram([9999, 101, 202])
        assert bool(r_bi.fired)
        assert float(r_bi.agreement) > 0.99
        assert _cosine(r_bi.values, v_bi) > 0.998

        # 2. Exact trigram recall even when trailing bigram is random background
        r_tri = eng.lookup_ngram([303, 404, 505])
        assert bool(r_tri.fired)
        assert float(r_tri.agreement) > 0.99
        assert _cosine(r_tri.values, v_tri) > 0.998

        # 3. Longest-order preference: trigram (600, 700, 800) beats bigram (700, 800)
        r_pref = eng.lookup_ngram([600, 700, 800])
        assert bool(r_pref.fired)
        assert _cosine(r_pref.values, v_tri_override) > 0.998
        r_bi_only = eng.lookup_ngram([1111, 700, 800])
        assert bool(r_bi_only.fired)
        assert _cosine(r_bi_only.values, v_bi_shared) > 0.998

        # 4. Unseen n-grams stay completely silent despite 100% dense random background rows
        false_alarms = 0
        for u in range(50):
            r_miss = eng.lookup_ngram([50000 + u * 3, 50001 + u * 3, 50002 + u * 3])
            if bool(r_miss.fired):
                false_alarms += 1
            else:
                assert float(np.linalg.norm(r_miss.values)) == 0.0
        assert false_alarms == 0

        # 5. Unconditional PLE mode (consensus_gating=False) returns non-zero dense vector
        r_ple = eng.lookup_ngram([50000, 50001, 50002], consensus_gating=False)
        assert bool(r_ple.fired)
        assert float(np.linalg.norm(r_ple.values)) > 0.1

    # Re-open lazily read-only and verify vectorized sequence lookup & async prefetch parity
    with MMapNGramEngram.open(table_dir) as eng2:
        seq = np.array([[9, 101, 202, 303, 404, 505, 600, 700, 800]], dtype=np.int64)
        seq_res = eng2.lookup_tokens(seq)
        assert seq_res.values.shape == (1, 9, dim)
        assert not bool(seq_res.fired[0, 0])
        assert float(np.linalg.norm(seq_res.values[0, 0])) == 0.0
        # Verify every position t matches lookup_ngram(seq[0, :t+1]) bit-for-bit
        for t in range(seq.shape[1]):
            ref = eng2.lookup_ngram(seq[0, : t + 1])
            assert bool(seq_res.fired[0, t]) == bool(ref.fired)
            assert float(np.max(np.abs(seq_res.values[0, t] - ref.values))) < 1e-6

        # Batch lookup matches single lookup
        batch_res = eng2.lookup_batch(np.array([[9999, 101, 202], [303, 404, 505]], dtype=np.int64))
        assert bool(batch_res.fired[0]) and bool(batch_res.fired[1])
        assert _cosine(batch_res.values[0], v_bi) > 0.998
        assert _cosine(batch_res.values[1], v_tri) > 0.998

        # Async background prefetch matches sync bit-for-bit
        fut = eng2.prefetch_async([303, 404, 505])
        pf_res = fut.result(timeout=5.0)
        assert bool(pf_res.fired)
        assert float(np.max(np.abs(pf_res.values - v_tri))) < 0.05
        assert float(np.max(np.abs(pf_res.values - eng2.lookup_ngram([303, 404, 505]).values))) == 0.0

        fut_seq = eng2.prefetch_async(seq, sequence_mode=True)
        pf_seq = fut_seq.result(timeout=5.0)
        assert float(np.max(np.abs(pf_seq.values - seq_res.values))) == 0.0


def test_hybrid_sidecar_paraphrase_2hop_live_overwrite_and_async_parity(tmp_path):
    rng = np.random.default_rng(19)
    dim = 64

    # Create static mmap table with exact rare entity facts (including one that will go stale)
    v_exact = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_stale = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_updated = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_untouched = l2_normalize(rng.standard_normal(dim).astype(np.float32))

    # Paraphrase fact (not stored in static mmap under paraphrased surface tokens)
    k_para_base = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_para = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    k_para_query = l2_normalize(0.86 * k_para_base + 0.51 * l2_normalize(rng.standard_normal(dim).astype(np.float32)))

    # 2-hop chain A -> B -> C
    k_a = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    k_b = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    k_c = l2_normalize(rng.standard_normal(dim).astype(np.float32))

    # Mutable entity key + untouched control key
    k_mut = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    k_ctrl = l2_normalize(rng.standard_normal(dim).astype(np.float32))

    table_dir = tmp_path / "hybrid_mmap"
    eng = MMapNGramEngram.build(
        table_dir,
        num_rows=16384,
        dim=dim,
        entries=[
            ([10, 20, 30], v_exact),
            ([40, 50, 60], v_stale),
        ],
        fill_random=True,
        seed=123,
    )
    bank = ZeroSoftmaxBank(
        key_dim=dim,
        val_dim=dim,
        max_slots=2048,
        read_rule="kwta",
        tau=0.55,
        margin=0.08,
        n_voronoi_clusters=16,
        voronoi_n_probes=12,
        seed=123,
    )
    # Add 1,000 distractors so Voronoi routing engages
    bg_k = l2_normalize(rng.standard_normal((1000, dim)).astype(np.float32))
    bg_v = l2_normalize(rng.standard_normal((1000, dim)).astype(np.float32))
    bank.write(bg_k, bg_v)
    bank.write(k_para_base, v_para, valence=1.0, key_ids=["para-1"])
    bank.write(np.stack([k_a, k_b]), np.stack([k_b, k_c]), valence=[1.0, 1.0], key_ids=["hop-ab", "hop-bc"])
    bank.write(k_ctrl, v_untouched, valence=1.0, key_ids=["ctrl-1"])
    bank.build_voronoi_index()

    with eng, HybridEngramSidecar(static_engram=eng, semantic_bank=bank) as sidecar:
        # 1. Exact rare entity hits static mmap tier
        q_noise = l2_normalize(rng.standard_normal(dim).astype(np.float32))
        res_exact = sidecar.query(tokens=[10, 20, 30], semantic_query=q_noise)
        assert res_exact.fired and res_exact.source == "static"
        assert _cosine(res_exact.values, v_exact) > 0.998

        # 2. Paraphrase query (different surface tokens -> static silent, semantic hits!)
        res_para = sidecar.query(tokens=[888, 999, 777], semantic_query=k_para_query)
        assert res_para.fired and not res_para.static_fired and res_para.source == "semantic"
        assert _cosine(res_para.values, v_para) > 0.999

        # 3. 2-hop chained recall A -> B -> C
        res_2hop = sidecar.query(tokens=[888, 999, 777], semantic_query=k_a, hops=2, top_k=1)
        assert res_2hop.fired and res_2hop.source == "semantic"
        assert _cosine(res_2hop.values, k_c) > 0.999

        # 4. Before overwrite: stale fact comes from read-only mmap table
        res_before = sidecar.query(tokens=[40, 50, 60], semantic_query=k_mut)
        assert res_before.fired and res_before.source == "static"
        assert _cosine(res_before.values, v_stale) > 0.998

        # Live 1-shot overwrite in writable semantic bank supersedes stale read-only mmap!
        sidecar.overwrite_fact("mut-1", k_mut, v_updated, valence=1.0, pinned=True)
        res_after = sidecar.query(tokens=[40, 50, 60], semantic_query=k_mut)
        assert res_after.fired and res_after.static_fired and res_after.source == "semantic_override"
        assert _cosine(res_after.values, v_updated) > 0.999

        # Untouched control fact has 0.0000 forgetting
        res_ctrl = sidecar.query(tokens=[888, 999, 777], semantic_query=k_ctrl)
        assert res_ctrl.fired and float(np.max(np.abs(res_ctrl.values - v_untouched))) < 1e-6

        # 5. Unrelated miss stays completely silent (0% FAR)
        res_miss = sidecar.query(tokens=[91001, 91002, 91003], semantic_query=q_noise)
        assert res_miss.is_silent and res_miss.source == "silent"
        assert float(np.linalg.norm(res_miss.values)) == 0.0

        # 6. Blend mode combines both when both fire
        res_blend = sidecar.query(tokens=[40, 50, 60], semantic_query=k_mut, fusion_mode="blend")
        assert res_blend.fired and res_blend.source == "hybrid"
        expected_blend = 0.5 * res_blend.static_values + 0.5 * v_updated
        assert _cosine(res_blend.values, expected_blend) > 0.999

        # 7. 1-step async overlap benchmark + exact 0.0 bit-identical parity
        t_steps = 16
        tok_seq = np.array([[10, 20, 30] if i % 2 == 0 else [40, 50, 60] for i in range(t_steps)], dtype=np.int64)
        q_seq = np.stack([k_para_query if i % 3 == 0 else k_mut for i in range(t_steps)], axis=0)
        stats = sidecar.benchmark_overlap(tok_seq, q_seq, compute_ms=1.0, warmup=3)
        assert stats.max_parity_diff == 0.0
        assert stats.n_steps == t_steps - 3


def test_torch_hybrid_engram_layer2_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    from crystal_memory.torch_bridge import HybridEngramLayer2Adapter

    torch.manual_seed(0)
    rng = np.random.default_rng(11)
    dim = 32
    d_model = 48

    v_static = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    v_override = l2_normalize(rng.standard_normal(dim).astype(np.float32))
    k_override = l2_normalize(rng.standard_normal(dim).astype(np.float32))

    eng = MMapNGramEngram.build(
        tmp_path / "torch_l2_mmap",
        num_rows=8192,
        dim=dim,
        entries=[([11, 22], v_static)],
        ngram_orders=(2,),
        num_heads=2,
        fill_random=True,
        seed=5,
    )

    with eng:
        adapter = HybridEngramLayer2Adapter(
            d_model=d_model,
            engram_dim=dim,
            static_engram=eng,
            share_value_proj=True,
            semantic_overrides_static=True,
        )

        # Token 2 completes bigram (11, 22) -> static mmap fires ONLY at t=2
        toks = torch.tensor([[5, 11, 22, 99, 100]], dtype=torch.long)
        h = torch.randn(1, 5, d_model, requires_grad=True)

        # Case A: Static-only hit at t=2; silent positions have exact 0.0 delta
        y, summary = adapter(h, token_ids=toks)
        assert bool(summary.static_fired[0, 2].item())
        assert not bool(summary.static_fired[0, 0].item())
        assert not bool(summary.static_fired[0, 4].item())
        assert float((y[0, 0] - h[0, 0]).abs().max().item()) == 0.0
        assert float((y[0, 4] - h[0, 4]).abs().max().item()) == 0.0
        assert float((y[0, 2] - h[0, 2]).abs().max().item()) > 1e-4

        # Gradients flow cleanly through static projection, gate, scale, and h
        y[:, 2, :].pow(2).sum().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert float(adapter.static_proj.weight.grad.abs().sum().item()) > 0.0
        assert float(adapter.static_gate.weight.grad.abs().sum().item()) > 0.0
        assert float(adapter.static_scale.grad.abs().item()) > 0.0

        # Case B: Live 0-grad semantic overwrite supersedes static mmap at t=2
        adapter.zero_grad(set_to_none=True)
        adapter.overwrite_semantic("ent-11-22", k_override, v_override)
        sem_q = torch.zeros(1, 5, dim)
        sem_q[0, 2] = torch.from_numpy(k_override)
        h2 = torch.randn(1, 5, d_model, requires_grad=True)
        y2, summary2 = adapter(h2, token_ids=toks, semantic_queries=sem_q)
        assert bool(summary2.static_fired[0, 2].item())
        assert bool(summary2.semantic_fired[0, 2].item())
        assert _cosine(summary2.semantic_values[0, 2].detach().numpy(), v_override) > 0.999

        # Case C: Causal shift=1 guarantees zero future leak in Jacobian
        h3 = torch.randn(1, 5, d_model, requires_grad=True)
        y3, _ = adapter(h3, token_ids=toks, semantic_queries=sem_q, shift=1)
        assert float((y3[0, 0] - h3[0, 0]).abs().max().item()) == 0.0
        y3[:, 3, :].pow(2).sum().backward()
        assert float(h3.grad[:, 4:, :].abs().max().item()) == 0.0
