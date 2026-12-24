"""Tests for zero-softmax read rules, balanced Voronoi routing, valence, BMR eviction, and multi-hop recall."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from crystal_memory import (
    AntipodalValenceEncoder,
    BalancedVoronoiRouter,
    ZeroSoftmaxBank,
    fwht_last_dim,
    gini_index,
    l2_normalize,
    zero_softmax_read,
    zero_softmax_read_sparse,
)


def test_antipodal_valence_exact_geometry():
    enc = AntipodalValenceEncoder(embed_dim=16, seed=7)
    e_pos = enc.encode(1.0)
    e_neg = enc.encode(-1.0)
    e_neu = enc.encode(0.0)

    # Biological V-shaped salience norms: ||e(±1)|| = 2.0, ||e(0)|| = 1.0
    assert np.isclose(np.linalg.norm(e_pos), 2.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(e_neg), 2.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(e_neu), 1.0, atol=1e-5)

    # Exact antipodal & orthogonal cosines
    cos_pn = float(np.dot(e_pos, e_neg) / (np.linalg.norm(e_pos) * np.linalg.norm(e_neg)))
    cos_p0 = float(np.dot(e_pos, e_neu) / (np.linalg.norm(e_pos) * np.linalg.norm(e_neu)))
    cos_n0 = float(np.dot(e_neg, e_neu) / (np.linalg.norm(e_neg) * np.linalg.norm(e_neu)))
    assert np.isclose(cos_pn, -1.0, atol=1e-5)
    assert np.isclose(cos_p0, 0.0, atol=1e-5)
    assert np.isclose(cos_n0, 0.0, atol=1e-5)


def test_fwht_orthonormality_and_gini():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 64)).astype(np.float32)
    y = fwht_last_dim(x)
    x_rec = fwht_last_dim(y)
    assert np.allclose(x_rec, x, atol=1e-5)
    assert np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-5)

    uniform = np.ones(100, dtype=np.float32) / 100.0
    one_hot = np.zeros(100, dtype=np.float32)
    one_hot[0] = 1.0
    assert gini_index(uniform) < 1e-6
    assert gini_index(one_hot) > 0.98
    assert np.isclose(gini_index(np.array([1.0, 0.0]), total_slots=100), gini_index(one_hot), atol=1e-6)


def test_zero_softmax_rules_vs_softmax_dilution_and_silence():
    rng = np.random.default_rng(11)
    n, d = 4096, 64
    bg = l2_normalize(rng.standard_normal((1, d), dtype=np.float32), axis=-1)
    vals = l2_normalize(rng.standard_normal((n, d), dtype=np.float32) + 0.3 * bg, axis=-1)
    scores_pos = rng.uniform(-0.15, 0.25, size=(n,)).astype(np.float32)
    scores_pos[17] = 0.95  # single strong match

    # Softmax loses mass to 4,095 fillers while kwta & relu2 keep clean signal
    out_sm, w_sm, fired_sm = zero_softmax_read(scores_pos, vals, rule="softmax", temperature=0.12)
    out_kw, w_kw, fired_kw = zero_softmax_read(scores_pos, vals, rule="kwta", top_k=2, tau=0.55, margin=0.08)
    out_r2, w_r2, fired_r2 = zero_softmax_read(scores_pos, vals, rule="relu2", top_k=2, tau=0.55, margin=0.08)
    out_tr, _, fired_tr = zero_softmax_read(scores_pos, vals, rule="tropical", top_k=2, tau=0.55, margin=0.08)

    assert bool(fired_sm) and bool(fired_kw) and bool(fired_r2) and bool(fired_tr)
    assert float(w_kw[17]) == pytest.approx(1.0, abs=1e-5)
    assert float(w_r2[17]) == pytest.approx(1.0, abs=1e-5)
    assert float(w_sm[17]) < 0.70  # diluted by filler denominator
    assert float(np.dot(l2_normalize(out_kw), vals[17])) > 0.999
    assert float(np.dot(l2_normalize(out_r2), vals[17])) > 0.999
    assert float(np.dot(l2_normalize(out_tr), vals[17])) > 0.999

    # Negative control: no score above tau -> zero-softmax rules stay strictly silent (0.0 output!)
    scores_neg = rng.uniform(-0.2, 0.35, size=(32, n)).astype(np.float32)
    for rule in ("kwta", "relu2", "tropical"):
        out_n, fired_n, _, _, _ = zero_softmax_read_sparse(scores_neg, vals, rule=rule, tau=0.55, margin=0.08)
        assert int(np.count_nonzero(fired_n)) == 0
        assert float(np.max(np.abs(out_n))) == 0.0

    # Softmax cannot stay silent: fires 32/32 false alarms
    _, fired_sm_n, _, _, _ = zero_softmax_read_sparse(scores_neg, vals, rule="softmax", temperature=0.12)
    assert int(np.count_nonzero(fired_sm_n)) == 32


def test_balanced_voronoi_router_zero_dead_clusters():
    rng = np.random.default_rng(22)
    keys = l2_normalize(rng.standard_normal((2048, 64), dtype=np.float32), axis=-1)
    router = BalancedVoronoiRouter(k_clusters=32, dim=64, balanced=True, seed=22)
    stats = router.fit(keys, epochs=3.0)
    assert stats.k_clusters == 32
    assert stats.dead_clusters == 0
    assert stats.balance_cv < 0.45
    probes = router.top_probes(keys[:10], n_probes=4)
    assert probes.shape == (10, 4)


def test_bank_valence_overwrite_bmr_eviction_and_multihop(tmp_path: Path):
    rng = np.random.default_rng(33)
    dim = 64
    bank = ZeroSoftmaxBank(key_dim=dim, max_slots=1200, read_rule="kwta", tau=0.55, margin=0.08, seed=33)

    # Populate 1,000 background slots
    bg_k = l2_normalize(rng.standard_normal((1000, dim), dtype=np.float32), axis=-1)
    bg_v = l2_normalize(rng.standard_normal((1000, dim), dtype=np.float32), axis=-1)
    bank.write(bg_k, bg_v, valence=0.0, surprise=0.2)

    # 1. Signed valence disambiguation for same semantic key (+1 verified vs -1 hazard)
    k_shared = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_safe = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_hazard = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    bank.write(k_shared, v_safe, valence=1.0, pinned=True, key_ids=["fact-safe"])
    bank.write(k_shared, v_hazard, valence=-1.0, pinned=True, key_ids=["fact-hazard"])

    res_pos = bank.query(k_shared, query_valence=1.0, overwrite_mode="none", top_k=1)
    res_neg = bank.query(k_shared, query_valence=-1.0, overwrite_mode="none", top_k=1)
    assert bool(res_pos.fired) and float(np.dot(l2_normalize(res_pos.values), v_safe)) > 0.99
    assert float(res_pos.predicted_valence) > 0.9
    assert bool(res_neg.fired) and float(np.dot(l2_normalize(res_neg.values), v_hazard)) > 0.99
    assert float(res_neg.predicted_valence) < -0.9

    # 2. Live 1-shot overwrite (named + read-time latest supersession) without forgetting unrelated facts
    k_x = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    k_y = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_x1 = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_x2 = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_y = l2_normalize(rng.standard_normal(dim, dtype=np.float32))

    bank.write(k_y, v_y, valence=1.0, pinned=True, key_ids=["old-anchor"])
    bank.write(k_x, v_x1, valence=0.5, key_ids=["mutable-fact"])
    bank.overwrite("mutable-fact", k_x, v_x2, valence=1.0)

    rx = bank.query(k_x)
    ry = bank.query(k_y)
    assert bool(rx.fired) and float(np.dot(l2_normalize(rx.values), v_x2)) > 0.999
    assert bool(ry.fired) and float(np.dot(l2_normalize(ry.values), v_y)) > 0.999

    # 3. 2-hop sequential chain (A -> B -> C) with Voronoi active
    k_a = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    k_b = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    k_c = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    bank.write(np.stack([k_a, k_b]), np.stack([k_b, k_c]), valence=[1.0, 1.0], pinned=[True, True])
    bank.build_voronoi_index()

    r_hop2 = bank.query(k_a, top_k=1, hops=2, use_voronoi=True)
    assert bool(r_hop2.fired)
    assert r_hop2.hop_trace is not None and len(r_hop2.hop_trace) == 2
    assert float(np.dot(l2_normalize(r_hop2.values), k_c)) > 0.999

    # 4. Exact .npz save/load bit-parity
    ckpt = bank.save(tmp_path / "bank.npz")
    reloaded = ZeroSoftmaxBank.load(ckpt)
    r_orig = bank.query(k_x, use_voronoi=True)
    r_rel = reloaded.query(k_x, use_voronoi=True)
    assert float(np.max(np.abs(r_orig.values - r_rel.values))) == 0.0

    # 5. BMR eviction under overflow preserves pinned & high-salience items over low-surprise filler
    tiny = ZeroSoftmaxBank(key_dim=dim, max_slots=16, seed=9)
    k_pin = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_pin = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    k_hi = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_hi = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    tiny.write(k_pin, v_pin, valence=0.0, surprise=0.0, pinned=True, key_ids=["pinned"])
    tiny.write(k_hi, v_hi, valence=-1.0, surprise=2.0, pinned=False, key_ids=["high-salience"])
    # Flood 30 low-salience neutral fillers
    flood_k = l2_normalize(rng.standard_normal((30, dim), dtype=np.float32), axis=-1)
    flood_v = l2_normalize(rng.standard_normal((30, dim), dtype=np.float32), axis=-1)
    tiny.write(flood_k, flood_v, valence=0.0, surprise=0.05)

    assert bool(tiny.query(k_pin, use_voronoi=False).fired)
    assert bool(tiny.query(k_hi, use_voronoi=False).fired)
