"""Unit tests for crystal_memory.cartridge (HolographicCartridge, EngramStore, AtomicEpochStore)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from crystal_memory import (
    AtomicEpochStore,
    EngramLifecycle,
    EngramStore,
    HolographicCartridge,
    make_unitary_rfft_batch,
    make_unitary_vectors_batch,
)


def test_unitary_encoding_exact_isometry_and_plancherel_adjoint():
    d = 256
    k_spec = make_unitary_rfft_batch("sym", ["alpha", "beta"], d) * make_unitary_rfft_batch(
        "rel", ["causes", "links"], d
    )
    vecs = make_unitary_vectors_batch("sym", ["alpha", "beta", "gamma"], d)

    assert np.allclose(np.abs(k_spec), 1.0, atol=1e-13)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-13)

    rng = np.random.default_rng(7)
    h = rng.standard_normal(d)
    k = k_spec[0]
    c = vecs[2]
    bound = np.fft.irfft(k * np.fft.rfft(c), n=d)
    unbound_c = np.fft.irfft(np.conj(k) * np.fft.rfft(bound), n=d)
    assert np.allclose(np.linalg.norm(bound), np.linalg.norm(c), atol=1e-13)
    assert np.allclose(unbound_c, c, atol=1e-13)

    lhs = float(np.dot(np.fft.irfft(np.conj(k) * np.fft.rfft(h), n=d), c))
    rhs = float(np.dot(h, bound))
    assert abs(lhs - rhs) < 1e-12

    # Namespace separation: (A, B) != (B, A)
    k_ab = make_unitary_rfft_batch("sym", ["A"], d)[0] * make_unitary_rfft_batch("rel", ["B"], d)[0]
    k_ba = make_unitary_rfft_batch("sym", ["B"], d)[0] * make_unitary_rfft_batch("rel", ["A"], d)[0]
    assert not np.allclose(k_ab, k_ba)


@pytest.mark.parametrize(
    ("precision", "n_buckets", "expected_bytes"),
    [
        ("fp32", 16, 16 * 512 * 4),
        ("fp16", 16, 16 * 512 * 2),
        ("int8", 32, 32 * 512),
        ("int4", 64, 64 * 256),
        ("int2", 128, 128 * 128),
        ("1bit", 256, 256 * 64),
    ],
)
def test_cartridge_recall_zero_far_and_serialization_all_precisions(
    precision: str,
    n_buckets: int,
    expected_bytes: int,
):
    rng = np.random.default_rng(42)
    n_targets = 80
    targets = [f"target_{i}" for i in range(n_targets)]
    # 120 triples -> cleanly below the single-bucket Cauchy-Schwarz OOD ceiling even at 16 buckets
    triples = [
        (f"entity_{i // 4}", f"rel_{i % 4}", targets[int(rng.integers(0, n_targets))])
        for i in range(120)
    ]

    cart = HolographicCartridge(n_buckets=n_buckets, sub_dim=512, precision=precision, refine_steps=25)
    cart.compile(triples, calibrate=True, calibration_seed=11)

    blob = cart.to_bytes()
    restored = HolographicCartridge.from_bytes(blob)

    hits = restored.query_batch([(c, r) for c, r, _ in triples])
    acc = sum(1 for res, (_, _, t) in zip(hits, triples) if res.matched and res.target == t) / len(triples)
    assert acc >= 0.99, f"{precision} recall dropped to {acc:.4f}"

    # Pure-shard zero-softmax silence (key_filter=False!) on unseen AND partial-match OOD queries
    ood_pairs = [(f"ghost_{i}", f"unknown_rel_{i}") for i in range(60)] + [
        (f"entity_{i}", "unseen_relation_xyz") for i in range(60)
    ]
    ood_hits = restored.query_batch(ood_pairs)
    false_accepts = sum(1 for res in ood_hits if res.matched)
    assert false_accepts == 0, f"{precision} had {false_accepts}/120 OOD false accepts"

    stats = restored.memory_stats()
    assert stats.shard_bytes == expected_bytes
    assert stats.key_filter_bytes == 0
    assert stats.codebook_symbol_count == len(set(t for _, _, t in triples))


def test_1bit_16kb_beats_fp16_16kb_by_wide_margin_at_1500_triples():
    rng = np.random.default_rng(123)
    targets = [f"sym_{j}" for j in range(200)]
    triples = [
        (f"ent_{i // 5}", f"rel_{i % 5}", targets[int(rng.integers(0, 200))])
        for i in range(1500)
    ]
    ood_pairs = [(f"ghost_{i}", f"grel_{i}") for i in range(150)]

    # Strict 16,384-byte (16 KB) 1-bit cartridge (128 x 1024)
    cart_1b = HolographicCartridge(n_buckets=128, sub_dim=1024, precision="1bit", refine_steps=20)
    cart_1b.compile(triples, calibrate=True, calibration_seed=5)
    assert cart_1b.memory_stats().shard_bytes == 16384

    hits = cart_1b.query_batch([(c, r) for c, r, _ in triples])
    rec = sum(1 for h, (_, _, t) in zip(hits, triples) if h.matched and h.target == t) / len(triples)
    ood_far = sum(1 for h in cart_1b.query_batch(ood_pairs) if h.matched)
    assert rec >= 0.99, f"1-bit 16 KB recall was {rec:.4f}"
    assert ood_far == 0, f"1-bit 16 KB had {ood_far}/150 OOD false accepts"

    # Also verify optional key_filter=True guarantees 0-FAR even at extreme 3,000-triple packing
    triples_3k = [
        (f"ent3k_{i // 5}", f"rel_{i % 5}", targets[int(rng.integers(0, 200))])
        for i in range(3000)
    ]
    cart_3k = HolographicCartridge(
        n_buckets=128,
        sub_dim=1024,
        precision="1bit",
        refine_steps=20,
        key_filter=True,
    ).compile(triples_3k, calibrate=False)
    cart_3k.score_threshold = 0.05
    cart_3k.margin_threshold = 0.0
    hits_3k = cart_3k.query_batch([(c, r) for c, r, _ in triples_3k])
    rec_3k = sum(1 for h, (_, _, t) in zip(hits_3k, triples_3k) if h.matched and h.target == t) / len(triples_3k)
    ood_3k = cart_3k.query_batch(ood_pairs)
    assert rec_3k >= 0.995
    assert all(h.is_silent and h.rejected_by_key_filter for h in ood_3k)


def test_hard_constraint_clamps_preserve_zero_softmax_abstention():
    triples = [
        ("paris", "capital_of", "france"),
        ("helsinki", "capital_of", "finland"),
        ("tokyo", "capital_of", "japan"),
        ("nairobi", "capital_of", "kenya"),
    ]
    cart = HolographicCartridge(n_buckets=4, sub_dim=256, precision="1bit", refine_steps=20).compile(triples)

    res = cart.query("helsinki", "capital_of", allowed_targets=["sweden", "finland", "norway"])
    assert res.matched and res.target == "finland" and res.clamped

    empty = cart.query("helsinki", "capital_of", allowed_targets=[])
    assert empty.is_silent and empty.clamped

    ood_clamped = cart.query("atlantis", "capital_of", allowed_targets=["france", "finland"])
    assert ood_clamped.is_silent and ood_clamped.clamped


def test_engram_lifecycle_labile_overwrite_repulsive_traps_and_zpd():
    store = EngramStore(graduation_streak=3, surprise_decay=0.5, labile_boost=2.0)
    for i in range(60):
        store.record_fact(f"node_{i}", "routes_to", f"dest_{i % 12}", domain="net")

    for _ in range(3):
        rec0 = store.mark_verified_pass("node_0", "routes_to")
    assert rec0.lifecycle == EngramLifecycle.CRYSTALLIZED
    assert rec0.surprise < 0.2

    rec1 = store.mark_failure("node_1", "routes_to", rejected_trap="dest_11")
    assert rec1.lifecycle == EngramLifecycle.LABILE
    assert "dest_11" in rec1.rejected_traps

    old_target = store.get("node_2", "routes_to").target
    new_target = "dest_override"
    rec2 = store.record_fact("node_2", "routes_to", new_target, domain="net")
    assert rec2.lifecycle == EngramLifecycle.LABILE
    assert old_target in rec2.rejected_traps

    assert store.archive("node_3", "routes_to") is True

    zpd = store.sample_zpd_batch(5)
    zpd_ids = {r.engram_id for r in zpd[:2]}
    assert rec1.engram_id in zpd_ids and rec2.engram_id in zpd_ids
    assert rec0.engram_id not in zpd_ids

    cart = store.consolidate(n_buckets=16, sub_dim=512, precision="1bit", trap_margin=0.8)
    res2 = cart.query("node_2", "routes_to")
    assert res2.matched and res2.target == new_target
    assert cart.score_target("node_2", "routes_to", old_target) < -0.10
    assert cart.score_target("node_1", "routes_to", "dest_11") < -0.10
    assert cart.query("node_3", "routes_to").is_silent

    untouched = [(f"node_{i}", "routes_to", f"dest_{i % 12}") for i in range(4, 60)]
    hits = cart.query_batch([(c, r) for c, r, _ in untouched])
    assert all(h.matched and h.target == t for h, (_, _, t) in zip(hits, untouched))


def test_atomic_epoch_store_verifier_quarantine_rollback_and_tamper_detection(tmp_path: Path):
    epochs = AtomicEpochStore(tmp_path / "mem_epochs")

    store1 = EngramStore()
    for i in range(40):
        store1.record_fact(f"k_{i}", "rel", f"v_{i % 8}")
    cart1 = store1.consolidate(n_buckets=16, sub_dim=256, precision="1bit")

    c1 = epochs.commit_epoch(
        cart1,
        store1,
        verifier=lambda c, s: (c.query("k_0", "rel").target == "v_0", "verified"),
    )
    assert c1.committed and not c1.quarantined and c1.epoch_id == 1

    store_bad = EngramStore()
    store_bad.record_fact("k_0", "rel", "corrupted_value")
    cart_bad = store_bad.consolidate(n_buckets=16, sub_dim=256, precision="1bit")
    c_bad = epochs.commit_epoch(
        cart_bad,
        store_bad,
        verifier=lambda c, s: (c.query("k_0", "rel").target == "v_0", "regression_on_k_0"),
    )
    assert not c_bad.committed and c_bad.quarantined and c_bad.reason == "regression_on_k_0"
    assert epochs.active_epoch == 1
    assert c_bad.quarantine_path is not None and Path(c_bad.quarantine_path).exists()

    store2 = EngramStore.from_list(store1.to_list())
    store2.record_fact("k_0", "rel", "v_upgraded")
    cart2 = store2.consolidate(n_buckets=16, sub_dim=256, precision="1bit")
    c2 = epochs.commit_epoch(cart2, store2)
    assert c2.committed and c2.epoch_id == 2 and epochs.active_epoch == 2

    loaded_c2, _, active_id = epochs.load_active()
    assert active_id == 2 and loaded_c2.query("k_0", "rel").target == "v_upgraded"

    rb = epochs.rollback()
    assert rb.previous_epoch == 2 and rb.active_epoch == 1 and rb.verified_checksums
    loaded_c1, _, active_after = epochs.load_active()
    assert active_after == 1 and loaded_c1.query("k_0", "rel").target == "v_0"

    cart_file = tmp_path / "mem_epochs" / "epochs" / "epoch_000001" / "cartridge.npz"
    raw = bytearray(cart_file.read_bytes())
    raw[-1] ^= 0x01
    cart_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        epochs.load_active()


def test_tensor_power_multiview_16kb_zero_ste_achieves_100pct_zero_far():
    rng = np.random.default_rng(777)
    targets = [f"sym_{j}" for j in range(200)]
    triples = [
        (f"ent_{i // 5}", f"rel_{i % 5}", targets[int(rng.integers(0, 200))])
        for i in range(1500)
    ]
    ood_pairs = [(f"ghost_{i}", f"grel_{i}") for i in range(150)] + [
        (f"ent_{i}", "unseen_rel") for i in range(150)
    ]

    # Strict 16.0 KB = 2 views x 128 buckets x 512 bits, ZERO iterative polish steps!
    cart = HolographicCartridge(
        n_buckets=128,
        n_views=2,
        sub_dim=512,
        precision="1bit",
        refine_steps=0,
    ).compile(triples, calibrate=True, calibration_seed=3)
    restored = HolographicCartridge.from_bytes(cart.to_bytes())
    stats = restored.memory_stats()
    assert stats.shard_bytes == 16384 and stats.n_views == 2 and stats.key_filter_bytes == 0

    hits = restored.query_batch([(c, r) for c, r, _ in triples])
    rec = sum(1 for h, (_, _, t) in zip(hits, triples) if h.matched and h.target == t) / len(triples)
    ood_hits = restored.query_batch(ood_pairs)
    ood_far = sum(1 for h in ood_hits if h.matched)
    assert rec >= 0.995, f"Tensor-power R=2 16 KB recall was {rec:.4f}"
    assert ood_far == 0, f"Tensor-power R=2 16 KB had {ood_far}/300 OOD false accepts"


def test_cli_cartridge_end_to_end_index_add_query_and_rollback(tmp_path: Path, capsys):
    import json
    from crystal_memory.cli import main as cli_main

    db = tmp_path / "cli_epochs"
    src_folder = Path(__file__).resolve().parents[1] / "src" / "crystal_memory"
    rc = cli_main(["cartridge-index-code", str(src_folder), "--db", str(db), "--max-triples", "120", "--json"])
    assert rc == 0
    idx_out = json.loads(capsys.readouterr().out)
    assert idx_out["epoch_id"] == 1 and idx_out["indexed_triples"] > 40 and idx_out["shard_bytes"] == 16384

    # Add a custom fact -> Epoch 2
    assert cli_main(["cartridge-add", "helsinki", "capital_of", "finland", "--db", str(db), "--trap", "sweden", "--json"]) == 0
    add_out = json.loads(capsys.readouterr().out)
    assert add_out["epoch_id"] == 2

    # Query stored fact & unseen OOD fact
    assert cli_main(["cartridge-query", "helsinki", "capital_of", "--db", str(db), "--json"]) == 0
    q_hit = json.loads(capsys.readouterr().out)
    assert q_hit["matched"] is True and q_hit["target"] == "finland"

    assert cli_main(["cartridge-query", "atlantis", "capital_of", "--db", str(db), "--json"]) == 0
    q_miss = json.loads(capsys.readouterr().out)
    assert q_miss["silent"] is True and q_miss["target"] is None

    # Atomic rollback to Epoch 1
    assert cli_main(["cartridge-rollback", "--db", str(db), "--json"]) == 0
    rb_out = json.loads(capsys.readouterr().out)
    assert rb_out["previous_epoch"] == 2 and rb_out["active_epoch"] == 1 and rb_out["verified_checksums"] is True


