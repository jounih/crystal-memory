"""Unit and adversarial tests for RevocableHolographicCartridge."""

from __future__ import annotations

import pytest

from crystal_memory import RevocableHolographicCartridge


def test_rs_polynomial_collision_bound_exhaustive_deg1() -> None:
    """Every pair of distinct degree-1 sources over F_11 collides on <= 1 stripe."""
    cart = RevocableHolographicCartridge(
        prime_q=11,
        degree_d=1,
        max_revocations_t=2,
        min_clean_views=2,
        sub_dim=64,
        total_buckets_per_stripe=44,
    )
    assert cart.n_stripes == 4
    assert cart.max_sources == 121
    trajs = [cart.source_stripe_buckets(s) for s in range(cart.max_sources)]
    for i in range(len(trajs)):
        for j in range(i + 1, len(trajs)):
            hits = sum(1 for a, b in zip(trajs[i], trajs[j]) if a == b)
            assert hits <= 1


def test_rs_polynomial_collision_bound_deg2_sample() -> None:
    """Distinct degree-2 sources over F_17 collide on <= 2 stripes (supports 4,913 sources)."""
    cart = RevocableHolographicCartridge(
        prime_q=17,
        degree_d=2,
        max_revocations_t=2,
        min_clean_views=2,
        sub_dim=64,
        total_buckets_per_stripe=68,
    )
    assert cart.n_stripes == 6
    assert cart.max_sources == 4913
    sample_slots = [0, 1, 17, 18, 289, 290, 513, 1024, 2456, 4912]
    trajs = [cart.source_stripe_buckets(s) for s in sample_slots]
    for i in range(len(trajs)):
        for j in range(i + 1, len(trajs)):
            hits = sum(1 for a, b in zip(trajs[i], trajs[j]) if a == b)
            assert hits <= 2


def test_exact_unlearning_zero_leakage_and_post_poison_survival() -> None:
    """Revoking an early poisoned source gives 0% leakage while retaining 100% of later good sources."""
    triples = []
    for s in range(40):
        src = f"doc_{s:02d}"
        for k in range(5):
            idx = s * 5 + k
            triples.append((src, f"key_{idx}", f"rel_{k % 3}", f"val_{(idx * 17 + 3) % 40}"))

    cart = RevocableHolographicCartridge(
        prime_q=13,
        degree_d=1,
        max_revocations_t=1,
        min_clean_views=2,
        sub_dim=256,
        total_buckets_per_stripe=130,
        score_threshold=0.28,
        margin_threshold=0.06,
    )
    stats = cart.compile_sourced_triples(triples)
    assert stats.n_stripes == 3
    assert stats.registered_sources == 40
    assert stats.revoked_sources == 0

    # Before revocation, doc_02 facts recall cleanly
    pre = cart.query("key_10", "rel_0")
    assert pre.matched and pre.target == f"val_{(10 * 17 + 3) % 40}"

    # Revoke early source doc_02 (shredding its 3 buckets in RAM!)
    rep = cart.revoke_sources(["doc_02"], shred=True)
    assert rep.guarantee_intact
    assert rep.total_revoked == 1
    assert rep.buckets_shredded == 3
    assert rep.min_clean_stripes_surviving >= 2
    assert rep.max_clean_stripes_revoked == 0

    # Every fact from doc_02 must now return silence (0% leakage)
    for src, cue, rel, tgt in triples:
        res = cart.query(cue, rel)
        if src == "doc_02":
            assert not res.matched, f"Leaked revoked fact {cue}/{rel} -> {res.target}"
        else:
            assert res.matched and res.target == tgt, f"Lost surviving fact {src} {cue}/{rel}: {res}"

    # Unseen OOD queries must abstain (0% FAR)
    for j in range(50):
        res = cart.query(f"never_seen_{j}", "rel_0")
        assert not res.matched, f"OOD false alarm on never_seen_{j}: {res}"


def test_simultaneous_two_source_revocation_deg2() -> None:
    """Degree-2 RS striping survives two simultaneous arbitrary revocations with 0% leakage."""
    triples = []
    for s in range(120):
        src = f"agent_{s:03d}"
        for k in range(3):
            idx = s * 3 + k
            triples.append((src, f"c_{idx}", f"r_{k}", f"t_{(idx * 23 + s) % 60}"))

    cart = RevocableHolographicCartridge(
        prime_q=17,
        degree_d=2,
        max_revocations_t=2,
        min_clean_views=2,
        sub_dim=256,
        total_buckets_per_stripe=255,
    )
    cart.compile_sourced_triples(triples)
    rep = cart.revoke_sources(["agent_003", "agent_077"], shred=True)
    assert rep.guarantee_intact
    assert rep.min_clean_stripes_surviving >= 2
    assert rep.max_clean_stripes_revoked == 0

    revoked_items = [x for x in triples if x[0] in ("agent_003", "agent_077")]
    good_items = [x for x in triples if x[0] not in ("agent_003", "agent_077")]

    rev_res = cart.query_batch([(c, r) for _, c, r, _ in revoked_items])
    assert all(not r.matched for r in rev_res)

    good_res = cart.query_batch([(c, r) for _, c, r, _ in good_items])
    hits = sum(1 for r, (_, _, _, t) in zip(good_res, good_items) if r.matched and r.target == t)
    assert hits == len(good_items)


def test_validation_and_unknown_source_errors() -> None:
    with pytest.raises(ValueError, match="prime"):
        RevocableHolographicCartridge(prime_q=12)
    with pytest.raises(ValueError, match="n_stripes"):
        RevocableHolographicCartridge(prime_q=5, degree_d=2, max_revocations_t=3, min_clean_views=2)

    cart = RevocableHolographicCartridge(prime_q=7, degree_d=1, max_revocations_t=1, min_clean_views=2, sub_dim=64)
    cart.compile_sourced_triples([("s0", "a", "r", "x"), ("s1", "b", "r", "y")])
    with pytest.raises(KeyError, match="Unknown source_id"):
        cart.revoke_sources(["nonexistent"])


def test_zero_metadata_lagrange_provenance_and_self_healing_deg2() -> None:
    """Lagrange interpolation recovers exact authoring source_id with 0 metadata bytes and self-heals."""
    triples = []
    for s in range(60):
        src = f"module_{s:03d}.py"
        for k in range(4):
            idx = s * 4 + k
            triples.append((src, f"fn_{idx}", f"returns_{k % 2}", f"type_{(idx * 19 + s) % 50}"))

    # v_min = 3 = degree_d + 1 guarantees exact 3-point Lagrange recovery even after t=2 revocations!
    cart = RevocableHolographicCartridge(
        prime_q=17,
        degree_d=2,
        max_revocations_t=2,
        min_clean_views=3,
        sub_dim=256,
        total_buckets_per_stripe=255,
    )
    assert cart.n_stripes == 7
    cart.compile_sourced_triples(triples)

    # 1. Exact zero-metadata provenance on all stored facts
    prov_all = cart.query_batch_with_provenance(
        [(c, r) for _, c, r, _ in triples],
        require_provenance=True,
    )
    exact_prov = sum(
        1
        for res, (src, _, _, tgt) in zip(prov_all, triples)
        if res.matched and res.target == tgt and res.source_id == src and res.provenance_verified
    )
    assert exact_prov == len(triples), f"Expected 100% provenance, got {exact_prov}/{len(triples)}"

    # 2. Autonomous self-healing: report ONE bad answer without naming the poisoned source!
    bad_src_1, bad_cue_1, bad_rel_1, bad_tgt_1 = triples[7 * 4 + 1]  # module_007.py
    heal1 = cart.report_bad_answer_and_heal(bad_cue_1, bad_rel_1, expected_bad_target=bad_tgt_1, shred=True)
    assert heal1.healed
    assert heal1.identified_source == bad_src_1
    assert heal1.provenance_verified
    assert heal1.revocation is not None and heal1.revocation.guarantee_intact

    # Report a SECOND poisoned source after the first has already been shredded!
    bad_src_2, bad_cue_2, bad_rel_2, bad_tgt_2 = triples[41 * 4 + 2]  # module_041.py
    heal2 = cart.report_bad_answer_and_heal(bad_cue_2, bad_rel_2, expected_bad_target=bad_tgt_2, shred=True)
    assert heal2.healed
    assert heal2.identified_source == bad_src_2
    assert heal2.provenance_verified
    assert heal2.revocation is not None and heal2.revocation.guarantee_intact
    assert heal2.revocation.min_clean_stripes_surviving >= 3

    # 3. Verify 0% leakage for ALL facts from both culprit sources, and 100% recall + provenance on survivors!
    revoked_set = {bad_src_1, bad_src_2}
    post_all = cart.query_batch_with_provenance(
        [(c, r) for _, c, r, _ in triples],
        require_provenance=True,
    )
    for res, (src, _, _, tgt) in zip(post_all, triples):
        if src in revoked_set:
            assert not res.matched, f"Leaked healed culprit {src}: {res}"
        else:
            assert res.matched and res.target == tgt, f"Lost survivor {src}: {res}"
            assert res.source_id == src and res.provenance_verified, f"Lost provenance on survivor {src}: {res}"

    # 4. OOD queries remain 100% silent with require_provenance=True
    ood = cart.query_batch_with_provenance(
        [(f"unknown_fn_{j}", "returns_0") for j in range(60)],
        require_provenance=True,
    )
    assert all(not r.matched for r in ood)
