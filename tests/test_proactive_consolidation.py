"""Tests for crystal-memory v0.3.0 Context-Gated Proactive Write-Time Compositional Consolidation."""

from __future__ import annotations

import itertools
import numpy as np
import pytest

import crystal_memory
from crystal_memory import (
    CompositionalQueryResult,
    FactWriteReport,
    ProactiveConsolidationBank,
    ProactiveConsolidationStats,
    bind_unitary,
    compose_relation_ops,
    l2_normalize,
    unbind_unitary,
)


def test_unitary_binding_norm_invertibility_associativity_and_noncommutativity():
    bank = ProactiveConsolidationBank(dim=128, seed=11)
    e_jim = bank.register_entity("Jim")
    op_father = bank.register_relation("father")
    op_mother = bank.register_relation("mother")
    op_mentor = bank.register_relation("mentor")

    # 1. Exact L2 norm preservation and invertibility
    bound = bind_unitary(e_jim, op_father[1], shift=op_father[0])
    assert float(np.linalg.norm(bound)) == pytest.approx(1.0, abs=1e-5)
    recovered = unbind_unitary(bound, op_father[1], shift=op_father[0])
    assert np.allclose(recovered, e_jim, atol=1e-5)

    # 2. Exact associativity: (r1 o r2) o r3 == r1 o (r2 o r3)
    left = compose_relation_ops(compose_relation_ops(op_father, op_mother), op_mentor)
    right = compose_relation_ops(op_father, compose_relation_ops(op_mother, op_mentor))
    assert left[0] == right[0]
    assert np.allclose(left[1], right[1], atol=1e-5)

    # 3. Strict non-commutativity: father o mother != mother o father
    fm = compose_relation_ops(op_father, op_mother)
    mf = compose_relation_ops(op_mother, op_father)
    k_fm = bind_unitary(e_jim, fm[1], shift=fm[0])
    k_mf = bind_unitary(e_jim, mf[1], shift=mf[0])
    assert abs(float(np.dot(k_fm, k_mf))) < 0.35


def test_retroactive_depth_wall_vs_proactive_3hop_and_4hop_breakthrough():
    """Verify 1/2-hop succeed in both modes, while 3/4-hop fail (0%) under bounded
    retroactive-only (max_read_hops=2) and jump to 100% with proactive consolidation."""
    n_chains = 40
    bank_retro = ProactiveConsolidationBank(
        dim=128,
        proactive_enabled=False,
        read_rule="kwta",
        seed=7,
    )
    bank_pro = ProactiveConsolidationBank(
        dim=128,
        proactive_enabled=True,
        gate_threshold=0.5,
        max_proactive_order=2,
        read_rule="kwta",
        seed=7,
    )

    chains = []
    for c in range(n_chains):
        nodes = [f"person_{c}_{lvl}" for lvl in range(5)]
        chains.append(nodes)
        for lvl in range(4):
            bank_retro.write_fact(nodes[lvl], "father", nodes[lvl + 1], utility_score=0.9)
            bank_pro.write_fact(nodes[lvl], "father", nodes[lvl + 1], utility_score=0.9)

    for hop_k in (1, 2, 3, 4):
        rel_chain = ("father",) * hop_k
        retro_hits = 0
        pro_hits = 0
        for nodes in chains:
            res_r = bank_retro.query_retroactive(nodes[0], rel_chain, max_read_hops=2)
            assert isinstance(res_r, CompositionalQueryResult)
            if res_r.found and res_r.answer == nodes[hop_k]:
                retro_hits += 1
            if hop_k > 2:
                assert res_r.depth_exceeded is True
                assert res_r.found is False

            # Also verify combined query() on retro-only bank hits the same depth wall
            res_r_q = bank_retro.query(nodes[0], rel_chain, max_read_hops=2)
            if hop_k > 2:
                assert res_r_q.found is False
                assert res_r_q.depth_exceeded is True

            # Proactive bank under the EXACT same max_read_hops=2 budget
            res_p = bank_pro.query(nodes[0], rel_chain, max_read_hops=2)
            assert res_p.hops_used <= 2
            if res_p.found and res_p.answer == nodes[hop_k]:
                pro_hits += 1
            if hop_k >= 2:
                assert res_p.used_proactive_bridge is True

        if hop_k <= 2:
            assert retro_hits == n_chains
            assert pro_hits == n_chains
        else:
            assert retro_hits == 0, f"Retroactive should hit 0% on {hop_k}-hop with max_read_hops=2"
            assert pro_hits == n_chains, f"Proactive should hit 100% on {hop_k}-hop with max_read_hops=2"

    st_retro = bank_retro.stats()
    st_pro = bank_pro.stats()
    assert isinstance(st_pro, ProactiveConsolidationStats)
    assert st_retro.proactive_writes == 0
    assert st_retro.memory_overhead_ratio == pytest.approx(1.0)
    assert st_pro.base_facts == n_chains * 4
    # Each 4-edge chain yields 3 order-2 bridges: (0->2), (1->3), (2->4)
    assert st_pro.proactive_writes == n_chains * 3
    assert st_pro.memory_overhead_ratio == pytest.approx((n_chains * 7) / (n_chains * 4))


def test_resource_rational_context_gating_zero_bloat_on_distractors():
    """Distractor/low-utility context keeps proactive writes strictly 0 while
    high-utility/hint context activates proactive bridges cleanly."""
    bank = ProactiveConsolidationBank(
        dim=128,
        proactive_enabled=True,
        gate_threshold=0.5,
        max_proactive_order=2,
        read_rule="relu2",
        seed=19,
    )

    # 1. Stream 200 distractor facts (4-hop chains) with low utility (< 0.5)
    distractor_chains = []
    for c in range(50):
        nodes = [f"dist_{c}_{lvl}" for lvl in range(5)]
        distractor_chains.append(nodes)
        for lvl in range(4):
            rep = bank.write_fact(nodes[lvl], "caused", nodes[lvl + 1], utility_score=0.1)
            assert isinstance(rep, FactWriteReport)
            assert rep.gated_skipped is True
            assert rep.proactive_triggered is False
            assert rep.proactive_writes == 0

    st_after_dist = bank.stats()
    assert st_after_dist.proactive_writes == 0
    assert st_after_dist.gated_skips == 200
    assert st_after_dist.memory_overhead_ratio == pytest.approx(1.0)

    # Distractor 1-hop & 2-hop still work retroactively; 3-hop & 4-hop stay silent
    for nodes in distractor_chains[:10]:
        r1 = bank.query(nodes[0], ("caused",), max_read_hops=2)
        r2 = bank.query(nodes[0], ("caused", "caused"), max_read_hops=2)
        r3 = bank.query(nodes[0], ("caused", "caused", "caused"), max_read_hops=2)
        assert r1.found and r1.answer == nodes[1]
        assert r2.found and r2.answer == nodes[2] and not r2.used_proactive_bridge
        assert not r3.found and r3.answer is None

    # 2. Now stream 10 high-utility hint chains (utility_score = 0.9 >= 0.5)
    hint_chains = []
    for c in range(10):
        nodes = [f"hint_{c}_{lvl}" for lvl in range(5)]
        hint_chains.append(nodes)
        for lvl in range(4):
            rep = bank.write_fact(nodes[lvl], "father", nodes[lvl + 1], utility_score=0.9)
            assert rep.gated_skipped is False
            assert rep.proactive_triggered is True

    st_final = bank.stats()
    assert st_final.base_facts == 240
    # Strictly 30 bridges (only from the 10 hint chains, ZERO from the 50 distractor chains!)
    assert st_final.proactive_writes == 30
    assert st_final.gated_skips == 200

    # Hint chains succeed 100% on 1..4 hops; distractor 3/4-hop still stay strictly silent (0% FAR)
    for nodes in hint_chains:
        for k in (1, 2, 3, 4):
            res = bank.query(nodes[0], ("father",) * k, max_read_hops=2)
            assert res.found and res.answer == nodes[k]
    for nodes in distractor_chains[:10]:
        res3 = bank.query(nodes[0], ("caused",) * 3, max_read_hops=2)
        res4 = bank.query(nodes[0], ("caused",) * 4, max_read_hops=2)
        assert not res3.found and res3.answer is None
        assert not res4.found and res4.answer is None
        # Retroactive 2-hop still falls back cleanly even though bridges exist elsewhere in bank
        res2 = bank.query(nodes[0], ("caused",) * 2, max_read_hops=2)
        assert res2.found and res2.answer == nodes[2] and res2.hops_used == 2


def test_out_of_order_premise_arrival_all_permutations():
    """Bidirectional write-time consolidation yields identical bridges and 100% 3-hop & 4-hop
    recall under EVERY permutation of premise arrival order."""
    premises = [
        ("Jim", "father", "Tom"),
        ("Tom", "father", "Steve"),
        ("Steve", "father", "Paul"),
        ("Paul", "father", "Ray"),
    ]
    # Test all 4! = 24 arrival permutations for max_proactive_order=2
    for perm in itertools.permutations(premises):
        bank = ProactiveConsolidationBank(
            dim=128,
            proactive_enabled=True,
            gate_threshold=0.5,
            max_proactive_order=2,
            seed=23,
        )
        for s, r, o in perm:
            bank.write_fact(s, r, o, utility_score=1.0)

        assert bank.has_fact("Jim", ("father", "father"))
        assert bank.has_fact("Tom", ("father", "father"))
        assert bank.has_fact("Steve", ("father", "father"))
        assert bank.stats().proactive_writes == 3

        r3 = bank.query("Jim", ("father", "father", "father"), max_read_hops=2)
        r4 = bank.query("Jim", ("father", "father", "father", "father"), max_read_hops=2)
        assert r3.found and r3.answer == "Paul" and r3.hops_used == 2
        assert r4.found and r4.answer == "Ray" and r4.hops_used == 2

        # Retroactive on the exact same bank still hits the depth wall at 3 & 4 hops
        retro3 = bank.query_retroactive("Jim", ("father", "father", "father"), max_read_hops=2)
        assert not retro3.found and retro3.depth_exceeded is True


def test_recursive_order3_consolidation_and_mixed_noncommutative_relations():
    """Verify max_proactive_order=3 builds 3rd-order shortcuts out-of-order and
    distinguishes non-commutative relation orders (father o mother vs mother o father)."""
    bank = ProactiveConsolidationBank(
        dim=128,
        proactive_enabled=True,
        gate_threshold=0.5,
        max_proactive_order=3,
        seed=31,
    )

    # Middle-out scrambled arrival for a 5-hop mixed kinship chain:
    # A --father--> B --mother--> C --father--> D --mother--> E --father--> F
    # Plus distinct branch: A --mother--> X --father--> Y (tests non-commutativity!)
    scrambled = [
        ("C", "father", "D"),
        ("A", "father", "B"),
        ("D", "mother", "E"),
        ("E", "father", "F"),
        ("B", "mother", "C"),  # middle link arrives LAST to connect left and right!
        ("A", "mother", "X"),
        ("X", "father", "Y"),
    ]
    for s, r, o in scrambled:
        bank.write_fact(s, r, o, utility_score=0.95)

    # 3-hop resolves in 1 single read hop thanks to order-3 bridge!
    r3 = bank.query("A", ("father", "mother", "father"), max_read_hops=2)
    assert r3.found and r3.answer == "D" and r3.hops_used == 1

    # 5-hop resolves in 2 read hops (order-3 + order-2)!
    r5 = bank.query("A", ("father", "mother", "father", "mother", "father"), max_read_hops=2)
    assert r5.found and r5.answer == "F" and r5.hops_used == 2

    # Non-commutative distinction: (father, mother) -> C vs (mother, father) -> Y
    r_fm = bank.query("A", ("father", "mother"), max_read_hops=2)
    r_mf = bank.query("A", ("mother", "father"), max_read_hops=2)
    assert r_fm.found and r_fm.answer == "C"
    assert r_mf.found and r_mf.answer == "Y"


def test_batch_ingestion_and_voronoi_routing_silence():
    """Verify vectorized batch ingestion of 1,000+ distractor facts + Voronoi index
    maintains 100% accuracy on target 4-hop chains and 0% false alarms on unseen queries."""
    bank = ProactiveConsolidationBank(
        dim=128,
        max_slots=8192,
        max_entities=4096,
        proactive_enabled=True,
        gate_threshold=0.5,
        max_proactive_order=2,
        voronoi_min_slots=256,
        seed=41,
    )

    distractors = [(f"bg_{i}", "linked", f"bg_{i + 1}") for i in range(1000)]
    reps = bank.write_facts_batch(distractors, utility_score=0.05)
    assert len(reps) == 1000
    assert bank.stats().proactive_writes == 0
    assert bank.stats().gated_skips == 1000

    # Add target 4-hop chain in high-utility context
    for a, b in [("E0", "E1"), ("E1", "E2"), ("E2", "E3"), ("E3", "E4")]:
        bank.write_fact(a, "parent", b, utility_score=0.9)

    bank.build_index()
    assert bank.bank.router is not None

    for k, target in [(1, "E1"), (2, "E2"), (3, "E3"), (4, "E4")]:
        res = bank.query("E0", ("parent",) * k, max_read_hops=2)
        assert res.found and res.answer == target

    # Negative control: nonexistent queries remain strictly silent (0% FAR)
    assert not bank.query("E0", ("linked", "linked", "linked"), max_read_hops=2).found
    assert not bank.query("bg_10", ("parent",), max_read_hops=2).found
    assert not bank.query("unknown_entity", ("parent",), max_read_hops=2).found
    assert crystal_memory.__version__ == "0.5.0"
