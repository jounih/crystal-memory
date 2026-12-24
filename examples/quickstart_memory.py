#!/usr/bin/env python3
"""Quickstart demonstration of ZeroSoftmaxBank, 1-shot overwrite, signed valence, and AsyncMemorySidecar."""

from __future__ import annotations

import numpy as np

from crystal_memory import AsyncMemorySidecar, ZeroSoftmaxBank, l2_normalize


def main() -> None:
    rng = np.random.default_rng(0)
    dim = 128

    bank = ZeroSoftmaxBank(key_dim=dim, max_slots=4096, read_rule="kwta", tau=0.55, margin=0.08, seed=0)

    # 1. Store 2,000 distractor vectors + 1 target fact + 1 two-hop chain (A -> B -> C)
    distractors_k = l2_normalize(rng.standard_normal((2000, dim), dtype=np.float32), axis=-1)
    distractors_v = l2_normalize(rng.standard_normal((2000, dim), dtype=np.float32), axis=-1)
    bank.write(distractors_k, distractors_v)

    k_fact = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_old = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    v_new = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    bank.write(k_fact, v_old, valence=1.0, key_ids=["policy-alpha"])

    # Live 1-shot overwrite with zero catastrophic forgetting
    bank.overwrite("policy-alpha", k_fact, v_new, valence=1.0)

    # Two-hop associative chain: A -> B -> C
    k_a = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    k_b = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    k_c = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    bank.write(np.stack([k_a, k_b]), np.stack([k_b, k_c]), valence=[0.5, 1.0])
    bank.build_voronoi_index()

    # Exact updated fact recall
    res_fact = bank.query(k_fact)
    cos_new = float(np.dot(l2_normalize(res_fact.values), v_new))
    print(f"1-Shot Overwrite Recall: fired={bool(res_fact.fired)}, cos(v_new)={cos_new:.4f}")

    # Negative-control silence (zero false alarms!)
    q_unrelated = l2_normalize(rng.standard_normal(dim, dtype=np.float32))
    res_neg = bank.query(q_unrelated)
    print(f"Unrelated Query Silence: fired={bool(res_neg.fired)}, drift={float(np.linalg.norm(res_neg.values)):.6f}")

    # 2-hop associative recall: A -> B -> C
    res_hop2 = bank.query(k_a, top_k=1, hops=2)
    cos_c = float(np.dot(l2_normalize(res_hop2.values), k_c))
    print(f"2-Hop Associative Chain: fired={bool(res_hop2.fired)}, cos(C)={cos_c:.4f}")

    # 1-step Async sidecar overlap check
    queries = np.stack([k_fact, k_a, q_unrelated, k_b] * 5, axis=0)
    with AsyncMemorySidecar(bank) as sidecar:
        stats = sidecar.benchmark_overlap(queries, compute_ms=1.5, warmup=4)
    print(
        f"Async 1-Step Sidecar: sync={stats.sync_median_ms:.2f} ms -> async={stats.async_median_ms:.2f} ms "
        f"(hidden={stats.hidden_pct:.1f}%, parity_diff={stats.max_parity_diff:.1e})"
    )


if __name__ == "__main__":
    main()
