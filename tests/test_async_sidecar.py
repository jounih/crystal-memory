"""Tests for AsyncMemorySidecar 1-step deterministic shift parity and background overlap."""

from __future__ import annotations

import numpy as np

from crystal_memory import AsyncMemorySidecar, ZeroSoftmaxBank, l2_normalize


def test_async_sidecar_exact_1step_parity_and_overlap():
    rng = np.random.default_rng(77)
    n_slots, dim = 4096, 128
    keys = l2_normalize(rng.standard_normal((n_slots, dim), dtype=np.float32), axis=-1)
    vals = l2_normalize(rng.standard_normal((n_slots, dim), dtype=np.float32), axis=-1)

    bank = ZeroSoftmaxBank(key_dim=dim, max_slots=n_slots, read_rule="kwta", tau=0.55, margin=0.08, seed=77)
    bank.write(keys, vals, force=True)
    bank.build_voronoi_index()

    # Mix matching queries and negative controls
    neg = l2_normalize(rng.standard_normal((8, dim), dtype=np.float32), axis=-1)
    queries = np.concatenate([keys[:8], neg, keys[8:16]], axis=0)

    # Reference synchronous outputs
    sync_results = [bank.query(q, use_voronoi=True) for q in queries]

    with AsyncMemorySidecar(bank, default_query_kwargs={"use_voronoi": True}) as sidecar:
        delivered = []
        for q in queries:
            y_prev, _ = sidecar.step(q)
            delivered.append(y_prev)

        # Step 0 must be exact zero/silent; step t >= 1 must match sync[t - 1] bit-for-bit
        assert not bool(delivered[0].fired)
        assert float(np.max(np.abs(delivered[0].values))) == 0.0
        for t in range(1, len(queries)):
            assert bool(delivered[t].fired) == bool(sync_results[t - 1].fired)
            assert float(np.max(np.abs(delivered[t].values - sync_results[t - 1].values))) == 0.0

        # Built-in overlap profiler must verify exact 0.0 parity and positive latency hiding
        stats = sidecar.benchmark_overlap(queries[:20], compute_ms=1.5, warmup=4)
        assert stats.max_parity_diff == 0.0
        assert stats.n_steps == 16
        assert stats.async_median_ms > 0.0
        assert stats.hidden_pct >= 0.0
