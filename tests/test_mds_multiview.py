"""Tests for crystal_memory.mds_multiview (SimplexMDSMultiViewBank)."""

from __future__ import annotations

import numpy as np

from crystal_memory import (
    MDSRecallResult,
    SimplexMDSMultiViewBank,
    encode_mds_pair_views,
)


def test_simplex_mds_bank_poison_immunity_and_zero_far() -> None:
    rng = np.random.default_rng(1692)
    dim = 64
    n_items = 64
    xs = rng.standard_normal((n_items, dim))
    ys = rng.standard_normal((n_items, dim))
    vals = np.arange(n_items, dtype=np.float64)[:, None]

    bank = SimplexMDSMultiViewBank(dim=dim, n_views=4, drop_worst=1)
    for i in range(n_items):
        bank.add_pair(xs[i], ys[i], vals[i], item_id=f"pair_{i}")
    assert len(bank) == n_items

    thr = bank.calibrate_silence_threshold(n_probes=256, safety_margin=2.0, seed=11)
    assert 0.0 < thr < 0.25

    # 1. Clean retrieval: 64/64 exact
    for i in range(n_items):
        res = bank.query_pair(xs[i], ys[i])
        assert isinstance(res, MDSRecallResult)
        assert res.matched and res.item_id == f"pair_{i}"
        assert res.score > 0.999 and res.margin > 0.8

    # 2. Single-view adversarial poisoning: replace ANY 1 of the 4 views with a DIFFERENT stored item's exact view!
    #    - Trimmed MDS bank (drop_worst=1): 100% recovery (256/256)!
    #    - Untrimmed product (drop_worst=0): crashes because the poisoned view drops near 0!
    trimmed_hits = 0
    untrimmed_hits = 0
    total_poison = 0
    for i in range(n_items):
        views = encode_mds_pair_views(xs[i], ys[i])
        other = encode_mds_pair_views(xs[(i + 1) % n_items], ys[(i + 1) % n_items])
        for bad_v in range(4):
            total_poison += 1
            poisoned = views.copy()
            poisoned[bad_v] = other[bad_v]
            r_trim = bank.query(poisoned, drop_worst=1)
            r_untrim = bank.query(poisoned, drop_worst=0)
            if r_trim.matched and r_trim.item_id == f"pair_{i}":
                trimmed_hits += 1
            if r_untrim.matched and r_untrim.item_id == f"pair_{i}":
                untrimmed_hits += 1
    assert trimmed_hits == total_poison  # 256/256 = 100%!
    assert untrimmed_hits < total_poison // 2  # untrimmed collapses under adversarial single-view poison

    # 3. Zero-softmax unstored silence: 0/200 false accepts on random unstored queries AND 0/64 on mismatched pairs (x_i, y_{i+1})!
    random_far = 0
    for _ in range(200):
        q_rand = rng.standard_normal((4, dim))
        if bank.query(q_rand).matched:
            random_far += 1
    assert random_far == 0

    mismatch_far = 0
    for i in range(n_items):
        # Mismatched pair shares view 0 with item i and view 1 with item (i+1), but NEITHER matches views 2 & 3!
        if bank.query_pair(xs[i], ys[(i + 1) % n_items]).matched:
            mismatch_far += 1
    assert mismatch_far == 0
