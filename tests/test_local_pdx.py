"""Unit tests for DuckIR-style LocalPDXIndex in crystal-memory."""

from __future__ import annotations

import numpy as np

from crystal_memory import LocalPDXIndex
from crystal_memory.read_rules import l2_normalize


def test_local_pdx_shards_drift_and_zone_skip() -> None:
    rng = np.random.default_rng(77)
    idx = LocalPDXIndex(dim=64, n_clusters_per_shard=8, prefix_dims=16, seed=7)

    all_v = []
    for s in range(4):
        center = rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32)
        v = l2_normalize(center + rng.normal(0.0, 0.25, size=(256, 64)).astype(np.float32), axis=-1)
        all_v.append(v)
        idx.append_shard(v, metadata={"topic": [f"t{s}"] * 256}, n_iters=5)

    all_mat = np.concatenate(all_v, axis=0)
    q = l2_normalize(all_v[3][10] + rng.normal(0.0, 0.05, size=(64,)).astype(np.float32), axis=-1)

    # Unfiltered recall vs exact
    sims = all_mat @ q
    gt = set(np.argpartition(sims, -5)[-5:].tolist())
    ids, scores, st = idx.search(q, top_k=5, n_probe=4, use_pdx_early_exit=True)
    assert len(set(ids.tolist()) & gt) >= 4
    assert np.all(np.diff(scores) <= 1e-6)
    assert st.shards_scanned == 4
    assert st.dims_fraction_scanned < 1.0

    # Metadata equality filter skips 3/4 shards in O(1) via zone map
    f_ids, _, f_st = idx.search(q, top_k=5, n_probe=4, eq_filter={"topic": "t3"})
    assert f_st.shards_scanned == 1
    assert np.all((f_ids >= 3 * 256) & (f_ids < 4 * 256))
