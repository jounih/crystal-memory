#!/usr/bin/env python3
"""Quickstart: 16.0 KB 1-bit Tensor-Power HolographicCartridge + EngramStore + AtomicEpochStore."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from crystal_memory import AtomicEpochStore, EngramStore


def main() -> None:
    rng = np.random.default_rng(7)
    store = EngramStore(graduation_streak=3)
    targets = [f"service_{j}" for j in range(120)]
    for i in range(600):
        store.record_fact(f"host_{i // 4}", f"route_{i % 4}", targets[int(rng.integers(0, len(targets)))])

    # Live O(1) overwrite automatically marks the record LABILE and logs the stale answer as a repulsive trap
    old_val = store.get("host_0", "route_0").target
    store.record_fact("host_0", "route_0", "service_primary")

    # Compile into a strict 16.0 KB 2-view Tensor-Power 1-bit cartridge (0 iterative polish steps!)
    cart = store.consolidate(n_buckets=128, n_views=2, sub_dim=512, precision="1bit", refine_steps=0)
    stats = cart.memory_stats()

    hit = cart.query("host_0", "route_0")
    miss = cart.query("unknown_host", "route_0")
    stale_cos = cart.score_target("host_0", "route_0", old_val)

    with tempfile.TemporaryDirectory() as td:
        epochs = AtomicEpochStore(Path(td) / "epochs")
        c1 = epochs.commit_epoch(cart, store, verifier=lambda c, s: (c.query("host_0", "route_0").target == "service_primary", "ok"))
        store.record_fact("host_0", "route_0", "service_canary")
        cart2 = store.consolidate(n_buckets=128, n_views=2, sub_dim=512, precision="1bit", refine_steps=0)
        c2 = epochs.commit_epoch(cart2, store)
        rb = epochs.rollback()

    print(f"Cartridge shard: {stats.shard_bytes} bytes ({stats.n_views} views, {stats.precision}, {cart.compile_time_s*1e3:.1f}ms)")
    print(f"Overwrite hit: {hit.target} (score={hit.score:.3f}) | stale_cos={stale_cos:+.3f} | OOD silent={miss.is_silent}")
    print(f"Atomic epochs: E{c1.epoch_id} -> E{c2.epoch_id} -> rollback E{rb.active_epoch} in {rb.rollback_ms:.2f}ms")


if __name__ == "__main__":
    main()
