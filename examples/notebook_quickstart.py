#!/usr/bin/env python3
"""Drop-in ResearchNotebook quickstart: zero-dependency semantic search, multi-hop connect, and persistence."""

from __future__ import annotations

import tempfile
from pathlib import Path

from crystal_memory import ResearchNotebook


def main() -> None:
    nb = ResearchNotebook()
    nb.add(
        "Standard softmax attention forces weights to sum to 1, causing filler-flood dilution at 65,536 slots.",
        title="Softmax Dilution Failure",
        doc_id="note-softmax",
        valence=-1.0,
        pinned=True,
    )
    nb.add(
        "k-WTA lateral inhibition subtracts the runner-up noise ceiling so unrelated queries stay explicitly silent.",
        title="Zero-Softmax Silence",
        doc_id="note-kwta",
        valence=1.0,
    )
    nb.add(
        "Balanced Voronoi clustering partitions 65,536 slots into sqrt(N) buckets for sub-millisecond k-WTA lookup.",
        title="Voronoi Routing Bridge",
        doc_id="note-voronoi",
        valence=1.0,
    )
    nb.add(
        "1-step asynchronous CPU threads overlap balanced Voronoi lookup with main compute for near-zero stall.",
        title="Async Overlap Sidecar",
        doc_id="note-async",
        valence=1.0,
    )

    hits = nb.search("lateral inhibition silence", top_k=2)
    print("Search hits:", [(h.doc_id, round(h.score, 3)) for h in hits])

    silent = nb.search("medieval sourdough baking recipe", top_k=2)
    print("Unrelated query hits (should be silent []):", silent)

    conn = nb.connect("k-WTA lateral inhibition", "asynchronous CPU thread overlap")
    print("Bridge notes:", [(h.doc_id, round(h.score, 3)) for h in conn.bridges])

    with tempfile.TemporaryDirectory() as tmp:
        save_dir = Path(tmp) / "my_notebook"
        nb.save(save_dir)
        reloaded = ResearchNotebook.load(save_dir)
        print("Reloaded stats:", reloaded.stats())
        reloaded.close()
    nb.close()


if __name__ == "__main__":
    main()
