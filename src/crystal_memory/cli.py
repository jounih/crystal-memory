"""Command-line interface for ``crystal-memory``."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .async_sidecar import AsyncMemorySidecar
from .bank import ZeroSoftmaxBank
from .cartridge import AtomicEpochStore, EngramStore, HolographicCartridge
from .notebook import ResearchNotebook
from .read_rules import l2_normalize


def run_distractor_benchmark(
    *,
    n_slots: int = 65536,
    dim: int = 128,
    n_queries: int = 64,
    n_negatives: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run the 65,536-distractor Softmax vs Zero-Softmax benchmark and async overlap profile."""
    rng = np.random.default_rng(seed)
    n_slots = max(128, int(n_slots))

    # Realistic anisotropic distractor flood (80% isotropic + 20% near-miss + shared background drift)
    bg_dir = l2_normalize(rng.standard_normal((1, dim), dtype=np.float32), axis=-1)
    bg_val = l2_normalize(rng.standard_normal((1, dim), dtype=np.float32), axis=-1)

    keys = l2_normalize(rng.standard_normal((n_slots, dim), dtype=np.float32), axis=-1)
    vals = l2_normalize(rng.standard_normal((n_slots, dim), dtype=np.float32) + 0.28 * bg_val, axis=-1)

    # Plant verifiable needle facts + 2-hop chain facts
    n_needles = min(n_queries, max(16, n_slots // 64))
    needle_keys = l2_normalize(rng.standard_normal((n_needles, dim), dtype=np.float32), axis=-1)
    needle_vals = l2_normalize(rng.standard_normal((n_needles, dim), dtype=np.float32), axis=-1)
    keys[:n_needles] = needle_keys
    vals[:n_needles] = needle_vals

    # Plant 20% near-miss distractors (cos ~ 0.35 to needle 0) to stress softmax competition
    n_near = min(n_slots - n_needles, n_slots // 5)
    if n_near > 0:
        near_noise = l2_normalize(rng.standard_normal((n_near, dim), dtype=np.float32), axis=-1)
        keys[n_needles : n_needles + n_near] = l2_normalize(
            0.35 * needle_keys[0:1] + 0.936 * near_noise, axis=-1
        )
    # Mild shared background prose direction on distractors
    keys[n_needles:] = l2_normalize(keys[n_needles:] + 0.12 * bg_dir, axis=-1)

    # Plant 16 explicit 2-hop chains: A -> B, B -> C (all stored in the same 65K bank)
    n_chains = min(16, (n_slots - n_needles - 10) // 2)
    chain_a = l2_normalize(rng.standard_normal((n_chains, dim), dtype=np.float32), axis=-1)
    chain_b = l2_normalize(rng.standard_normal((n_chains, dim), dtype=np.float32), axis=-1)
    chain_c = l2_normalize(rng.standard_normal((n_chains, dim), dtype=np.float32), axis=-1)
    base_ch = n_slots - 2 * n_chains
    keys[base_ch : base_ch + n_chains] = chain_a
    vals[base_ch : base_ch + n_chains] = chain_b
    keys[base_ch + n_chains : base_ch + 2 * n_chains] = chain_b
    vals[base_ch + n_chains : base_ch + 2 * n_chains] = chain_c

    bank = ZeroSoftmaxBank(
        key_dim=dim,
        val_dim=dim,
        max_slots=n_slots,
        read_rule="kwta",
        tau=0.55,
        margin=0.08,
        temperature=0.12,
        voronoi_min_slots=512,
        voronoi_n_probes=12,
        seed=seed,
    )
    bank.write(keys, vals, force=True)

    t_idx0 = time.perf_counter()
    v_stats = bank.build_voronoi_index()
    index_build_ms = (time.perf_counter() - t_idx0) * 1000.0

    # Slightly noisy positive queries (cos ~ 0.96) + orthogonal negative controls
    q_noise = l2_normalize(rng.standard_normal((n_needles, dim), dtype=np.float32), axis=-1)
    pos_queries = l2_normalize(0.96 * needle_keys + 0.28 * q_noise, axis=-1)
    neg_queries = l2_normalize(rng.standard_normal((n_negatives, dim), dtype=np.float32), axis=-1)

    rules_report: Dict[str, Dict[str, Any]] = {}
    for rule in ("softmax", "kwta", "relu2", "tropical"):
        # Positive needle recall (Voronoi for zero-softmax, full dense for softmax to show true filler dilution)
        use_v = rule != "softmax"
        res_pos = bank.query(pos_queries, rule=rule, top_k=2, use_voronoi=use_v)
        cos_pos = np.sum(l2_normalize(res_pos.values, axis=-1) * needle_vals, axis=-1)
        pos_cos_mean = float(np.mean(cos_pos))
        w_true_mean = float(np.mean(res_pos.weights[:, 0]))

        # Negative-control false-alarm rate (FAR) and drift norm
        res_neg = bank.query(neg_queries, rule=rule, top_k=2, use_voronoi=use_v)
        far_count = int(np.count_nonzero(res_neg.fired))
        neg_drift = float(np.max(np.linalg.norm(res_neg.values, axis=-1))) if n_negatives > 0 else 0.0

        # 2-hop sequential chain accuracy (A -> B -> C inside the same 65K bank!)
        res_2hop = bank.query(chain_a, rule=rule, top_k=1, hops=2, use_voronoi=use_v)
        cos_2hop = np.sum(l2_normalize(res_2hop.values, axis=-1) * chain_c, axis=-1)
        acc_2hop = float(np.mean((cos_2hop > 0.90) & res_2hop.fired)) * 100.0

        # Single-query latency benchmark (Voronoi vs dense)
        _ = bank.query(pos_queries[0], rule=rule, top_k=2, use_voronoi=use_v)
        lat_samples: List[float] = []
        for qi in range(min(32, n_needles)):
            t0 = time.perf_counter()
            bank.query(pos_queries[qi], rule=rule, top_k=2, use_voronoi=use_v)
            lat_samples.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(lat_samples))

        rules_report[rule] = {
            "mode": "voronoi" if use_v else "dense",
            "cosine_accuracy": round(pos_cos_mean, 4),
            "top1_weight": round(w_true_mean, 4),
            "far_count": far_count,
            "far_total": n_negatives,
            "far_pct": round(100.0 * far_count / max(n_negatives, 1), 2),
            "neg_max_drift": round(neg_drift, 5),
            "two_hop_acc_pct": round(acc_2hop, 1),
            "query_median_ms": round(med_ms, 3),
            "sparsity_gini": round(res_pos.sparsity_gini, 4),
        }

    # Also time dense kwta explicitly to report Voronoi speedup cleanly
    dense_kwta_ms: List[float] = []
    for qi in range(min(16, n_needles)):
        t0 = time.perf_counter()
        bank.query(pos_queries[qi], rule="kwta", top_k=2, use_voronoi=False)
        dense_kwta_ms.append((time.perf_counter() - t0) * 1000.0)
    dense_med = float(np.median(dense_kwta_ms))
    voronoi_med = float(rules_report["kwta"]["query_median_ms"])

    # 1-step Async overlap benchmark behind a ~2.0 ms compute step
    with AsyncMemorySidecar(bank, default_query_kwargs={"rule": "kwta", "top_k": 2, "use_voronoi": True}) as sidecar:
        async_stats = sidecar.benchmark_overlap(pos_queries[: min(32, n_needles)], compute_ms=2.0, warmup=5)

    return {
        "n_slots": n_slots,
        "dim": dim,
        "ram_mb": round(bank.memory_bytes() / (1024.0 * 1024.0), 2),
        "voronoi_clusters": v_stats.k_clusters,
        "voronoi_dead_clusters": v_stats.dead_clusters,
        "voronoi_balance_cv": round(v_stats.balance_cv, 3),
        "index_build_ms": round(index_build_ms, 1),
        "dense_kwta_median_ms": round(dense_med, 3),
        "voronoi_speedup_x": round(dense_med / max(voronoi_med, 1e-6), 2),
        "rules": rules_report,
        "async_overlap": {
            "solo_compute_ms": round(async_stats.solo_compute_median_ms, 3),
            "solo_lookup_ms": round(async_stats.solo_lookup_median_ms, 3),
            "sync_ms": round(async_stats.sync_median_ms, 3),
            "async_ms": round(async_stats.async_median_ms, 3),
            "overhead_ms": round(async_stats.overhead_ms, 3),
            "hidden_pct": round(async_stats.hidden_pct, 1),
            "speedup_vs_sync": round(async_stats.speedup_vs_sync, 2),
            "max_parity_diff": async_stats.max_parity_diff,
        },
    }


def _print_bench_report(rep: Dict[str, Any]) -> None:
    print(f"crystal-memory Benchmark | N={rep['n_slots']:,} slots, D={rep['dim']}, RAM={rep['ram_mb']:.2f} MB")
    print(
        f"Voronoi Index: {rep['voronoi_clusters']} clusters "
        f"(dead={rep['voronoi_dead_clusters']}, CV={rep['voronoi_balance_cv']:.3f}, "
        f"build={rep['index_build_ms']:.1f} ms, speedup={rep['voronoi_speedup_x']:.2f}x vs dense)"
    )
    print("")
    print(f"{'Rule':<10} {'Mode':<8} {'Cos Acc':>8} {'w_true':>8} {'FAR':>10} {'2-Hop':>8} {'Query ms':>10} {'Gini':>8}")
    print("-" * 78)
    for rule in ("softmax", "kwta", "relu2", "tropical"):
        r = rep["rules"][rule]
        far_str = f"{r['far_count']}/{r['far_total']}"
        print(
            f"{rule:<10} {r['mode']:<8} {r['cosine_accuracy']:>8.4f} {r['top1_weight']:>8.4f} "
            f"{far_str:>10} {r['two_hop_acc_pct']:>7.1f}% {r['query_median_ms']:>9.3f} {r['sparsity_gini']:>8.4f}"
        )
    a = rep["async_overlap"]
    print("")
    print(
        f"Async 1-Step Overlap: compute={a['solo_compute_ms']:.3f} ms, lookup={a['solo_lookup_ms']:.3f} ms, "
        f"sync={a['sync_ms']:.3f} ms -> async={a['async_ms']:.3f} ms "
        f"(hidden={a['hidden_pct']:.1f}%, speedup={a['speedup_vs_sync']:.2f}x, parity_diff={a['max_parity_diff']:.1e})"
    )


def _open_or_create_notebook(db_dir: Path) -> ResearchNotebook:
    if (db_dir / "bank.npz").exists():
        return ResearchNotebook.load(db_dir)
    return ResearchNotebook()


def _load_or_create_epoch_store(db_dir: Path) -> Tuple[AtomicEpochStore, EngramStore]:
    epochs = AtomicEpochStore(db_dir)
    if epochs.active_epoch > 0:
        _, store, _ = epochs.load_active()
        return epochs, store
    return epochs, EngramStore()


def _extract_python_ast_triples(folder: Path, max_triples: int = 1500) -> List[Tuple[str, str, str]]:
    """Extract relational ``(symbol, relation, target)`` facts from Python files under ``folder``."""
    dedup: Dict[Tuple[str, str], str] = {}
    for path in sorted(folder.rglob("*.py")):
        if any(part in ("__pycache__", ".git", ".pytest_cache") for part in path.parts):
            continue
        mod = path.stem
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                dedup[(f"{mod}.{node.name}", "defined_in_module")] = mod
                base_name = ast.unparse(node.bases[0]).split(".")[-1] if node.bases else "object"
                dedup[(f"{mod}.{node.name}", "primary_base")] = base_name
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith("__"):
                        dedup[(f"{mod}.{node.name}.{item.name}", "owner_class")] = node.name
                        ret = ast.unparse(item.returns).split("[")[0] if item.returns else "untyped"
                        dedup[(f"{mod}.{node.name}.{item.name}", "return_kind")] = ret
            elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                dedup[(f"{mod}.{node.name}", "defined_in_module")] = mod
                ret = ast.unparse(node.returns).split("[")[0] if node.returns else "untyped"
                dedup[(f"{mod}.{node.name}", "return_kind")] = ret
        if len(dedup) >= max_triples:
            break
    return [(c, r, t) for (c, r), t in list(dedup.items())[:max_triples]]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crystal-memory",
        description="Zero-softmax associative & 1-step asynchronous memory toolkit.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run a fast live demo (4,096 distractors + overwrite + async).")
    p_demo.add_argument("--json", action="store_true", help="Output JSON.")

    p_bench = sub.add_parser("bench", help="Run the 65,536-distractor benchmark.")
    p_bench.add_argument("--slots", type=int, default=65536, help="Number of memory slots (default: 65536).")
    p_bench.add_argument("--dim", type=int, default=128, help="Vector dimensionality (default: 128).")
    p_bench.add_argument("--queries", type=int, default=64, help="Positive needle queries (default: 64).")
    p_bench.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_bench.add_argument("--json", action="store_true", help="Output JSON.")

    p_idx = sub.add_parser("index", help="Index a folder of markdown/text/code files into a notebook.")
    p_idx.add_argument("folder", help="Folder path to index.")
    p_idx.add_argument("--db", required=True, help="Directory to persist the ResearchNotebook.")
    p_idx.add_argument("--chunk-chars", type=int, default=800, help="Max characters per chunk.")

    p_search = sub.add_parser("search", help="Zero-softmax semantic search over a persisted notebook.")
    p_search.add_argument("query", help="Search query text.")
    p_search.add_argument("--db", required=True, help="Notebook directory.")
    p_search.add_argument("--top-k", type=int, default=5, help="Maximum hits.")
    p_search.add_argument("--hops", type=int, default=1, help="Associative hops (1 or 2).")
    p_search.add_argument("--valence", type=float, default=None, help="Optional signed valence bias in [-1, 1].")
    p_search.add_argument("--json", action="store_true", help="Output JSON.")

    p_conn = sub.add_parser("connect", help="Discover multi-hop bridge notes connecting two topics.")
    p_conn.add_argument("topic_a", help="First concept or topic.")
    p_conn.add_argument("topic_b", help="Second concept or topic.")
    p_conn.add_argument("--db", required=True, help="Notebook directory.")
    p_conn.add_argument("--top-k", type=int, default=3, help="Anchors per side.")
    p_conn.add_argument("--json", action="store_true", help="Output JSON.")

    p_add = sub.add_parser("add", help="Add or 1-shot overwrite a note in a persisted notebook.")
    p_add.add_argument("text", help="Note content.")
    p_add.add_argument("--db", required=True, help="Notebook directory.")
    p_add.add_argument("--id", dest="doc_id", default=None, help="Logical doc ID (overwrites if existing).")
    p_add.add_argument("--title", default="", help="Note title.")
    p_add.add_argument("--valence", type=float, default=0.0, help="Signed valence in [-1, 1].")
    p_add.add_argument("--pin", action="store_true", help="Pin note against Bayesian eviction.")

    p_stats = sub.add_parser("stats", help="Show capacity, Voronoi clusters, and RAM usage.")
    p_stats.add_argument("--db", required=True, help="Notebook directory.")
    p_stats.add_argument("--json", action="store_true", help="Output JSON.")

    p_cadd = sub.add_parser("cartridge-add", help="Record/overwrite a relational fact and commit a 1-bit cartridge epoch.")
    p_cadd.add_argument("cue", help="Entity or cue symbol.")
    p_cadd.add_argument("relation", help="Relation label.")
    p_cadd.add_argument("target", help="Target symbol.")
    p_cadd.add_argument("--db", required=True, help="Epoch store directory.")
    p_cadd.add_argument("--trap", default=None, help="Optional rejected failure trap to actively repel.")
    p_cadd.add_argument("--views", type=int, default=2, help="Tensor-power shard views (default: 2).")
    p_cadd.add_argument("--buckets", type=int, default=128, help="Buckets per view (default: 128).")
    p_cadd.add_argument("--dim", type=int, default=512, help="Sub-dimension per bucket (default: 512).")
    p_cadd.add_argument("--precision", default="1bit", help="Shard precision (1bit/int2/int4/int8/fp16/fp32).")
    p_cadd.add_argument("--json", action="store_true", help="Output JSON.")

    p_cidx = sub.add_parser("cartridge-index-code", help="Index Python AST triples into a compact 1-bit cartridge epoch.")
    p_cidx.add_argument("folder", help="Python source folder to index.")
    p_cidx.add_argument("--db", required=True, help="Epoch store directory.")
    p_cidx.add_argument("--max-triples", type=int, default=1500, help="Maximum AST triples to extract.")
    p_cidx.add_argument("--views", type=int, default=2, help="Tensor-power shard views (default: 2).")
    p_cidx.add_argument("--buckets", type=int, default=128, help="Buckets per view (default: 128).")
    p_cidx.add_argument("--dim", type=int, default=512, help="Sub-dimension per bucket (default: 512).")
    p_cidx.add_argument("--precision", default="1bit", help="Shard precision (default: 1bit).")
    p_cidx.add_argument("--json", action="store_true", help="Output JSON.")

    p_cq = sub.add_parser("cartridge-query", help="Query a persisted 1-bit cartridge with zero-softmax abstention.")
    p_cq.add_argument("cue", help="Entity or cue symbol.")
    p_cq.add_argument("relation", help="Relation label.")
    p_cq.add_argument("--db", required=True, help="Epoch store directory.")
    p_cq.add_argument("--allow", default=None, help="Optional comma-separated hard constraint clamp targets.")
    p_cq.add_argument("--json", action="store_true", help="Output JSON.")

    p_crb = sub.add_parser("cartridge-rollback", help="Atomically roll back to a previous SHA-256-verified cartridge epoch.")
    p_crb.add_argument("--db", required=True, help="Epoch store directory.")
    p_crb.add_argument("--epoch", type=int, default=None, help="Optional target epoch ID (defaults to previous).")
    p_crb.add_argument("--json", action="store_true", help="Output JSON.")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "demo":
        rep = run_distractor_benchmark(n_slots=4096, dim=128, n_queries=32, n_negatives=50, seed=7)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            _print_bench_report(rep)
        return 0

    if args.cmd == "bench":
        rep = run_distractor_benchmark(n_slots=args.slots, dim=args.dim, n_queries=args.queries, seed=args.seed)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            _print_bench_report(rep)
        return 0

    if args.cmd == "index":
        db_dir = Path(args.db)
        nb = _open_or_create_notebook(db_dir)
        counts = nb.index_folder(args.folder, chunk_chars=args.chunk_chars)
        nb.save(db_dir)
        nb.close()
        print(f"Indexed {counts['files']} files ({counts['chunks']} chunks) into {db_dir}")
        return 0

    if args.cmd == "search":
        nb = ResearchNotebook.load(args.db)
        hits = nb.search(args.query, top_k=args.top_k, hops=args.hops, valence=args.valence)
        nb.close()
        if args.json:
            print(
                json.dumps(
                    {
                        "silent": len(hits) == 0,
                        "hits": [
                            {
                                "doc_id": h.doc_id,
                                "title": h.title,
                                "score": round(h.score, 4),
                                "weight": round(h.weight, 4),
                                "valence": h.valence,
                                "hop": h.hop,
                                "text": h.text,
                            }
                            for h in hits
                        ],
                    },
                    indent=2,
                )
            )
        elif not hits:
            print("[SILENT] No memory resonated above threshold.")
        else:
            for i, h in enumerate(hits, start=1):
                snippet = " ".join(h.text.split())[:160]
                print(f"{i}. [{h.doc_id}] {h.title} (score={h.score:.3f}, val={h.valence:+.1f}, hop={h.hop})")
                print(f"   {snippet}")
        return 0

    if args.cmd == "connect":
        nb = ResearchNotebook.load(args.db)
        conn = nb.connect(args.topic_a, args.topic_b, top_k=args.top_k)
        nb.close()
        if args.json:
            print(
                json.dumps(
                    {
                        "topic_a": conn.topic_a,
                        "topic_b": conn.topic_b,
                        "anchors_a": [{"doc_id": h.doc_id, "title": h.title, "score": round(h.score, 4)} for h in conn.anchors_a],
                        "anchors_b": [{"doc_id": h.doc_id, "title": h.title, "score": round(h.score, 4)} for h in conn.anchors_b],
                        "bridges": [{"doc_id": h.doc_id, "title": h.title, "score": round(h.score, 4), "text": h.text} for h in conn.bridges],
                    },
                    indent=2,
                )
            )
        else:
            print(f"Connect: {conn.topic_a!r}  <-->  {conn.topic_b!r}")
            print(f"  Anchors A ({len(conn.anchors_a)}): {[h.title for h in conn.anchors_a]}")
            print(f"  Anchors B ({len(conn.anchors_b)}): {[h.title for h in conn.anchors_b]}")
            if not conn.bridges:
                print("  Bridges: [SILENT] No cross-topic bridge found.")
            else:
                print(f"  Bridges ({len(conn.bridges)}):")
                for h in conn.bridges:
                    print(f"    - [{h.doc_id}] {h.title} (bridge_score={h.score:.3f})")
        return 0

    if args.cmd == "add":
        db_dir = Path(args.db)
        nb = _open_or_create_notebook(db_dir)
        did = nb.add(args.text, title=args.title, doc_id=args.doc_id, valence=args.valence, pinned=args.pin)
        nb.save(db_dir)
        nb.close()
        print(f"Stored {did} in {db_dir}")
        return 0

    if args.cmd == "stats":
        nb = ResearchNotebook.load(args.db)
        st = nb.stats()
        nb.close()
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            for k, v in st.items():
                print(f"{k}: {v}")
        return 0

    if args.cmd == "cartridge-add":
        epochs, store = _load_or_create_epoch_store(Path(args.db))
        rec = store.record_fact(args.cue, args.relation, args.target, rejected_trap=args.trap)
        refine_steps = 0 if (args.views >= 2 and args.precision == "1bit") else 20
        cart = store.consolidate(
            n_buckets=args.buckets,
            n_views=args.views,
            sub_dim=args.dim,
            precision=args.precision,
            refine_steps=refine_steps,
        )
        res = epochs.commit_epoch(cart, store)
        payload = {
            "epoch_id": res.epoch_id,
            "lifecycle": rec.lifecycle.value,
            "rejected_traps": rec.rejected_traps,
            "shard_bytes": cart.memory_stats().shard_bytes,
            "commit_ms": round(res.commit_ms, 3),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Committed epoch {res.epoch_id} ({payload['shard_bytes']}B shard, {payload['commit_ms']:.2f}ms)")
        return 0

    if args.cmd == "cartridge-index-code":
        triples = _extract_python_ast_triples(Path(args.folder), max_triples=args.max_triples)
        epochs, store = _load_or_create_epoch_store(Path(args.db))
        for c, r, t in triples:
            store.record_fact(c, r, t, domain="code")
        refine_steps = 0 if (args.views >= 2 and args.precision == "1bit") else 20
        cart = store.consolidate(
            n_buckets=args.buckets,
            n_views=args.views,
            sub_dim=args.dim,
            precision=args.precision,
            refine_steps=refine_steps,
        )
        res = epochs.commit_epoch(cart, store, metadata={"source": str(args.folder), "indexed_triples": len(triples)})
        st = cart.memory_stats()
        payload = {
            "epoch_id": res.epoch_id,
            "indexed_triples": len(triples),
            "unique_targets": st.codebook_symbol_count,
            "shard_bytes": st.shard_bytes,
            "compile_ms": round(cart.compile_time_s * 1000.0, 2),
            "commit_ms": round(res.commit_ms, 3),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Indexed {len(triples)} AST triples ({st.codebook_symbol_count} targets) into epoch {res.epoch_id} "
                f"({st.shard_bytes}B shard, compile {payload['compile_ms']:.1f}ms)"
            )
        return 0

    if args.cmd == "cartridge-query":
        epochs = AtomicEpochStore(Path(args.db))
        cart, _, active_epoch = epochs.load_active()
        allowed = [x.strip() for x in args.allow.split(",") if x.strip()] if args.allow else None
        hit = cart.query(args.cue, args.relation, allowed_targets=allowed)
        payload = {
            "epoch_id": active_epoch,
            "matched": hit.matched,
            "silent": hit.is_silent,
            "target": hit.target,
            "score": round(hit.score, 4),
            "margin": round(hit.margin, 4),
            "clamped": hit.clamped,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        elif hit.is_silent:
            print(f"[SILENT] epoch={active_epoch} score={hit.score:.4f} margin={hit.margin:.4f}")
        else:
            print(f"{hit.target} (epoch={active_epoch}, score={hit.score:.4f}, margin={hit.margin:.4f})")
        return 0

    if args.cmd == "cartridge-rollback":
        epochs = AtomicEpochStore(Path(args.db))
        rb = epochs.rollback(target_epoch=args.epoch)
        payload = {
            "previous_epoch": rb.previous_epoch,
            "active_epoch": rb.active_epoch,
            "rollback_ms": round(rb.rollback_ms, 3),
            "verified_checksums": rb.verified_checksums,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Rolled back epoch {rb.previous_epoch} -> {rb.active_epoch} in {rb.rollback_ms:.3f}ms (SHA-256 verified)")
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
