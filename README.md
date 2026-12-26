# crystal-memory

**Zero-softmax associative memory, balanced Voronoi routing, hybrid disk-backed `mmap` SSD + writable semantic engrams, 1-step asynchronous lookup, and a drop-in semantic notebook — in pure NumPy.**

Standard softmax attention forces retrieval weights to sum to `1.0`. At `65,536` memory slots, that normalization constraint causes two structural failures:
1. **Filler-flood dilution:** Tens of thousands of near-zero distractors steal `>95%` of the probability mass away from the true match.
2. **Forced hallucination on misses:** When nothing in memory matches a query, softmax cannot stay silent — it fires `100%` false alarms, injecting background noise on every miss.

`crystal-memory` replaces read-time softmax with **zero-softmax lateral inhibition (`k-WTA` and `ReLU²`)** that is explicitly allowed to output **exact `0.0` (silent)** when nothing clears the similarity threshold and noise-ceiling margin.

---

## Reversible agent memory

The [branchable journal and agent API](REVERSIBLE.md) keep source-tagged facts and tool observations in SQLite. Change a source, rerun the affected steps and check which combinations of sources could alter a decision. A local command line notebook is included.

## Key Capabilities

- **`ZeroSoftmaxBank`** — Vectorized `k-WTA` lateral inhibition, `ReLU²`, and `Tropical` (winner-take-all) associative memory with:
  - **0% false-alarm rate** under `65,536` distractors (exact `0.0000` output drift on unrelated queries)
  - **Balanced Voronoi routing** (`O(sqrt(N))` lookup with `0` dead clusters and tight load balance)
  - **Signed antipodal valence** (`+1` verified/support vs `-1` warning/contradiction on an exact orthonormal semicircle, `cos(+1, -1) = -1`)
  - **Bayesian Model Reduction (BMR) eviction** with pinning and **1-shot live overwrite** (zero catastrophic forgetting)
  - **Multi-hop associative recall** (`query(..., hops=2)`) for chaining distant facts (`A -> B -> C`)
- **`MMapNGramEngram` + `HybridEngramSidecar` (`v0.2.0`)** — Pairs a disk-backed `np.memmap` static n-gram lookup table (`int8` quantized rows + `float16` per-row scales, deterministic multi-head bigram/trigram hashing, zero full-table RAM copy, async prefetch) with a writable `ZeroSoftmaxBank` semantic tier behind a single 1-step asynchronous worker:
  - **Static `mmap` tier** absorbs massive read-only encyclopedic phrasing/entity tables with near-zero RSS (`+0.31 MB` on open for a `32.50 MB` / `262,144`-row dense table on disk)
  - **Writable semantic `k-WTA` tier** handles **paraphrased queries**, **2-hop associative chains (`A -> B -> C`)**, and **live 0-grad fact overwrites** that cleanly supersede stale read-only `mmap` entries with `0.0000` forgetting and `0/100` false alarms
- **`HolographicCartridge`, `EngramStore`, & `AtomicEpochStore` (`v0.3.0`)** — Ultra-compact **1-bit zero-softmax holographic engram cartridges** (`16.0 KB` = `256 × 512` or `128 × 1024` packed sign shards, zero scale bytes) built via closed-form Plancherel Gram-Cholesky + quantization-aware squared-hinge polish (`fp32`/`fp16`/`int8`/`int4`/`int2`/`1bit`):
  - **Quantization-vs-Buckets Scaling Law (`32/π ≈ 10.19×`) & Tensor-Power Multi-View (`n_views`):** At a strict `16.0 KB` budget (`1,500` triples, `200` targets), `1-bit` shards hit **`100.0%` stored / `98.4%` pure-shard gated recall** with **`0.0%` OOD false accepts (`0/300`)** in `210 ms` (`104k q/s`), where `fp16` `16 × 512` Softmax-Adam + Hopfield drops to `65.2%` (`100%` OOD FAR, `7×` slower compile). Splitting the exact same `16.0 KB` into `n_views=2` (`2 × 128 × 512`, `refine_steps=0`) rectified tensor-product views zeroes `75%` of all unstored OOD candidates identically and hits `>=99.5%–100%` pure-shard `0`-FAR recall in **`~76 ms`** with zero iterative polish.
  - **Epistemic lifecycle & repulsive traps (`EngramStore`):** `ACTIVE -> LABILE -> CRYSTALLIZED -> ARCHIVED` tracking with `O(1)` (`~5 µs`) failure marking, ZPD replay sampling, and negative trap repulsion (overwritten stale answers pushed to cosine `~ -0.31` with `100%` untouched retention).
  - **Verifier-gated commits & ~1 ms atomic rollback (`AtomicEpochStore`):** SHA-256 integrity checks, automatic quarantine on verifier failure, and atomic `fsync` + `os.replace` manifest swaps (`~1.04 ms` median rollback).
  - **Reed–Solomon striped exact source unlearning, zero-metadata provenance & autonomous self-healing (`RevocableHolographicCartridge`):** Stripes up to `q^(d+1)` sources across `r = t*d + v_min` polynomial buckets over `F_q` (total RAM strictly `r×` one cartridge, independent of source count). Revoking any `t` sources shreds their touched buckets in RAM with zero retraining and zero raw data retention — yielding **0.00% revoked leakage**, **99.9%–100.0% recall** on all surviving facts (written before *and* after the bad sources), and **0.00% OOD false alarms** via top-`v_min` Tensor-Power quorum scoring. With `v_min >= d + 1`, exact Lagrange interpolation over the winning clean-stripe bucket indices recovers the authoring `source_id` with **0 extra metadata bytes per fact** (`query_with_provenance`) and enables autonomous single-call self-healing (`report_bad_answer_and_heal`) that identifies and shreds a poisoned source from one bad answer alone.
- **`AsyncMemorySidecar`** — 1-step asynchronous background thread lookup with double-buffered ping-pong events, overlapping Voronoi retrieval with main compute while guaranteeing **exact `0.0` bit-identical 1-step shift parity** (`y[t] == lookup(q[t - 1])`).
- **`GramWhitenedAnchorHasher` (`anchor_hasher.py`)** — Dimension-free dual-frame relational key hashing (`(A A^T + reg I)^{-1/2} (A z)`) + packed-bit SimHash (`< 1e-11` invariant under arbitrary orthogonal/Stiefel rotations and developmental encoder width growth `d_1 -> d_2`, eliminating key-hash drift / infantile amnesia with zero re-indexing of stored entries).
- **`AverageJohnVoronoiIndex`, `ExactPDXNormIndex`, `BarycentricSpannerRounder`, `SignedSquareBitIndex`, & `NormANNForest` (`norm_ann.py` + native C99/ARM64-NEON `csrc/anynorm_neon.c`)** — Data-dependent $O(\log d)$-approximate and exact nearest-neighbor search for **arbitrary norms** ($\ell_\infty$, $\ell_1$, weighted $\ell_1/\ell_\infty$, Schatten-$\infty/1$, polytopes, and arbitrary $10{,}000\times$-skewed rotated metrics via Sherman–Morrison barycentric spanners):
  - **Sub-millisecond at `100K–250K` scale (single Apple M1 Max core, zero GPU):** Query-adaptive vertical PDX early-exit prunes `76%–93%` of coordinate reads mid-vector with **strictly zero false negatives** — hitting **`0.032 ms/q`** (`31,250 QPS`, `279×` vs NumPy, `37×` vs `sklearn.KDTree`, `201×` vs `sklearn.BallTree`) at `100.0%` R@10 on `100K × 64` sparse $\ell_1$, **`0.094 ms/q`** at `100.0%` R@10 on `250K × 64` sparse $\ell_1$, and **`0.035 ms/q`** (`385×`, `100.0%` R@1 vs `85.0%` / `30.8%` R@10 for ambient L2 Voronoi) on `100K × 32` `10,000×`-skewed rotated metrics (`7.0 ms` spanner rounding `10,000× → 3.32×`).
  - **Zero-index 100.0% exact search (`ExactPDXNormIndex`):** `0.240 ms/q` (`37×` vs NumPy, `4.9×` faster than `sklearn.KDTree`, `26.8×` faster than `sklearn.BallTree`) on `100K × 64` $\ell_1$, reading only `7.3%` of dimensions.
  - **8 bytes/vector `SignedSquareBitIndex` (`psi(x)=x|x|`):** Packs `64` zero-dot-product XOR parity hashes per vector (`781 KB` for `100K` vectors) for `0.162 ms/q` at `99.5%` R@10 on sparse $\ell_1$ and `97.3%` R@10 on $\ell_\infty$.
- **`VerifiedSpeculativeRollingMemory` (`v0.4.0`, `rolling_memory.py`)** — Replay-free, fixed-budget continual episodic classifier (`< 1 MB` in packed `float16` for `137` classes × `736`-D = `951.9 KB`, zero stored raw examples) with three provable guarantees:
  - **Order-invariant exact parallel covariance merging:** Uses Chan's parallel covariance identity to maintain exact within-class scatter `H` (automatically falling back to total scatter before classes have repeated samples), invariant to arrival order and batching.
  - **Strict verified/speculative separation:** Unlabeled writes accumulate in an isolated shadow buffer that never touches verified class sums or the Cholesky metric factor; a shared triangular solve scores multiple speculative-strength experts (`scale = 0.0, 0.25, 1.0, 4.0`) at once, with `scale = 0.0` strictly immune to arbitrary speculative poisoning.
  - **Exact `log(K)`-regret Bayesian trust controller:** Sequential log-evidence updates across verified feedback blocks guarantee cumulative log-loss within `log(K)` nats of the best fixed trust scale in hindsight, automatically shutting off speculative influence under adversarial or drifted streams.
- **`ReversibleTranscriptCompiler` (`reversible_transcript.py`)** — True zero-oracle, $O(\log n)$-stack-depth reversible transcript compiler (abstracting Zampetakis's Lemma 11 forward-compute / midpoint-check / reverse-uncompute circuit) for deterministic recursive verifiers and replay logs:
  - **Strictly local forward/backward transitions:** Both `step_forward` and `step_backward` inspect only the current stack frame with zero recursive oracle calls (`16,382/16,382` exact local reciprocity at `N = 64`), bounding live memory to $O(\log n)$ active frames (**`11,973×` memory compression** vs full trace retention at `N = 64`).
- **`ResearchNotebook`** — Drop-in persistent semantic memory for folders of markdown, text, and code backed by SQLite + `.npz`. Ships a fast, zero-dependency offline `SpectralHashEmbedder` (no API keys or model downloads required), plus optional `sentence-transformers` support. Includes multi-hop dot-connecting (`connect(topic_a, topic_b)`).
- **CLI (`crystal-memory`) + Minimal MCP Server (`crystal-memory-mcp`)** — Zero-dependency JSON-RPC 2.0 MCP server ready for coding and research agents.
- **Optional PyTorch Drop-In (`crystal_memory.torch_bridge`)** — Differentiable zero-softmax read layer, 1-step causal shift wrapper, and Layer-2 hybrid engram offloading adapter (`ZeroSoftmaxMemoryLayer`, `AsyncShiftMemoryWrapper`, `HybridEngramLayer2Adapter`) without making `torch` a core dependency.

---

## Install

```bash
pip install -e .                  # Ultra-lightweight core: NumPy >= 1.24 only
pip install -e ".[torch]"         # + optional PyTorch differentiable bridge
pip install -e ".[embed]"         # + optional sentence-transformers dense embedder
pip install -e ".[all]"           # + torch, sentence-transformers, pytest
```

---

## Live Benchmark: `N = 65,536` Distractor Flood (`D = 128`, Pure NumPy CPU)

Reproduce on your own machine:

```bash
python examples/benchmark_65k_distractors.py
```

Measured on Apple M1 Max CPU (single-process Python 3.12 + NumPy 2.2, `N = 65,536` slots with `20%` near-miss `cos = 0.35` distractors + shared background anisotropy, `102.00 MB` total RAM, `256` balanced Voronoi clusters with `0` dead clusters, `CV = 0.136`, `223.2 ms` one-time index build, `7.31×` faster than dense `kwta`):

| Read Rule | Routing | Cosine Acc (Noisy Needles) | Top-1 Weight (`w_true`) | False Alarms (`100` Misses) | 2-Hop Chain Acc (`A->B->C`) | Median Query Time | Sparsity Gini |
|---|---|---:|---:|---:|---:|---:|---:|
| `softmax` *(baseline)* | Dense | `0.8101` | `0.0332` *(96.7% stolen)* | **`100/100`** (`100%`) | `0.0%` | `4.245 ms` | `0.0334` |
| **`kwta`** *(default)* | **Voronoi (`12` probes)** | **`0.9844`** | **`0.9837`** | **`0/100`** (`0.0%`) | **`100.0%`** | **`0.230 ms`** | **`1.0000`** |
| **`relu2`** | **Voronoi (`12` probes)** | **`0.9844`** | **`0.9843`** | **`0/100`** (`0.0%`) | **`100.0%`** | **`0.251 ms`** | **`1.0000`** |
| `tropical` | Voronoi (`12` probes) | `0.9844` | `0.9844` | `0/100` (`0.0%`) | `100.0%` | `0.251 ms` | `1.0000` |

**1-Step Asynchronous Overlap (`AsyncMemorySidecar` at `N = 65,536`):**
- Main compute alone: `2.096 ms` | Lookup alone: `0.344 ms` | Synchronous: `2.404 ms`
- **1-Step Async:** **`2.098 ms`** (`+0.002 ms` overhead = **`99.6%` latency hidden**, `1.15×` speedup vs sync, **`0.0e+00`** bit-identical parity vs shifted sync).

---

## Live Benchmark: Hybrid `mmap` SSD Static + Writable Semantic Engrams (`v0.2.0`)

Static disk-backed n-gram tables offload massive factual capacity from GPU VRAM, but have two structural limits: they are **read-only** (stale facts cannot be overwritten without retraining) and **surface-token-exact** (`0%` on paraphrases and 2-hop chains). Pairing `MMapNGramEngram` with a writable `ZeroSoftmaxBank` in `HybridEngramSidecar` eliminates both limits while keeping `0%` false alarms.

Reproduce both benchmarks end-to-end:

```bash
python examples/benchmark_hybrid_engrams.py
```

### Benchmark 1 — Disk / RSS / Latency / Capability Matrix (`262,144` `mmap` rows + `65,536` semantic distractors, `D = 128`)

Measured on Apple M1 Max (Python 3.12 + NumPy 2.2):
- **Static `mmap` table on disk:** `32.50 MB` (`262,144` dense `int8` rows + `float16` scales, `4` hash heads across bigrams & trigrams; build `453.7 ms`, open `1.37 ms`)
- **Isolated subprocess RSS delta:** **`+0.31 MB`** on `MMapNGramEngram.open()` and **`+6.09 MB`** after 100 lookups (vs **`+288.94 MB`** full `float32` RAM materialization)
- **Raw `mmap` lookup latency:** cold **`0.154 ms`** | warm **`0.129 ms`**
- **1-Token Async Overlap (`HybridEngramSidecar`):** compute `1.829 ms`, hybrid lookup `0.684 ms`, sync `2.517 ms`, **1-step async `1.865 ms`** (`+0.036 ms` = **`94.8%` hidden**, **`1.35×`** vs sync, **`0.0e+00`** parity)

| Tier / Mode | Exact N-Gram | Paraphrase (`cos≈0.92`) | 2-Hop Chain (`A->B->C`) | Live Overwrite (`0` grad) | False Alarms (`100`) | Median Query |
|---|---:|---:|---:|---:|---:|---:|
| Static `mmap` N-Gram Only | `100.0%` | `0.0%` | `0.0%` | `0.0%` *(stale)* | `0/100` | `0.170 ms` |
| Writable Semantic `k-WTA` Only | `0.0%` | `100.0%` | `100.0%` | `100.0%` | `0/100` | `0.296 ms` |
| **Hybrid Engram (`mmap` + `k-WTA`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0/100`** | **`0.549 ms`** |

Untouched control forgetting drift after live overwrites: **`0.000000`**.

### Benchmark 2 — PyTorch Layer-2 Offloading Proof (`4L` Student LMs, `~1.8M–1.9M` params, Apple MPS)

Two matched `4L` causal Transformers trained for `1,200` steps on 8-way multi-entity compositional reasoning over `2,048` rare bigram entities (`chance = 12.5%`): `arm_no_engram` (`1,806,720` params) vs `arm_hybrid_engram` (`1,905,602` params, `+98,882` Layer-2 `HybridEngramLayer2Adapter` backed by a `65,536`-row `mmap` table + writable `ZeroSoftmaxBank`).

| Metric (`8`-way Compositional Reasoning) | `arm_no_engram` | `arm_hybrid_engram` |
|---|---:|---:|
| Held-out Reasoning (seen entities) | `23.0%` | **`79.3%`** |
| Rare Encyclopedia Entities (`mmap` SSD only) | `18.0%` | **`81.1%`** |
| Brand-New Post-Train Entities (`0` grad, exact) | `21.9%` | **`77.7%`** |
| Brand-New Post-Train Entities (`0` grad, paraphrased) | *(N/A)* | **`79.1%`** |
| Live Fact Overwrite vs Stale `mmap` (`0` grad) | `22.1%` | **`79.7%`** |
| Untouched Entities After Overwrite | *(N/A)* | **`82.4%`** |

---

## Quickstarts

### 1. Python API: `ZeroSoftmaxBank` + `AsyncMemorySidecar`

```python
import numpy as np
from crystal_memory import AsyncMemorySidecar, ZeroSoftmaxBank, l2_normalize

rng = np.random.default_rng(0)
bank = ZeroSoftmaxBank(key_dim=128, max_slots=65536, read_rule="kwta", tau=0.55, margin=0.08)

# Write 4,000 background vectors + a mutable fact + a 2-hop chain (A -> B -> C)
bank.write(l2_normalize(rng.standard_normal((4000, 128))), l2_normalize(rng.standard_normal((4000, 128))))

k_fact, v_old, v_new = [l2_normalize(rng.standard_normal(128)) for _ in range(3)]
bank.write(k_fact, v_old, valence=1.0, key_ids=["policy-1"])
bank.overwrite("policy-1", k_fact, v_new, valence=1.0)  # live 1-shot update, zero forgetting

k_a, k_b, k_c = [l2_normalize(rng.standard_normal(128)) for _ in range(3)]
bank.write(np.stack([k_a, k_b]), np.stack([k_b, k_c]), valence=[1.0, 1.0])
bank.build_voronoi_index()

# 1. Exact updated fact recall
res = bank.query(k_fact)
print("Fired:", bool(res.fired), "Cosine:", float(np.dot(l2_normalize(res.values), v_new)))

# 2. Explicit silence on an unrelated query
miss = bank.query(l2_normalize(rng.standard_normal(128)))
print("Miss fired:", bool(miss.fired), "Drift norm:", float(np.linalg.norm(miss.values)))  # False, 0.0

# 3. 2-hop associative recall (A -> B -> C)
hop2 = bank.query(k_a, top_k=1, hops=2)
print("2-hop cosine to C:", float(np.dot(l2_normalize(hop2.values), k_c)))

# 4. 1-step asynchronous background lookup
with AsyncMemorySidecar(bank) as sidecar:
    y_prev, _ = sidecar.step(k_fact)  # t=0: exact zeros; k_fact runs on background thread
    y_next, _ = sidecar.step(k_a)     # t=1: delivers lookup(k_fact) bit-identically
```

### 2. Persistent `ResearchNotebook` (Zero External Dependencies)

```python
from crystal_memory import ResearchNotebook

nb = ResearchNotebook()
nb.index_folder("./docs")
nb.add("Never drop pinned invariants under capacity overflow.", title="Safety Invariant", doc_id="inv-1", valence=1.0, pinned=True)

hits = nb.search("pinned invariants capacity", top_k=5)
conn = nb.connect("k-WTA lateral inhibition", "asynchronous background threads")
print("Bridges:", [b.title for b in conn.bridges])

nb.save("./.my_memory")
reloaded = ResearchNotebook.load("./.my_memory")
```

### 3. CLI (`crystal-memory`)

```bash
crystal-memory demo
crystal-memory bench --slots 65536 --dim 128

crystal-memory index ./docs --db ./.notes_mem
crystal-memory search "voronoi routing" --db ./.notes_mem --hops 2
crystal-memory connect "lateral inhibition" "async threads" --db ./.notes_mem
crystal-memory add "Use cosine lr=3e-4 for stage 2." --db ./.notes_mem --id lr-policy --valence 1.0 --pin
crystal-memory stats --db ./.notes_mem

# 16 KB 1-bit Tensor-Power cartridges + SHA-256 atomic rollback
crystal-memory cartridge-index-code ./src --db ./.code_epochs
crystal-memory cartridge-add helsinki capital_of finland --db ./.code_epochs --trap sweden
crystal-memory cartridge-query helsinki capital_of --db ./.code_epochs
crystal-memory cartridge-rollback --db ./.code_epochs
```

### 4. Minimal MCP Server (`crystal-memory-mcp`)

Add to any MCP-compatible agent client (`stdio` JSON-RPC 2.0, exposes `memory_search`, `memory_remember`, `memory_connect`, `memory_pin`, `memory_stats`):

```json
{
  "mcpServers": {
    "crystal-memory": {
      "command": "crystal-memory-mcp",
      "args": ["--db", "./.agent_memory"]
    }
  }
}
```

### 5. Optional PyTorch Drop-In (`crystal_memory.torch_bridge`)

```python
import torch
from crystal_memory import MMapNGramEngram
from crystal_memory.torch_bridge import (
    AsyncShiftMemoryWrapper,
    HybridEngramLayer2Adapter,
    ZeroSoftmaxMemoryLayer,
)

layer = ZeroSoftmaxMemoryLayer(d_model=256, key_dim=64, max_slots=16384, read_rule="kwta")
async_layer = AsyncShiftMemoryWrapper(layer, shift=1)  # exact 1-step causal shift, 0.0 future leak

x = torch.randn(2, 32, 256, requires_grad=True)
layer.write_from_hidden(x[:, :4, :].detach())
y, summary = async_layer(x)

# Layer-2 hybrid mmap static + writable semantic engram offloading
static_eng = MMapNGramEngram.open("./my_engram_table")
l2_adapter = HybridEngramLayer2Adapter(d_model=256, engram_dim=static_eng.dim, static_engram=static_eng)
h_l2, l2_summary = l2_adapter(x, token_ids=torch.randint(0, 1000, (2, 32)))
```

### 6. Hybrid `mmap` Static + Writable Semantic Engrams (Pure NumPy)

```python
import numpy as np
from crystal_memory import HybridEngramSidecar, MMapNGramEngram, ZeroSoftmaxBank, l2_normalize

rng = np.random.default_rng(0)
v_fact = l2_normalize(rng.standard_normal(128).astype(np.float32))
v_new = l2_normalize(rng.standard_normal(128).astype(np.float32))
k_sem = l2_normalize(rng.standard_normal(128).astype(np.float32))

# Build a disk-backed int8+fp16 mmap table (opens with near-zero RAM copy)
eng = MMapNGramEngram.build("./engram_store", num_rows=65536, dim=128, entries=[([10, 20, 30], v_fact)])
bank = ZeroSoftmaxBank(key_dim=128, val_dim=128, max_slots=16384)

with eng, HybridEngramSidecar(static_engram=eng, semantic_bank=bank) as sidecar:
    # Exact static n-gram hit from disk-backed mmap
    hit = sidecar.query(tokens=[10, 20, 30])
    # Live 1-shot overwrite supersedes the read-only mmap fact with 0 grad steps!
    sidecar.overwrite_fact("entity-1", k_sem, v_new)
    updated = sidecar.query(tokens=[10, 20, 30], semantic_query=k_sem)
    assert updated.source == "semantic_override"
```

### 7. Compact 1-Bit Holographic Cartridges, Labile Traps & Atomic Epoch Rollback

```python
from crystal_memory import AtomicEpochStore, EngramStore

store = EngramStore(graduation_streak=3)
store.record_fact("helsinki", "capital_of", "finland")
store.record_fact("tokyo", "capital_of", "japan")
# O(1) failure/overwrite marks the engram LABILE and logs the stale answer as a repulsive trap
store.mark_failure("helsinki", "capital_of", rejected_trap="sweden")

# Compile into a 16.0 KB 1-bit zero-softmax cartridge (zero scale bytes, pure-shard OOD silence)
cart = store.consolidate(n_buckets=256, sub_dim=512, precision="1bit")
hit = cart.query("helsinki", "capital_of")
miss = cart.query("atlantis", "capital_of")  # silent (0% OOD hallucination)
assert hit.matched and hit.target == "finland" and miss.is_silent
assert cart.score_target("helsinki", "capital_of", "sweden") < -0.10

# Verifier-gated SHA-256 atomic commit + ~1 ms rollback
epochs = AtomicEpochStore("./.cartridge_epochs")
epochs.commit_epoch(cart, store, verifier=lambda c, s: (c.query("helsinki", "capital_of").target == "finland", "ok"))
```

### 8. Verified-vs-Speculative Within-Class Scatter Rolling Memory (`v0.4.0`)

```python
import numpy as np
from crystal_memory import VerifiedSpeculativeRollingMemory

rng = np.random.default_rng(7)
mem = VerifiedSpeculativeRollingMemory(num_classes=8, dim=32, within=True)

# Enroll with one or more verified examples per class (no raw examples stored)
x_seed = rng.standard_normal((16, 32))
y_seed = np.repeat(np.arange(8), 2)
mem.enroll(x_seed, y_seed)

# Absorb unlabeled stream into isolated speculative buffer + score verified feedback
x_unlabeled = rng.standard_normal((32, 32))
x_checked = rng.standard_normal((16, 32))
y_checked = np.repeat(np.arange(8), 2)
report = mem.update(x_unlabeled, checked=x_checked, labels=y_checked)
assert report is not None and report.regret_nats <= np.log(4) + 1e-9

probs = mem.predict_proba(x_checked)               # Bayesian mixture across trust scales
safe_probs = mem.predict_proba(x_checked, verified_only=True)  # Strictly scale=0.0
```

---

## Testing

```bash
pytest -q -W error
```

---

## License

MIT License — see [LICENSE](LICENSE).
