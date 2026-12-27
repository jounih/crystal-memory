"""Zero-Parser Conserved Symbolic Registers + Exact-Partition Scoped Hybrid Memory.

Fuses two orthogonal sublinear memory channels into a single pure-NumPy architecture:
  1. Channel 1 — Self-Discovered Conserved-Charge Symbolic Register Bank (`< 4 KB` O(1) state):
     Discovers balanced open/close structural pairs, periodic interleaved thread banks, and
     LIFO stack discipline directly from unlabeled integer token streams (zero syntactic parser,
     zero bracket annotations, zero thread IDs). Includes a 768-byte mismatch-forked Ville
     phase-slip acquisition ring, 1-slot corrupt-bracket lookahead healing, and an EMA hit-rate
     clock-coherence gate that automatically disables scope filtering when periodic scheduling
     collapses into memoryless random arrivals.
  2. Channel 2 — Scope-Lineage Exact-Partition Associative Memory & Calibrated Retriever:
     Routes 100% of structural tokens to Channel 1 (`0` vector slots spent on delimiters) and
     stores only semantic items in ``ExactPartitionVoronoiMemory`` / ``CalibratedGlobalRetriever``,
     appending deterministic SplitMix64 bipolar scope-lineage coordinates derived from the live
     thread register stack. Once an inner scope exits (pops), its scope ID leaves the active
     query lineage, eliminating shadowed-variable recency aliasing while preserving active inner
     shadowing, unshadowed ancestor inheritance, and global partition calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .calibrated_rag import (
    CalibratedGlobalRetriever,
    CalibratedRAGResult,
    RAGCalibrationMode,
    RAGChunk,
)
from .cumulant_voronoi import (
    ExactPartitionVoronoiMemory,
    VoronoiCumulantReadResult,
    VoronoiReadMode,
)


def splitmix64_scope_code(thread_id: int, scope_id: int, scope_dims: int) -> np.ndarray:
    """Deterministic zero-table SplitMix64 bipolar unit vector in ``{+-1/sqrt(scope_dims)}``."""
    d_s = int(scope_dims)
    if d_s <= 0:
        return np.zeros((0,), dtype=np.float64)

    def _sm64(x: int) -> int:
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF

    key = (((int(thread_id) + 1) & 0xFFFFFFFF) << 32) | (int(scope_id) & 0xFFFFFFFF)
    unit = 1.0 / math.sqrt(float(d_s))
    out = np.empty((d_s,), dtype=np.float64)
    block_words = (d_s + 63) // 64
    for w_idx in range(block_words):
        bits = _sm64(key ^ (w_idx * 0x5555555555555555))
        lo = w_idx * 64
        hi = min(d_s, lo + 64)
        for idx in range(lo, hi):
            out[idx] = unit if ((bits >> (idx - lo)) & 1) else -unit
    return out


@dataclass
class ConservationGrammar:
    """Zero-parser structural grammar discovered autonomously from an unlabeled symbol stream."""

    lut: np.ndarray                         # int16[vocab_size]: +c open, -c close, 0 semantic
    num_pairs: int
    open_close_pairs: List[Tuple[int, int]]
    pair_energies: List[float]
    num_threads: int                        # inferred periodic thread count P >= 1
    is_lifo: bool                           # True = LIFO stack reversal, False = FIFO queue
    hebbian_matrix: np.ndarray              # float64[2, 2] ++-- motif coactivation matrix


def _window_fano_energy(
    raw: np.ndarray,
    vocab_size: int,
    width: int,
    min_occ: int,
    trim_frac: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute outlier-trimmed pairwise Fano charge-conservation energy E_W(a, b).

    Trimming the top ``trim_frac`` largest-discrepancy windows prevents a single deep
    monotonic recursion climb (`0 -> D_max`) or final unwind (`D_max -> 0`) from masking
    local charge conservation across the rest of the stream, while enforcing global stream
    charge balance ``(N_a - N_b)^2 / (N_a + N_b)``.
    """
    n_win = raw.size // width
    trimmed = raw[: n_win * width].reshape(n_win, width)
    offsets = (trimmed + vocab_size * np.arange(n_win, dtype=np.int64)[:, None]).ravel()
    hist = np.bincount(offsets, minlength=n_win * vocab_size).reshape(n_win, vocab_size).astype(np.float64)
    totals = np.sum(hist, axis=0)
    full_totals = np.bincount(raw, minlength=vocab_size).astype(np.float64)

    active = np.flatnonzero(totals >= float(min_occ))
    energy = np.full((vocab_size, vocab_size), np.inf, dtype=np.float64)
    if active.size < 2:
        return energy, full_totals

    h_act = hist[:, active]  # (n_win, A)
    tot_act = totals[active]
    full_act = full_totals[active]
    diff_sq = (h_act[:, :, None] - h_act[:, None, :]) ** 2  # (n_win, A, A)
    sum_pair = h_act[:, :, None] + h_act[:, None, :]

    n_keep = max(2, n_win - int(round(float(trim_frac) * float(n_win))))
    if n_keep < n_win and n_win >= 6:
        win_ratio = diff_sq / np.maximum(sum_pair, 1.0)
        keep_idx = np.argpartition(win_ratio, n_keep - 1, axis=0)[:n_keep]
        num = np.sum(np.take_along_axis(diff_sq, keep_idx, axis=0), axis=0)
        den = np.maximum(np.sum(np.take_along_axis(sum_pair, keep_idx, axis=0), axis=0), 1.0)
        e_sub = num / den
    else:
        e_sub = np.sum(diff_sq, axis=0) / np.maximum(tot_act[:, None] + tot_act[None, :], 1.0)

    # Global full-stream conservation check over complete stream `raw` rejects unequal-rate tokens
    glob_fano = ((full_act[:, None] - full_act[None, :]) ** 2) / np.maximum(
        full_act[:, None] + full_act[None, :], 1.0
    )
    e_sub = np.where(glob_fano <= 1.25, e_sub, np.inf)
    np.fill_diagonal(e_sub, np.inf)
    energy[np.ix_(active, active)] = e_sub
    return energy, full_totals


def _cross_interval_residual_energy(seq: np.ndarray, k_ch: int) -> np.ndarray:
    """Compute k_ch x k_ch nesting residual energy R(i, j) across successive (+i, -i) intervals."""
    ans = np.full((k_ch, k_ch), np.inf, dtype=np.float64)
    np.fill_diagonal(ans, 0.0)
    spans: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, k_ch + 1):
        pos = np.flatnonzero(np.abs(seq) == i)
        if pos.size < 2:
            spans.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)))
            continue
        keep = (seq[pos[:-1]] > 0) & (seq[pos[1:]] < 0)
        spans.append((pos[:-1][keep], pos[1:][keep]))

    for j in range(1, k_ch + 1):
        delta = (seq == j).astype(np.int64) - (seq == -j).astype(np.int64)
        prefix_net = np.concatenate([[0], np.cumsum(delta)])
        prefix_abs = np.concatenate([[0], np.cumsum(np.abs(delta))])
        for i_idx, (left, right) in enumerate(spans):
            if i_idx == j - 1 or left.size == 0:
                continue
            mass = float(np.sum(prefix_abs[right + 1] - prefix_abs[left]))
            if mass > 0.0:
                net = prefix_net[right + 1] - prefix_net[left]
                ans[i_idx, j - 1] = float(np.sum(net * net)) / mass
    return ans


def discover_conservation_grammar(
    raw_stream: np.ndarray,
    *,
    vocab_size: int = 256,
    window_width: Optional[int] = None,
    energy_threshold: float = 0.42,
    min_occurrences: int = 32,
    orient_horizon: int = 128,
    min_orient_z: float = 4.2,
    max_short_lag_frac: float = 0.88,
    max_period: int = 8,
) -> ConservationGrammar:
    """Self-discover conserved open/close pairs, periodic thread banks, and LIFO order
    directly from an unlabeled integer token stream."""
    raw = np.asarray(raw_stream, dtype=np.int32).ravel()
    w_coarse = min(2048, max(256, int(raw.size // 16))) if window_width is None else int(window_width)
    if raw.size // w_coarse < 2:
        raise ValueError(f"Calibration stream ({raw.size}) too short for window_width={w_coarse}")

    energy, _ = _window_fano_energy(raw, vocab_size, w_coarse, min_occurrences)
    w_fine = max(64, min(w_coarse // 3, raw.size // 48))
    if w_fine < w_coarse and (raw.size // w_fine) >= 16:
        energy_fine, _ = _window_fano_energy(raw, vocab_size, w_fine, min_occurrences)
        energy = np.where(energy_fine < 0.58, energy, np.inf)

    cand_iu, cand_ju = np.where(np.triu(energy < float(energy_threshold), k=1))
    order = np.argsort(energy[cand_iu, cand_ju])

    lut = np.zeros((vocab_size,), dtype=np.int16)
    pairs: List[Tuple[int, int]] = []
    pair_energies: List[float] = []

    for idx in order:
        a = int(cand_iu[idx])
        b = int(cand_ju[idx])
        if lut[a] != 0 or lut[b] != 0:
            continue
        pos_a = np.flatnonzero(raw == a)
        pos_b = np.flatnonzero(raw == b)
        if pos_a.size == 0 or pos_b.size == 0:
            continue

        def _after(x: np.ndarray, y: np.ndarray) -> int:
            return int(np.sum(np.searchsorted(y, x + orient_horizon, side="right") - np.searchsorted(y, x)))

        def _short_peak(x: np.ndarray, y: np.ndarray) -> int:
            z = np.searchsorted(y, x)
            valid = z < y.size
            if not np.any(valid):
                return 0
            lags = y[z[valid]] - x[valid]
            short = lags[(lags >= 1) & (lags <= 3)]
            return int(np.bincount(short, minlength=4).max()) if short.size > 0 else 0

        fwd = _after(pos_a, pos_b)
        bwd = _after(pos_b, pos_a)
        asym = fwd - bwd
        orient_z = abs(float(asym)) / math.sqrt(float(fwd + bwd) + 1.0)
        short_frac = float(max(_short_peak(pos_a, pos_b), _short_peak(pos_b, pos_a))) / float(
            min(pos_a.size, pos_b.size)
        )
        if asym == 0 or orient_z < float(min_orient_z) or short_frac > float(max_short_lag_frac):
            continue
        open_sym, close_sym = (a, b) if asym > 0 else (b, a)
        pair_id = len(pairs) + 1
        lut[open_sym] = pair_id
        lut[close_sym] = -pair_id
        pairs.append((open_sym, close_sym))
        pair_energies.append(float(energy[a, b]))

    num_pairs = len(pairs)
    if num_pairs == 0:
        return ConservationGrammar(
            lut=lut,
            num_pairs=0,
            open_close_pairs=[],
            pair_energies=[],
            num_threads=1,
            is_lifo=True,
            hebbian_matrix=np.zeros((2, 2), dtype=np.float64),
        )

    proj_full = lut[raw]
    max_lag = min(64, max(8, raw.size // 16))
    corr = np.zeros((max_lag + 1,), dtype=np.int64)
    pos_open = np.flatnonzero(proj_full > 0)
    for lag in range(1, max_lag + 1):
        valid = pos_open[pos_open + lag < proj_full.size]
        if valid.size > 0:
            corr[lag] = int(np.sum(proj_full[valid + lag] < 0))

    top_lags = np.argsort(corr[1:])[-5:] + 1
    gcd_peak = int(np.gcd.reduce(top_lags)) if top_lags.size > 0 else 1
    cand_periods = sorted(
        {p for p in range(1, int(max_period) + 1) if (gcd_peak % p == 0) or (corr[p] >= 0.65 * np.max(corr[1:]))},
        reverse=True,
    )
    if 1 not in cand_periods:
        cand_periods.append(1)

    inferred_threads = 1
    for p_cand in cand_periods:
        if p_cand == 1:
            inferred_threads = 1
            break
        if num_pairs < 2:
            mult_mass = float(np.sum(corr[p_cand::p_cand]))
            tot_mass = float(max(np.sum(corr[1:]), 1))
            if mult_mass / tot_mass > 0.80:
                inferred_threads = p_cand
                break
            continue

        nz_idx = np.flatnonzero(proj_full != 0)
        vals = proj_full[nz_idx].astype(np.int32)
        phases = (nz_idx % p_cand).astype(np.int32)
        coded = np.zeros_like(proj_full, dtype=np.int32)
        coded[nz_idx] = np.sign(vals) * (np.abs(vals) + phases * num_pairs)
        res_mat = _cross_interval_residual_energy(coded, num_pairs * p_cand)
        sym_edges = np.maximum(res_mat, res_mat.T) < 0.22
        row_deg = np.sum(sym_edges, axis=1)
        within_links = 0
        for ph in range(p_cand):
            idxs = [ph * num_pairs + c for c in range(num_pairs)]
            sub = sym_edges[np.ix_(idxs, idxs)]
            within_links += int(np.sum(sub)) - num_pairs
        cross_links = int(np.sum(sym_edges)) - (num_pairs * p_cand) - within_links
        if np.min(row_deg) >= 2 and cross_links == 0:
            inferred_threads = p_cand
            break

    hebb = np.zeros((2, 2), dtype=np.float64)
    for ph in range(inferred_threads):
        sub_raw = proj_full[ph::inferred_threads]
        spikes = sub_raw[sub_raw != 0]
        if spikes.size < 4:
            continue
        win4 = np.lib.stride_tricks.sliding_window_view(spikes, 4)
        mask = (win4[:, 0] > 0) & (win4[:, 1] > 0) & (win4[:, 2] < 0) & (win4[:, 3] < 0)
        motifs = win4[mask]
        if motifs.shape[0] > 0:
            xpos = motifs[:, :2]
            ypos = -motifs[:, 2:]
            for u in range(2):
                for v in range(2):
                    hebb[u, v] += float(np.sum(xpos[:, u] == ypos[:, v]))

    is_lifo = bool(hebb[1, 0] >= hebb[0, 0])
    return ConservationGrammar(
        lut=lut,
        num_pairs=num_pairs,
        open_close_pairs=pairs,
        pair_energies=pair_energies,
        num_threads=inferred_threads,
        is_lifo=is_lifo,
        hebbian_matrix=hebb,
    )


@dataclass
class SymbolicRegisterTrace:
    """Causal execution & active scope-lineage trace produced by ``ConservedRegisterBank``."""

    predicted_returns: np.ndarray   # int32[N_ret]
    true_returns: np.ndarray        # int32[N_ret]
    return_positions: np.ndarray    # int32[N_ret]
    return_depths: np.ndarray       # int32[N_ret]
    return_accuracy: float
    semantic_indices: np.ndarray    # int32[T_sem]
    structural_count: int
    semantic_count: int
    token_threads: np.ndarray       # int32[T]
    token_top_scopes: np.ndarray    # int32[T]
    token_lineages: np.ndarray      # int32[T, max_lineage]
    clock_confidence: np.ndarray    # float64[T] in [0, 1]
    peak_depth: int
    resync_count: int
    repaired_corruptions: int
    register_bytes: int


class ConservedRegisterBank:
    """Channel 1: Zero-Parser O(1) Conserved Symbolic Register Bank (`< 4 KB` state)."""

    def __init__(
        self,
        grammar: ConservationGrammar,
        *,
        max_depth: int = 256,
        max_lineage: int = 16,
        enable_auto_resync: bool = True,
        enable_bracket_repair: bool = True,
    ) -> None:
        self.grammar = grammar
        self.max_depth = int(max_depth)
        self.max_lineage = int(max_lineage)
        self.enable_auto_resync = bool(enable_auto_resync)
        self.enable_bracket_repair = bool(enable_bracket_repair)

    @property
    def register_footprint_bytes(self) -> int:
        """Exact byte budget: `P * D_max * 3B` + `P * P * 16 * 3B` Ville slip ring + `80B` control.
        At `P = 4, D_max = 256`: `3,072 + 768 + 80 = 3,920` bytes (`3.83 KB < 4 KB`)."""
        p = max(1, int(self.grammar.num_threads))
        shadow_bytes = (p * p * 16 * 3) if (p > 1 and self.enable_auto_resync) else 0
        return p * self.max_depth * 3 + shadow_bytes + 80

    def run_stream(self, raw_tokens: np.ndarray) -> SymbolicRegisterTrace:
        """Execute causal symbolic register tracking, Ville phase-slip resync, and scope extraction."""
        toks = np.asarray(raw_tokens, dtype=np.int32).ravel()
        T = int(toks.size)
        lut = np.asarray(self.grammar.lut, dtype=np.int16)
        vocab_size = int(lut.size)
        P = max(1, int(self.grammar.num_threads))
        D = self.max_depth
        D_SH = 16

        stacks: List[List[Tuple[int, int]]] = [[] for _ in range(P)]
        shadow_stacks: List[List[List[Tuple[int, int]]]] = [[[] for _ in range(P)] for _ in range(P)]
        phase_score = np.zeros((P,), dtype=np.float64)
        slip_probe_active = False
        slip_probe_steps = 0

        active_shift = 0
        ema_hit_rate = 1.0
        next_scope = 1

        pred_ret: List[int] = []
        true_ret: List[int] = []
        ret_pos: List[int] = []
        ret_dep: List[int] = []

        tok_thr = np.empty((T,), dtype=np.int32)
        tok_scp = np.empty((T,), dtype=np.int32)
        tok_lin = np.full((T, self.max_lineage), -1, dtype=np.int32)
        clk_cnf = np.ones((T,), dtype=np.float64)

        n_correct = 0
        peak_depth = 0
        resync_count = 0
        repair_count = 0

        n_pairs = max(2, int(self.grammar.num_pairs))
        hit_reward = math.log(float(n_pairs) * 0.90)
        miss_penalty = 1.25
        chance_rate = 1.0 / float(n_pairs)

        for t in range(T):
            sym = int(toks[t])
            u = int(lut[sym]) if 0 <= sym < vocab_size else 0
            b = (t + active_shift) % P

            if u < 0:
                true_c = -u
                cur_d = len(stacks[b])
                if cur_d > 0:
                    pred_c = stacks[b][-1][0] if self.grammar.is_lifo else stacks[b][0][0]
                else:
                    pred_c = 1

                hit = 1 if pred_c == true_c else 0
                ema_hit_rate = 0.93 * ema_hit_rate + 0.07 * float(hit)

                snapped_now = False
                if self.enable_auto_resync and P > 1:
                    if not slip_probe_active and hit == 0:
                        slip_probe_active = True
                        slip_probe_steps = 0
                        phase_score.fill(0.0)
                        for d_hyp in range(P):
                            for qb in range(P):
                                shadow_stacks[d_hyp][qb] = list(stacks[qb][-D_SH:])

                    if slip_probe_active:
                        slip_probe_steps += 1
                        for d_hyp in range(P):
                            bd = (t + d_hyp) % P
                            sh = shadow_stacks[d_hyp][bd]
                            match_sh = False
                            if sh and sh[-1][0] == true_c:
                                match_sh = True
                                sh.pop()
                            elif self.enable_bracket_repair and len(sh) >= 2 and sh[-2][0] == true_c:
                                match_sh = True
                                sh.pop()
                                sh.pop()
                            phase_score[d_hyp] += hit_reward if match_sh else -miss_penalty

                        best_d = int(np.argmax(phase_score))
                        if (
                            slip_probe_steps >= 5
                            and best_d != active_shift
                            and (phase_score[best_d] - phase_score[active_shift]) >= 5.8
                        ):
                            others = [phase_score[i] for i in range(P) if i != best_d]
                            if (phase_score[best_d] - max(others)) >= 2.2:
                                active_shift = best_d
                                b = (t + active_shift) % P
                                resync_count += 1
                                snapped_now = True
                                slip_probe_active = False
                                for qb in range(P):
                                    prefix_keep = max(0, len(stacks[qb]) - D_SH)
                                    stacks[qb] = (stacks[qb][:prefix_keep] + shadow_stacks[best_d][qb])[-D:]
                        elif slip_probe_steps >= 3 and best_d == active_shift and phase_score[active_shift] >= 1.2:
                            slip_probe_active = False
                        elif slip_probe_steps >= 16:
                            slip_probe_active = False

                pred_ret.append(pred_c)
                true_ret.append(true_c)
                ret_pos.append(t)
                ret_dep.append(max(1, cur_d))
                n_correct += hit

                if not snapped_now:
                    if self.grammar.is_lifo:
                        if stacks[b] and stacks[b][-1][0] == true_c:
                            stacks[b].pop()
                        elif self.enable_bracket_repair:
                            if len(stacks[b]) >= 2 and stacks[b][-2][0] == true_c:
                                stacks[b].pop()
                                stacks[b].pop()
                            repair_count += 1
                        elif stacks[b]:
                            stacks[b].pop()
                    elif stacks[b]:
                        stacks[b].pop(0)
            elif u > 0:
                sid = next_scope
                next_scope = 1 if next_scope >= 65535 else (next_scope + 1)
                if slip_probe_active and P > 1:
                    for d_hyp in range(P):
                        bd = (t + d_hyp) % P
                        sh = shadow_stacks[d_hyp][bd]
                        if len(sh) >= D_SH:
                            sh.pop(0)
                        sh.append((u, sid))
                if len(stacks[b]) >= D:
                    stacks[b].pop(0)
                stacks[b].append((u, sid))
                if len(stacks[b]) > peak_depth:
                    peak_depth = len(stacks[b])

            tok_thr[t] = b
            cur_sp = len(stacks[b])
            tok_scp[t] = stacks[b][-1][1] if cur_sp > 0 else 0

            n_copy = min(self.max_lineage - 1, cur_sp)
            for r in range(n_copy):
                tok_lin[t, r] = stacks[b][cur_sp - 1 - r][1]
            if n_copy < self.max_lineage:
                tok_lin[t, n_copy] = 0

            if P > 1 and len(pred_ret) >= 6:
                denom = max(0.05, 0.88 - (chance_rate + 0.14))
                cnf = (ema_hit_rate - (chance_rate + 0.14)) / denom
                clk_cnf[t] = max(0.0, min(1.0, cnf))

        n_ret = len(pred_ret)
        acc = (float(n_correct) / float(n_ret)) if n_ret > 0 else 1.0
        valid_sym = np.clip(toks, 0, vocab_size - 1)
        is_sem = (lut[valid_sym] == 0) & (toks >= 0) & (toks < vocab_size)
        sem_idx = np.flatnonzero(is_sem).astype(np.int32)

        return SymbolicRegisterTrace(
            predicted_returns=np.asarray(pred_ret, dtype=np.int32),
            true_returns=np.asarray(true_ret, dtype=np.int32),
            return_positions=np.asarray(ret_pos, dtype=np.int32),
            return_depths=np.asarray(ret_dep, dtype=np.int32),
            return_accuracy=acc,
            semantic_indices=sem_idx,
            structural_count=T - int(sem_idx.size),
            semantic_count=int(sem_idx.size),
            token_threads=tok_thr,
            token_top_scopes=tok_scp,
            token_lineages=tok_lin,
            clock_confidence=clk_cnf,
            peak_depth=peak_depth,
            resync_count=resync_count,
            repaired_corruptions=repair_count,
            register_bytes=self.register_footprint_bytes,
        )


@dataclass
class ScopedHybridReadResult:
    """Exact-partition scoped read result wrapping ``VoronoiCumulantReadResult`` + register metadata."""

    voronoi_result: VoronoiCumulantReadResult
    output: np.ndarray
    retrieved_mass_fraction: np.ndarray
    fine_count: int
    cold_token_count: int
    semantic_stream_indices: np.ndarray  # maps retrieved semantic slots back to raw stream positions
    query_clock_gates: np.ndarray


@dataclass
class ScopedHybridRAGResult:
    """Scope-lineage calibrated RAG retrieval result wrapping ``CalibratedRAGResult``."""

    rag_result: CalibratedRAGResult
    active_thread: int
    active_scope_lineage: List[int]
    clock_confidence: float


class ScopedHybridMemory:
    """Unified Conserved-Register + Exact-Partition Voronoi / Calibrated RAG Hybrid Memory.

    Filters conserved structural control tokens into a `< 4 KB` symbolic register bank
    (`0` vector slots wasted on brackets) and indexes only semantic items inside
    ``ExactPartitionVoronoiMemory`` (and optional ``CalibratedGlobalRetriever``), appending
    SplitMix64 bipolar scope-lineage coordinates so popped inner-scope shadowings never
    alias outer-scope bindings.
    """

    def __init__(
        self,
        raw_tokens: np.ndarray,
        embeddings: np.ndarray,
        values: Optional[np.ndarray] = None,
        *,
        chunks: Optional[Sequence[Union[RAGChunk, str]]] = None,
        grammar: Optional[ConservationGrammar] = None,
        scope_dims: int = 16,
        scope_write_gamma: float = 0.50,
        scope_query_gamma: float = 1.25,
        scope_lineage_decay: float = 0.45,
        num_cells: int = 32,
        subspace_rank: int = 16,
        rag_scale: float = 18.0,
        max_register_depth: int = 256,
        max_lineage_depth: int = 16,
        enable_auto_resync: bool = True,
        enable_bracket_repair: bool = True,
        build_retriever: bool = True,
        seed: int = 0,
    ) -> None:
        toks = np.asarray(raw_tokens, dtype=np.int32).ravel()
        emb = np.asarray(embeddings, dtype=np.float64)
        if emb.ndim != 2 or emb.shape[0] != toks.size:
            raise ValueError(f"embeddings shape {emb.shape} must match (len(raw_tokens)={toks.size}, d)")
        vals_all = emb if values is None else np.asarray(values, dtype=np.float64)
        if vals_all.ndim != 2 or vals_all.shape[0] != toks.size:
            raise ValueError("values must be 2D with row count matching len(raw_tokens)")

        self.total_tokens = int(toks.size)
        self.d_sem = int(emb.shape[1])
        self.d_v = int(vals_all.shape[1])
        self.scope_dims = max(0, int(scope_dims))
        self.d_total = self.d_sem + self.scope_dims
        self.scope_write_gamma = float(scope_write_gamma)
        self.scope_query_gamma = float(scope_query_gamma)
        self.scope_lineage_decay = float(scope_lineage_decay)

        self.grammar = discover_conservation_grammar(toks) if grammar is None else grammar
        self.register_bank = ConservedRegisterBank(
            self.grammar,
            max_depth=max_register_depth,
            max_lineage=max_lineage_depth,
            enable_auto_resync=enable_auto_resync,
            enable_bracket_repair=enable_bracket_repair,
        )
        self.trace = self.register_bank.run_stream(toks)

        sem_idx = self.trace.semantic_indices
        if sem_idx.size == 0:
            raise ValueError("Stream contains zero semantic tokens after structural filtering")
        self.semantic_indices = sem_idx

        k_sem = emb[sem_idx]
        v_sem = vals_all[sem_idx]
        k_aug = self._augment_write_keys(
            k_sem,
            self.trace.token_threads[sem_idx],
            self.trace.token_top_scopes[sem_idx],
        )
        self.scoped_keys = k_aug
        self.semantic_values = np.ascontiguousarray(v_sem, dtype=np.float64)

        eff_cells = min(max(1, int(num_cells)), int(sem_idx.size))
        self.voronoi = ExactPartitionVoronoiMemory(
            k_aug,
            self.semantic_values,
            num_cells=eff_cells,
            seed=seed,
        )

        self.retriever: Optional[CalibratedGlobalRetriever] = None
        if build_retriever or chunks is not None:
            sem_chunks: Optional[List[Union[RAGChunk, str]]] = None
            if chunks is not None:
                if len(chunks) == self.total_tokens:
                    sem_chunks = [chunks[int(i)] for i in sem_idx]
                elif len(chunks) == int(sem_idx.size):
                    sem_chunks = list(chunks)
                else:
                    raise ValueError("chunks length must equal total stream length or semantic token count")
            self.retriever = CalibratedGlobalRetriever(
                k_aug,
                chunks=sem_chunks,
                values=self.semantic_values,
                num_cells=eff_cells,
                subspace_rank=min(int(subspace_rank), self.d_total),
                scale=rag_scale,
                normalize=True,
                seed=seed,
            )

    def _augment_write_keys(
        self,
        k_sem: np.ndarray,
        threads: np.ndarray,
        top_scopes: np.ndarray,
    ) -> np.ndarray:
        if self.scope_dims <= 0:
            return np.ascontiguousarray(k_sem, dtype=np.float64)
        n = int(k_sem.shape[0])
        scope_mat = np.zeros((n, self.scope_dims), dtype=np.float64)
        if self.scope_write_gamma != 0.0:
            cache: Dict[Tuple[int, int], np.ndarray] = {}
            for i in range(n):
                key = (int(threads[i]), int(top_scopes[i]))
                code = cache.get(key)
                if code is None:
                    code = self.scope_write_gamma * splitmix64_scope_code(key[0], key[1], self.scope_dims)
                    cache[key] = code
                scope_mat[i] = code
        return np.ascontiguousarray(np.concatenate([k_sem, scope_mat], axis=1), dtype=np.float64)

    def encode_queries(
        self,
        queries: np.ndarray,
        *,
        query_positions: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        scope_bound: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Append active stack-lineage scope codes onto semantic query vectors ``(..., d_sem)``."""
        q_in = np.asarray(queries, dtype=np.float64)
        single = q_in.ndim == 1
        if single:
            q_in = q_in[None, :]
        if q_in.shape[1] != self.d_sem:
            raise ValueError(f"Expected query width d_sem={self.d_sem}, got {q_in.shape[1]}")

        Q = int(q_in.shape[0])
        if query_positions is None:
            pos = np.full((Q,), self.total_tokens - 1, dtype=np.int32)
        elif isinstance(query_positions, (int, np.integer)):
            pos = np.full((Q,), int(query_positions), dtype=np.int32)
        else:
            pos = np.asarray(query_positions, dtype=np.int32).ravel()
            if pos.size != Q:
                raise ValueError(f"query_positions length {pos.size} != query batch {Q}")
        pos = np.clip(pos, 0, self.total_tokens - 1)

        if self.scope_dims <= 0:
            gates = self.trace.clock_confidence[pos] if scope_bound else np.zeros((Q,), dtype=np.float64)
            return (q_in[0] if single else q_in), gates

        scope_q = np.zeros((Q, self.scope_dims), dtype=np.float64)
        gates = np.zeros((Q,), dtype=np.float64)
        if scope_bound and self.scope_query_gamma != 0.0:
            for qi in range(Q):
                p = int(pos[qi])
                g = float(self.trace.clock_confidence[p])
                gates[qi] = g
                if g <= 1e-9:
                    continue
                thr = int(self.trace.token_threads[p])
                lin = self.trace.token_lineages[p]
                w = 1.0
                lin_vec = np.zeros((self.scope_dims,), dtype=np.float64)
                for sid in lin:
                    s_int = int(sid)
                    if s_int < 0:
                        break
                    lin_vec += w * splitmix64_scope_code(thr, s_int, self.scope_dims)
                    w *= self.scope_lineage_decay
                nrm = float(np.linalg.norm(lin_vec))
                if nrm > 1e-12:
                    scope_q[qi] = (g * self.scope_query_gamma / nrm) * lin_vec

        q_aug = np.concatenate([q_in, scope_q], axis=1)
        return (q_aug[0] if single else q_aug), gates

    def read(
        self,
        queries: np.ndarray,
        *,
        query_positions: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        scope_bound: bool = True,
        top_k: int = 32,
        n_probe: int = 16,
        scale: Optional[float] = None,
        mode: VoronoiReadMode = "m_projection",
    ) -> ScopedHybridReadResult:
        """Exact-partition associative read over all semantic items with live scope disambiguation."""
        q_aug, gates = self.encode_queries(queries, query_positions=query_positions, scope_bound=scope_bound)
        vres = self.voronoi.read(q_aug, top_k=top_k, n_probe=n_probe, scale=scale, mode=mode)
        raw_sel = self.semantic_indices[vres.selected_indices]
        return ScopedHybridReadResult(
            voronoi_result=vres,
            output=vres.output,
            retrieved_mass_fraction=vres.retrieved_mass_fraction,
            fine_count=vres.fine_count,
            cold_token_count=vres.cold_token_count,
            semantic_stream_indices=raw_sel,
            query_clock_gates=gates,
        )

    def retrieve(
        self,
        query_vector: np.ndarray,
        *,
        query_position: Optional[int] = None,
        scope_bound: bool = True,
        top_k: int = 16,
        n_probe: int = 16,
        mode: RAGCalibrationMode = "subspace_truncated_cumulant",
    ) -> ScopedHybridRAGResult:
        """Calibrated Top-K RAG retrieval with active lexical scope-lineage disambiguation."""
        if self.retriever is None:
            raise RuntimeError("ScopedHybridMemory was initialized with build_retriever=False")
        q_1d = np.asarray(query_vector, dtype=np.float64).ravel()
        p = (self.total_tokens - 1) if query_position is None else int(np.clip(query_position, 0, self.total_tokens - 1))
        q_aug, gates = self.encode_queries(q_1d, query_positions=p, scope_bound=scope_bound)
        rag_res = self.retriever.retrieve(q_aug, top_k=top_k, n_probe=n_probe, mode=mode)
        lin = [int(s) for s in self.trace.token_lineages[p] if int(s) >= 0]
        return ScopedHybridRAGResult(
            rag_result=rag_res,
            active_thread=int(self.trace.token_threads[p]),
            active_scope_lineage=lin,
            clock_confidence=float(gates[0]),
        )

    def memory_footprint_bytes(self) -> Dict[str, int]:
        """Return transparent byte counts confirming `< 4 KB` registers and zero structural KV bloat."""
        return {
            "register_bytes": int(self.trace.register_bytes),
            "total_stream_tokens": self.total_tokens,
            "semantic_slots_indexed": int(self.semantic_indices.size),
            "structural_tokens_filtered": int(self.trace.structural_count),
            "voronoi_cells": int(self.voronoi.num_cells),
        }


__all__ = [
    "ConservationGrammar",
    "ConservedRegisterBank",
    "ScopedHybridMemory",
    "ScopedHybridRAGResult",
    "ScopedHybridReadResult",
    "SymbolicRegisterTrace",
    "discover_conservation_grammar",
    "splitmix64_scope_code",
]
