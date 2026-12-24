"""Verified-vs-Speculative Within-Class Scatter Rolling Memory (pure NumPy).

Promotes the replay-free, fixed-budget continual episodic classifier architecture
from our continual intent-stream experiments into a zero-PyTorch, MIT-clean library
component with three provable guarantees:

1. **Order-Invariant Exact Parallel Covariance Merging**:
   Verified observations update raw class sums, counts, global mean, and pooled
   centered scatter via Chan's parallel covariance identity. Subtracting the
   between-class scatter yields the exact within-class scatter matrix ``H``
   (automatically falling back to total scatter when no class has repeated
   examples), which is order-invariant in exact arithmetic and requires storing
   zero raw examples.

2. **Strict Separation of Verified Geometry from Speculative Guesses**:
   Unlabeled/speculative associations accumulate in an isolated shadow buffer
   ``delta`` + ``pseudo`` that never touches the verified sums ``base`` or the
   Cholesky metric factor ``L``. Multiple speculative-influence experts
   ``scale = (0.0, 0.25, 1.0, 4.0)`` share one linear solve (commuting with
   addition before normalization), and the ``scale = 0.0`` verified-only expert
   is strictly invariant to arbitrary speculative corruption.

3. **Exact ``log(K)``-Regret Bayesian Mixture Trust Control**:
   On verified feedback batches, sequential log-evidence updates maintain posterior
   weights across the ``K`` speculative-strength experts whose cumulative
   sequential log-loss exceeds the best fixed expert in hindsight by at most
   ``log(K)`` nats by exact telescoping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x - _logsumexp(x, axis=axis, keepdims=True)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _solve_lower_triangular(L: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Solve ``L @ X = B`` for lower-triangular ``L`` using pure NumPy."""
    # Exact forward-substitution via scipy if installed, else clean NumPy solve.
    try:
        from scipy.linalg import solve_triangular  # type: ignore

        return solve_triangular(L, B, lower=True, check_finite=False)
    except Exception:
        return np.linalg.solve(L, B)


def margin_speculative_writer(
    queries_unit: np.ndarray,
    verified_unit: np.ndarray,
    verified_counts: np.ndarray,
    *,
    min_margin: float = 0.05,
    weight_scale: float = 0.125,
    squared: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Parameter-free top-1 margin speculative writer.

    Args:
        queries_unit: ``(N, D)`` whitened unit-norm query vectors.
        verified_unit: ``(C, D)`` whitened unit-norm verified class prototypes.
        verified_counts: ``(C,)`` verified class counts (unused by margin rule).
        min_margin: Minimum top-1 minus top-2 cosine margin required to write.
        weight_scale: Multiplier on accepted writes (default ``1/8``).
        squared: If True, weight accepted writes by ``max(0, margin - min_margin)^2``
            instead of constant ``weight_scale``.

    Returns:
        ``(top_ids, weights)`` each of shape ``(N,)``.
    """
    _ = verified_counts
    sims = queries_unit @ verified_unit.T  # (N, C)
    n_classes = sims.shape[1]
    top_ids = np.argmax(sims, axis=1)
    if n_classes == 1:
        margins = sims[:, 0]
    else:
        part = np.partition(sims, -2, axis=1)
        margins = part[:, -1] - part[:, -2]
    excess = np.maximum(0.0, margins - float(min_margin))
    if squared:
        weights = excess * excess
    else:
        weights = np.where(margins > float(min_margin), float(weight_scale), 0.0)
    return top_ids.astype(np.int64), weights.astype(np.float64)


SpeculativeWriterFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class RollingMemoryStats:
    """Compact telemetry for persistent memory footprint and trust posterior."""

    num_classes: int
    dim: int
    total_verified: int
    total_speculative_mass: float
    packed_bytes: int
    within_scatter_active: bool
    expert_scales: Tuple[float, ...]
    posterior_weights: Tuple[float, ...]


@dataclass(frozen=True)
class FeedbackScoreReport:
    """Exact sequential log-loss accounting on a verified feedback block."""

    expert_log_likelihoods: Tuple[float, ...]
    mixture_log_likelihood: float
    best_expert_log_likelihood: float
    regret_nats: float
    posterior_weights: Tuple[float, ...]


class VerifiedSpeculativeRollingMemory:
    """Replay-free, fixed-budget continual classifier separating verified and speculative memory.

    Stores:
      - ``base``: verified raw class sums ``(C, D)``
      - ``delta``: speculative raw class sums ``(C, D)``
      - ``mass`` / ``pseudo``: verified integer counts and speculative masses ``(C,)``
      - ``center``: global verified mean ``(D,)``
      - ``scatter_tril``: packed lower triangle of verified centered scatter ``(D*(D+1)//2,)``
      - ``log_prior``: Bayesian log-weights over speculative scale experts ``(K,)``

    Zero raw training examples are retained after ``enroll`` or ``update``.
    """

    def __init__(
        self,
        num_classes: int,
        dim: int,
        *,
        within: bool = True,
        scales: Sequence[float] = (0.0, 0.25, 1.0, 4.0),
        logit_scale: float = 20.0,
        reg_scale: float = 1.0,
        compact_fp16: bool = False,
        writer: Optional[SpeculativeWriterFn] = None,
    ) -> None:
        if num_classes < 1:
            raise ValueError("num_classes must be >= 1")
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if not scales or any(float(s) < 0.0 for s in scales):
            raise ValueError("scales must be a non-empty sequence of nonnegative floats")

        self.num_classes = int(num_classes)
        self.dim = int(dim)
        self.within = bool(within)
        self.scales = np.asarray([float(s) for s in scales], dtype=np.float64)
        self.logit_scale = float(logit_scale)
        self.reg_scale = float(reg_scale)
        self.compact_fp16 = bool(compact_fp16)
        self.writer: SpeculativeWriterFn = writer or margin_speculative_writer

        self._tril_i, self._tril_j = np.tril_indices(self.dim)
        store_dtype = np.float16 if self.compact_fp16 else np.float64

        self.base = np.zeros((self.num_classes, self.dim), dtype=store_dtype)
        self.delta = np.zeros((self.num_classes, self.dim), dtype=store_dtype)
        self.mass = np.zeros((self.num_classes,), dtype=np.float64)
        self.pseudo = np.zeros((self.num_classes,), dtype=np.float64)
        self.center = np.zeros((self.dim,), dtype=np.float64)
        self.scatter_tril = np.zeros((self._tril_i.size,), dtype=store_dtype)
        self.log_prior = np.full(
            (self.scales.size,), -np.log(float(self.scales.size)), dtype=np.float64
        )
        self.ready = False

    def packed_bytes(self, *, as_fp16_deployment: bool = True) -> int:
        """Return exact persistent numeric footprint in bytes (excluding labels/encoder)."""
        if as_fp16_deployment:
            # 2 * (C, D) fp16 sums + packed fp16 lower triangle + C int32 counts
            # + C fp32 pseudo + D fp32 center + K fp64 log_prior + K fp32 scales
            c, d, k = self.num_classes, self.dim, self.scales.size
            tril = d * (d + 1) // 2
            return 2 * c * d * 2 + tril * 2 + c * 4 + c * 4 + d * 4 + k * 8 + k * 4
        return int(
            self.base.nbytes
            + self.delta.nbytes
            + self.mass.nbytes
            + self.pseudo.nbytes
            + self.center.nbytes
            + self.scatter_tril.nbytes
            + self.log_prior.nbytes
            + self.scales.nbytes
        )

    def _merge_verified(self, x: np.ndarray, labels: np.ndarray) -> None:
        """Exact order-invariant Chan parallel covariance + raw sum merge."""
        x64 = np.asarray(x, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if x64.ndim != 2 or x64.shape[1] != self.dim:
            raise ValueError(f"Expected x shape (N, {self.dim}), got {x64.shape}")
        if y.ndim != 1 or y.shape[0] != x64.shape[0]:
            raise ValueError("labels must be 1D with length matching x")
        if not np.all(np.isfinite(x64)):
            raise ValueError("verified inputs must be finite")
        if np.any((y < 0) | (y >= self.num_classes)):
            raise ValueError("labels out of [0, num_classes)")

        b = float(x64.shape[0])
        if b == 0.0:
            return
        a = float(np.sum(self.mass))
        mu_b = np.mean(x64, axis=0)
        z = x64 - mu_b
        diff = mu_b - self.center
        g_add = z.T @ z
        if a > 0.0:
            g_add = g_add + (a * b / (a + b)) * np.outer(diff, diff)
            self.center = self.center + diff * (b / (a + b))
        else:
            self.center = mu_b.copy()

        updated_tril = self.scatter_tril.astype(np.float64) + g_add[self._tril_i, self._tril_j]
        self.scatter_tril = updated_tril.astype(self.scatter_tril.dtype)

        base64 = self.base.astype(np.float64)
        np.add.at(base64, y, x64)
        self.base = base64.astype(self.base.dtype)
        np.add.at(self.mass, y, 1.0)

    def enroll(self, x: np.ndarray, labels: np.ndarray) -> "VerifiedSpeculativeRollingMemory":
        """Initialize memory with labeled seed examples (at least one per class)."""
        if self.ready:
            raise ValueError("memory is already enrolled")
        x64 = np.asarray(x, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        counts = np.bincount(y, minlength=self.num_classes)
        if y.size == 0 or np.any(counts[: self.num_classes] <= 0):
            raise ValueError("enroll requires at least one verified example per class")
        self._merge_verified(x64, y)
        self.log_prior = np.full(
            (self.scales.size,), -np.log(float(self.scales.size)), dtype=np.float64
        )
        self.ready = True
        return self

    def _compute_cholesky(self) -> Tuple[np.ndarray, bool]:
        d = self.dim
        g = np.empty((d, d), dtype=np.float64)
        vals = self.scatter_tril.astype(np.float64)
        g[self._tril_i, self._tril_j] = vals
        g[self._tril_j, self._tril_i] = vals

        diag_mean = float(np.mean(np.diag(g)))
        reg = self.reg_scale * max(diag_mean, 0.0) + 1e-8
        g_work = g.copy()
        g_work[np.diag_indices(d)] += reg

        total_n = float(np.sum(self.mass))
        has_repeats = total_n > float(self.num_classes)
        within_active = bool(self.within and has_repeats)
        if within_active:
            base_c = self.base.astype(np.float64) - np.outer(self.mass, self.center)
            between = base_c.T @ (base_c / np.maximum(self.mass[:, None], 1.0))
            g_within = g_work - between
            # Symmetrize and guarantee positive definiteness under fp16 rounding.
            g_within = 0.5 * (g_within + g_within.T)
            try:
                L = np.linalg.cholesky(g_within)
                return L, True
            except np.linalg.LinAlgError:
                # Minimal jitter fallback if fp16 rounding broke PD slightly.
                min_eig = float(np.min(np.linalg.eigvalsh(g_within)))
                g_within[np.diag_indices(d)] += abs(min_eig) + 1e-6 * reg
                return np.linalg.cholesky(g_within), True

        g_work = 0.5 * (g_work + g_work.T)
        return np.linalg.cholesky(g_work), False

    def _transform(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x64 = np.asarray(x, dtype=np.float64)
        if x64.ndim != 2 or x64.shape[1] != self.dim:
            raise ValueError(f"Expected x shape (N, {self.dim}), got {x64.shape}")
        L, _ = self._compute_cholesky()
        base_c = self.base.astype(np.float64) - np.outer(self.mass, self.center)
        delta_c = self.delta.astype(np.float64) - np.outer(self.pseudo, self.center)
        q_c = x64 - self.center[None, :]
        stacked = np.vstack([base_c, delta_c, q_c])  # (2C + N, D)
        solved = _solve_lower_triangular(L, stacked.T).T
        c = self.num_classes
        return solved[:c], solved[c : 2 * c], _l2_normalize(solved[2 * c :])

    def expert_log_probs(self, x: np.ndarray) -> np.ndarray:
        """Return log-probabilities of shape ``(K, N, C)`` across all ``K`` scale experts."""
        if not self.ready:
            raise ValueError("enroll first")
        base_w, delta_w, q_unit = self._transform(x)
        # Shared linear solve commutes with additive speculative strength before normalization.
        h = base_w[None, :, :] + self.scales[:, None, None] * delta_w[None, :, :]  # (K, C, D)
        h_unit = _l2_normalize(h)
        logits = self.logit_scale * np.einsum("nd,kcd->knc", q_unit, h_unit, optimize=True)
        return _log_softmax(logits, axis=-1)

    def predict_proba(self, x: np.ndarray, *, verified_only: bool = False) -> np.ndarray:
        """Return class probability predictions of shape ``(N, C)``."""
        logp = self.expert_log_probs(x)  # (K, N, C)
        if verified_only:
            zero_idxs = np.where(self.scales == 0.0)[0]
            if zero_idxs.size == 0:
                raise ValueError("No scale=0.0 verified-only expert configured")
            return np.exp(logp[int(zero_idxs[0])])
        weights = _softmax(self.log_prior, axis=-1)  # (K,)
        return np.einsum("k,knc->nc", weights, np.exp(logp), optimize=True)

    def predict(self, x: np.ndarray, *, verified_only: bool = False) -> np.ndarray:
        """Return top-1 predicted class indices of shape ``(N,)``."""
        return np.argmax(self.predict_proba(x, verified_only=verified_only), axis=-1)

    def update(
        self,
        unlabeled: Optional[np.ndarray] = None,
        *,
        checked: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        gain: float = 1.0,
    ) -> Optional[FeedbackScoreReport]:
        """Update memory with optional unlabeled queries and optional verified feedback.

        Verified feedback is scored *before* merging into the verified state so the
        Bayesian mixture log-loss bound ``<= min_k L_k + log(K)`` holds strictly.
        Unlabeled inputs never modify verified sums ``base``, ``mass``, or the metric.
        """
        if not self.ready:
            raise ValueError("enroll first")
        if (checked is None) != (labels is None):
            raise ValueError("provide both checked inputs and labels")

        report: Optional[FeedbackScoreReport] = None
        if checked is not None and len(checked) > 0:
            y = np.asarray(labels, dtype=np.int64)
            logp = self.expert_log_probs(checked)  # (K, M, C)
            m = y.shape[0]
            lp = logp[:, np.arange(m), y]  # (K, M)
            # Exact sequential Bayesian telescoping across the M feedback events.
            cumsum = np.cumsum(lp, axis=1)  # (K, M)
            joint = self.log_prior[:, None] + cumsum  # (K, M)
            totals = _logsumexp(joint, axis=0)  # (M,)
            init_total = float(_logsumexp(self.log_prior, axis=0))
            seq_ll = float(totals[-1] - init_total)
            expert_lls = np.sum(lp, axis=1)
            self.log_prior = _log_softmax(joint[:, -1], axis=0)
            best_ll = float(np.max(expert_lls))
            report = FeedbackScoreReport(
                expert_log_likelihoods=tuple(float(v) for v in expert_lls),
                mixture_log_likelihood=seq_ll,
                best_expert_log_likelihood=best_ll,
                regret_nats=float(best_ll - seq_ll),
                posterior_weights=tuple(float(w) for w in _softmax(self.log_prior, axis=0)),
            )

        if unlabeled is not None and len(unlabeled) > 0 and float(gain) != 0.0:
            x_u = np.asarray(unlabeled, dtype=np.float64)
            base_w, _, z_u = self._transform(x_u)
            proto_unit = _l2_normalize(base_w)
            ids, weights = self.writer(z_u, proto_unit, self.mass.copy())
            w_eff = np.maximum(0.0, np.asarray(weights, dtype=np.float64)) * float(gain)
            delta64 = self.delta.astype(np.float64)
            np.add.at(delta64, ids, w_eff[:, None] * x_u)
            self.delta = delta64.astype(self.delta.dtype)
            np.add.at(self.pseudo, ids, w_eff)

        if checked is not None and len(checked) > 0:
            self._merge_verified(checked, labels)  # type: ignore[arg-type]

        return report

    def reset_speculative(self) -> None:
        """Zero out all speculative memory while leaving verified state intact."""
        self.delta.fill(0)
        self.pseudo.fill(0.0)
        self.log_prior = np.full(
            (self.scales.size,), -np.log(float(self.scales.size)), dtype=np.float64
        )

    def stats(self) -> RollingMemoryStats:
        _, within_active = self._compute_cholesky() if self.ready else (None, False)
        return RollingMemoryStats(
            num_classes=self.num_classes,
            dim=self.dim,
            total_verified=int(np.sum(self.mass)),
            total_speculative_mass=float(np.sum(self.pseudo)),
            packed_bytes=self.packed_bytes(as_fp16_deployment=True),
            within_scatter_active=within_active,
            expert_scales=tuple(float(s) for s in self.scales),
            posterior_weights=tuple(float(w) for w in _softmax(self.log_prior, axis=0)),
        )

    def state_dict(self) -> Dict[str, np.ndarray]:
        """Return a serializable copy of the persistent numeric state."""
        return {
            "base": self.base.copy(),
            "delta": self.delta.copy(),
            "mass": self.mass.copy(),
            "pseudo": self.pseudo.copy(),
            "center": self.center.copy(),
            "scatter_tril": self.scatter_tril.copy(),
            "scales": self.scales.copy(),
            "log_prior": self.log_prior.copy(),
            "ready": np.asarray([int(self.ready)], dtype=np.int8),
        }

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> "VerifiedSpeculativeRollingMemory":
        """Restore persistent numeric state from ``state_dict()``."""
        self.base = np.asarray(state["base"]).copy()
        self.delta = np.asarray(state["delta"]).copy()
        self.mass = np.asarray(state["mass"], dtype=np.float64).copy()
        self.pseudo = np.asarray(state["pseudo"], dtype=np.float64).copy()
        self.center = np.asarray(state["center"], dtype=np.float64).copy()
        self.scatter_tril = np.asarray(state["scatter_tril"]).copy()
        self.scales = np.asarray(state["scales"], dtype=np.float64).copy()
        self.log_prior = np.asarray(state["log_prior"], dtype=np.float64).copy()
        self.ready = bool(int(np.asarray(state["ready"]).reshape(-1)[0]))
        return self
