"""Vectorized zero-softmax associative read rules and signed antipodal valence geometry.

All operations are implemented in pure vectorized NumPy with zero Python loops
over memory slots.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

READ_RULES = ("kwta", "relu2", "tropical", "softmax")

_RULE_ALIASES = {
    "kwta": "kwta",
    "kwta_lateral_inhibition": "kwta",
    "relu2": "relu2",
    "relu2_norm": "relu2",
    "tropical": "tropical",
    "tropical_max": "tropical",
    "softmax": "softmax",
}


def canonical_rule(rule: str) -> str:
    """Normalize read-rule aliases to canonical names."""
    key = str(rule).strip().lower()
    if key not in _RULE_ALIASES:
        raise ValueError(f"Unknown read rule {rule!r}; expected one of {READ_RULES}")
    return _RULE_ALIASES[key]


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Return L2-normalized float32 array without dividing by zero."""
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(norms, np.float32(eps))


def fwht_last_dim(x: np.ndarray) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (power-of-2)."""
    arr = np.asarray(x, dtype=np.float32)
    d = int(arr.shape[-1])
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"fwht_last_dim requires power-of-2 last dim, got {d}")
    out = arr.reshape(-1, d).copy()
    h = 1
    while h < d:
        view = out.reshape(-1, d // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :]
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h *= 2
    out *= np.float32(1.0 / math.sqrt(float(d)))
    return out.reshape(arr.shape)


def gini_index(
    weights: np.ndarray,
    *,
    total_slots: int | None = None,
    residual_mass: np.ndarray | float | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute exact attention/retrieval sparsity Gini index in [0, 1].

    A value of 0.0 denotes perfectly uniform weights; values approaching 1.0
    denote maximally sparse retrieval. Supports both dense weight arrays ``(..., N)``
    and sparse top-k weight arrays when ``total_slots > weights.shape[-1]``.
    When ``residual_mass`` is provided (e.g., softmax tail mass omitted from top-k),
    that tail mass is accounted for across the ``total_slots - k`` remaining slots
    so diluted distributions never report inflated sparsity.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return 0.0
    if w.ndim == 1:
        w = w[None, :]
    w = np.maximum(w, 0.0)
    b, k = int(w.shape[0]), int(w.shape[-1])
    n = int(total_slots) if (total_slots is not None and total_slots > k) else k
    if n <= 1:
        return 0.0
    w_sorted = np.sort(w, axis=-1)
    m_tail = n - k
    ranks_top = np.arange(m_tail + 1, n + 1, dtype=np.float64)[None, :]
    coeff_top = 2.0 * ranks_top - float(n) - 1.0
    num = np.sum(coeff_top * w_sorted, axis=-1)
    total_mass = np.sum(w_sorted, axis=-1)
    if m_tail > 0 and residual_mass is not None:
        rem = np.broadcast_to(np.maximum(np.asarray(residual_mass, dtype=np.float64), 0.0), (b,))
        # Uniform tail over m_tail slots at ranks 1..m_tail: sum(2*r - n - 1) = m_tail * (m_tail - n) = -m_tail * k
        # Tail contribution per slot is rem / m_tail -> exact sum = rem * (m_tail - n) = -k * rem
        num = num + rem * float(m_tail - n)
        total_mass = total_mass + rem
    den = np.maximum(float(n) * total_mass, eps)
    return float(np.clip(np.mean(num / den), 0.0, 1.0))


class AntipodalValenceEncoder:
    """Analytical signed valence geometry on an exact orthonormal semicircle.

    Maps scalar signed valence ``v in [-1, +1]`` to:
      - Angle ``theta(v) = pi * (v + 1) / 2`` (``-1 -> 0``, ``0 -> pi/2``, ``+1 -> pi``)
      - Biological V-shaped salience norm ``||e(v)|| = 1 + |v| in [1, 2]``
      - Direction ``cos(theta) * u_neg + sin(theta) * u_neu``

    Opposite valences (``+1`` verified/support vs ``-1`` hazard/contradiction) are
    strictly antipodal (``cos = -1``), while neutral (``0``) is orthogonal (``cos = 0``).
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        seed: int = 42,
        salience_only: bool = False,
        u_neg: np.ndarray | None = None,
        u_neu: np.ndarray | None = None,
    ) -> None:
        if embed_dim < 2:
            raise ValueError(f"embed_dim must be >= 2, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.salience_only = bool(salience_only)
        if u_neg is not None and u_neu is not None:
            self.u_neg = np.asarray(u_neg, dtype=np.float32).reshape(self.embed_dim)
            self.u_neu = np.asarray(u_neu, dtype=np.float32).reshape(self.embed_dim)
        else:
            rng = np.random.default_rng(int(seed))
            q, _ = np.linalg.qr(rng.standard_normal((self.embed_dim, 2)).astype(np.float64))
            self.u_neg = q[:, 0].astype(np.float32)
            self.u_neu = q[:, 1].astype(np.float32)

    def encode(self, valence: float | np.ndarray) -> np.ndarray:
        """Encode scalar or array valence ``(...) -> (..., embed_dim)``."""
        v = np.clip(np.asarray(valence, dtype=np.float32), -1.0, 1.0)
        v_eff = np.abs(v) if self.salience_only else v
        theta = np.float32(0.5 * math.pi) * (v_eff + np.float32(1.0))
        salience_norm = np.float32(1.0) + np.abs(v)
        unit_dir = np.cos(theta)[..., None] * self.u_neg + np.sin(theta)[..., None] * self.u_neu
        return (salience_norm[..., None] * unit_dir).astype(np.float32, copy=False)


def _topk_indices_and_scores(scores_2d: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact sorted top-k ``(top_scores, top_indices)`` in O(N) via argpartition."""
    b, n = scores_2d.shape
    k_eff = min(max(1, int(k)), n)
    if k_eff == n:
        order = np.argsort(-scores_2d, axis=-1, kind="stable")
        top_idx = order[:, :k_eff]
        top_s = np.take_along_axis(scores_2d, top_idx, axis=-1)
        return top_s, top_idx

    part = np.argpartition(-scores_2d, kth=k_eff - 1, axis=-1)[:, :k_eff]
    part_s = np.take_along_axis(scores_2d, part, axis=-1)
    local_order = np.argsort(-part_s, axis=-1, kind="stable")
    top_idx = np.take_along_axis(part, local_order, axis=-1)
    top_s = np.take_along_axis(part_s, local_order, axis=-1)
    return top_s, top_idx


def zero_softmax_read_sparse(
    scores: np.ndarray,
    values: np.ndarray,
    *,
    rule: str = "kwta",
    top_k: int = 2,
    tau: float = 0.55,
    margin: float = 0.08,
    temperature: float = 0.12,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast sparse-output zero-softmax read without allocating dense `(B, N)` weights.

    Args:
        scores: Similarity scores `(N,)` or `(B, N)`.
        values: Value matrix `(N, D)`.
        rule: One of ``"kwta"``, ``"relu2"``, ``"tropical"``, ``"softmax"``.
        top_k: Maximum winners to retain/report.
        tau: Minimum similarity threshold to fire (ignored for ``"softmax"``).
        margin: Minimum gap above the runner-up noise ceiling (ignored for ``"softmax"``).
        temperature: Temperature for ``"softmax"`` baseline.
        eps: Numerical epsilon.

    Returns:
        ``(out, fired, top_weights, top_indices, top_scores)`` where:
          - ``out``: ``(B, D)`` (or ``(D,)`` if 1D input) retrieved vectors (exact 0 when silent)
          - ``fired``: ``(B,)`` bool mask indicating whether retrieval fired
          - ``top_weights``: ``(B, K)`` sparse normalized weights for top-K slots
          - ``top_indices``: ``(B, K)`` slot indices in ``[0, N)``
          - ``top_scores``: ``(B, K)`` similarity scores of top-K slots
    """
    rule_c = canonical_rule(rule)
    s_in = np.asarray(scores, dtype=np.float32)
    v_in = np.asarray(values, dtype=np.float32)
    squeeze_1d = s_in.ndim == 1
    s2 = s_in[None, :] if squeeze_1d else s_in.reshape(-1, s_in.shape[-1])
    b, n = s2.shape
    d = int(v_in.shape[-1])
    k_eff = min(max(1, int(top_k)), n) if n > 0 else 0

    if n == 0 or b == 0:
        out = np.zeros((b, d), dtype=np.float32)
        fired = np.zeros((b,), dtype=bool)
        tw = np.zeros((b, k_eff), dtype=np.float32)
        ti = np.full((b, k_eff), -1, dtype=np.int64)
        ts = np.zeros((b, k_eff), dtype=np.float32)
        if squeeze_1d:
            return out[0], fired[0], tw[0], ti[0], ts[0]
        return out, fired, tw, ti, ts

    if rule_c == "softmax":
        s_max = np.max(s2, axis=-1, keepdims=True)
        fired = np.isfinite(s_max[:, 0]) & (s_max[:, 0] > -1e8)
        safe_s = np.where(fired[:, None], s2 - np.where(fired[:, None], s_max, 0.0), -1e9)
        ex = np.exp(np.clip(safe_s / max(float(temperature), 1e-4), -60.0, 0.0))
        ex = np.where(fired[:, None], ex, 0.0)
        denom = np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(eps))
        w_full = ex / denom
        out = (w_full @ v_in).astype(np.float32, copy=False)
        top_w, top_idx = _topk_indices_and_scores(w_full, k_eff)
        top_s = np.take_along_axis(s2, top_idx, axis=-1)
    elif rule_c == "kwta":
        k_plus = min(k_eff + 1, n)
        top_s_all, top_idx_all = _topk_indices_and_scores(s2, k_plus)
        win_s = top_s_all[:, :k_eff]
        top_idx = top_idx_all[:, :k_eff]
        runner_up = (
            np.maximum(top_s_all[:, k_eff], np.float32(0.0))
            if k_plus > k_eff
            else np.zeros((b,), dtype=np.float32)
        )
        floor = np.maximum(runner_up, np.float32(tau))[:, None]
        inhib = np.maximum(np.float32(0.0), win_s - floor)
        denom = np.sum(inhib, axis=-1, keepdims=True)
        fired = (
            (win_s[:, 0] >= np.float32(tau))
            & ((win_s[:, 0] - runner_up) >= np.float32(margin))
            & (denom[:, 0] > np.float32(eps))
        )
        top_w = np.where(fired[:, None], inhib / np.maximum(denom, np.float32(eps)), np.float32(0.0))
        top_s = win_s
        # Sparse gather-weighted sum: O(B * K * D) with zero Python einsum planner overhead
        gathered = v_in[top_idx]  # (B, K, D)
        out = np.sum(top_w[:, :, None] * gathered, axis=1, dtype=np.float32)
    elif rule_c == "relu2":
        act = np.maximum(np.float32(0.0), s2 - np.float32(tau))
        act *= act
        denom = np.sum(act, axis=-1, keepdims=True)
        fired = denom[:, 0] > np.float32(eps)
        k_plus = min(k_eff + 1, n)
        top_s_all, top_idx_all = _topk_indices_and_scores(s2, k_plus)
        if margin > 0.0 and n > 1:
            runner_up = (
                np.maximum(top_s_all[:, k_eff], np.float32(0.0))
                if k_plus > k_eff
                else np.zeros((b,), dtype=np.float32)
            )
            fired = fired & ((top_s_all[:, 0] - runner_up) >= np.float32(margin))
        top_idx = top_idx_all[:, :k_eff]
        top_s = top_s_all[:, :k_eff]
        inv_denom = np.where(fired[:, None], np.float32(1.0) / np.maximum(denom, np.float32(eps)), np.float32(0.0))
        top_w = np.take_along_axis(act, top_idx, axis=-1) * inv_denom
        # Fast sparse path when few slots are above tau (common case for zero-softmax!)
        nz_mask = act > np.float32(0.0)
        nz_total = int(np.count_nonzero(nz_mask))
        if nz_total == 0:
            out = np.zeros((b, d), dtype=np.float32)
        elif nz_total <= max(64, b * 16):
            out = np.zeros((b, d), dtype=np.float32)
            rows, cols = np.nonzero(nz_mask)
            w_vals = act[rows, cols] * inv_denom[rows, 0]
            contrib = w_vals[:, None] * v_in[cols]
            np.add.at(out, rows, contrib)
        else:
            w_full = act * inv_denom
            out = (w_full @ v_in).astype(np.float32, copy=False)
    else:  # tropical (winner-take-all)
        k_plus = min(max(2, k_eff), n)
        top_s_all, top_idx_all = _topk_indices_and_scores(s2, k_plus)
        s1 = top_s_all[:, 0]
        s2_runner = np.maximum(top_s_all[:, 1], np.float32(0.0)) if k_plus > 1 else np.zeros((b,), dtype=np.float32)
        fired = (s1 >= np.float32(tau)) & ((s1 - s2_runner) >= np.float32(margin))
        top_idx = top_idx_all[:, :k_eff]
        top_s = top_s_all[:, :k_eff]
        top_w = np.zeros((b, k_eff), dtype=np.float32)
        top_w[:, 0] = fired.astype(np.float32)
        out = np.where(fired[:, None], v_in[top_idx[:, 0]], np.float32(0.0)).astype(np.float32, copy=False)

    if squeeze_1d:
        return out[0], fired[0], top_w[0], top_idx[0], top_s[0]
    return out, fired, top_w, top_idx, top_s


def zero_softmax_read(
    scores: np.ndarray,
    values: np.ndarray,
    *,
    rule: str = "kwta",
    top_k: int = 2,
    tau: float = 0.55,
    margin: float = 0.08,
    temperature: float = 0.12,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense-weight convenience wrapper returning ``(out, weights, fired)``.

    Use :func:`zero_softmax_read_sparse` for large ``N`` (65K+ slots) to avoid
    allocating dense ``(B, N)`` weight matrices.
    """
    rule_c = canonical_rule(rule)
    s_in = np.asarray(scores, dtype=np.float32)
    v_in = np.asarray(values, dtype=np.float32)
    squeeze_1d = s_in.ndim == 1
    s2 = s_in[None, :] if squeeze_1d else s_in.reshape(-1, s_in.shape[-1])
    b, n = s2.shape
    if n == 0 or b == 0:
        out = np.zeros((b, v_in.shape[-1]), dtype=np.float32)
        w = np.zeros((b, n), dtype=np.float32)
        fired = np.zeros((b,), dtype=bool)
        return (out[0], w[0], fired[0]) if squeeze_1d else (out, w, fired)

    if rule_c == "softmax":
        s_max = np.max(s2, axis=-1, keepdims=True)
        fired = np.isfinite(s_max[:, 0]) & (s_max[:, 0] > -1e8)
        safe_s = np.where(fired[:, None], s2 - np.where(fired[:, None], s_max, 0.0), -1e9)
        ex = np.exp(np.clip(safe_s / max(float(temperature), 1e-4), -60.0, 0.0))
        ex = np.where(fired[:, None], ex, 0.0)
        w = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(eps))
        out = (w @ v_in).astype(np.float32, copy=False)
    elif rule_c == "relu2":
        act = np.maximum(np.float32(0.0), s2 - np.float32(tau)) ** 2
        denom = np.sum(act, axis=-1, keepdims=True)
        fired = denom[:, 0] > np.float32(eps)
        if margin > 0.0 and n > 1:
            k_plus = min(max(1, int(top_k)) + 1, n)
            ts, _ = _topk_indices_and_scores(s2, k_plus)
            ru = np.maximum(ts[:, -1], np.float32(0.0)) if k_plus > int(top_k) else np.zeros((b,), dtype=np.float32)
            fired = fired & ((ts[:, 0] - ru) >= np.float32(margin))
        w = np.where(fired[:, None], act / np.maximum(denom, np.float32(eps)), np.float32(0.0))
        out = (w @ v_in).astype(np.float32, copy=False)
    else:
        out, fired, top_w, top_idx, _ = zero_softmax_read_sparse(
            s2,
            v_in,
            rule=rule_c,
            top_k=top_k,
            tau=tau,
            margin=margin,
            temperature=temperature,
            eps=eps,
        )
        w = np.zeros((b, n), dtype=np.float32)
        rows = np.arange(b)[:, None]
        w[rows, top_idx] = top_w

    if squeeze_1d:
        return out[0], w[0], fired[0]
    return out, w, fired


__all__ = [
    "AntipodalValenceEncoder",
    "READ_RULES",
    "canonical_rule",
    "fwht_last_dim",
    "gini_index",
    "l2_normalize",
    "zero_softmax_read",
    "zero_softmax_read_sparse",
]
