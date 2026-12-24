"""Optional PyTorch drop-in module for differentiable zero-softmax associative memory.

Import this module only when PyTorch is installed (``pip install 'crystal-memory[torch]'``).
Core ``crystal-memory`` never imports PyTorch at module load.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch import Tensor
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "crystal_memory.torch_bridge requires PyTorch. Install with: pip install 'crystal-memory[torch]'"
    ) from exc

from .bank import ZeroSoftmaxBank
from .engram import MMapNGramEngram
from .read_rules import canonical_rule


def zero_softmax_read_torch(
    scores: Tensor,
    values: Tensor,
    *,
    rule: str = "kwta",
    top_k: int = 2,
    tau: float = 0.55,
    margin: float = 0.08,
    temperature: float = 0.12,
    eps: float = 1e-8,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Differentiable zero-softmax associative read ``(scores [..., N], values [..., N, D]) -> (out, weights, fired)``.

    Supports ``"kwta"`` (lateral inhibition, recommended default), ``"relu2"``,
    ``"tropical"`` (straight-through winner-take-all), and ``"softmax"``.
    """
    rule_c = canonical_rule(rule)
    n_items = int(scores.shape[-1])
    if n_items == 0:
        out_zero = torch.zeros((*scores.shape[:-1], values.shape[-1]), device=scores.device, dtype=values.dtype)
        return out_zero, torch.zeros_like(scores), torch.zeros(scores.shape[:-1], device=scores.device, dtype=torch.bool)

    if rule_c == "softmax":
        fired = torch.isfinite(scores.amax(dim=-1))
        safe = torch.where(fired.unsqueeze(-1), scores, torch.zeros_like(scores))
        w = torch.softmax(safe / max(float(temperature), 1e-4), dim=-1) * fired.float().unsqueeze(-1)
    elif rule_c == "relu2":
        act = F.relu(scores - float(tau)).square()
        denom = act.sum(dim=-1, keepdim=True)
        fired = denom.squeeze(-1) > eps
        if margin > 0.0 and n_items > 1:
            ts = torch.topk(scores, k=min(top_k + 1, n_items), dim=-1).values
            ru = ts[..., -1].clamp_min(0.0) if int(ts.shape[-1]) > top_k else torch.zeros_like(ts[..., 0])
            fired = fired & ((ts[..., 0] - ru) >= float(margin))
        w = torch.where(fired.unsqueeze(-1), act / denom.detach().clamp_min(eps), torch.zeros_like(act))
    elif rule_c == "kwta":
        k_eff = min(max(1, int(top_k)), n_items)
        top_s, top_idx = torch.topk(scores, k=min(k_eff + 1, n_items), dim=-1)
        win_s, win_idx = top_s[..., :k_eff], top_idx[..., :k_eff]
        runner_up = top_s[..., k_eff].clamp_min(0.0) if int(top_s.shape[-1]) > k_eff else torch.zeros_like(win_s[..., 0])
        floor = torch.maximum(runner_up, torch.full_like(runner_up, float(tau))).unsqueeze(-1)
        inhib = F.relu(win_s - floor)
        denom = inhib.sum(dim=-1, keepdim=True)
        fired = (win_s[..., 0] >= float(tau)) & ((win_s[..., 0] - runner_up) >= float(margin)) & (denom.squeeze(-1) > eps)
        w_win = torch.where(fired.unsqueeze(-1), inhib / denom.detach().clamp_min(eps), torch.zeros_like(inhib))
        w = torch.zeros_like(scores).scatter(-1, win_idx, w_win)
    else:  # tropical winner-take-all with straight-through score gradient
        top_s, top_idx = torch.topk(scores, k=min(2, n_items), dim=-1)
        s1 = top_s[..., 0]
        s2 = top_s[..., 1].clamp_min(0.0) if int(top_s.shape[-1]) > 1 else torch.zeros_like(s1)
        fired = (s1 >= float(tau)) & ((s1 - s2) >= float(margin))
        ste_w = torch.where(fired, s1 / s1.detach().clamp_min(1e-4), torch.zeros_like(s1)).unsqueeze(-1)
        w = torch.zeros_like(scores).scatter(-1, top_idx[..., :1], ste_w)

    out = torch.matmul(w.unsqueeze(-2), values).squeeze(-2) if values.ndim == scores.ndim + 1 else torch.matmul(w, values)
    return out, w, fired


@dataclass
class TorchRecallSummary:
    """Compact summary returned alongside the output tensor from :class:`ZeroSoftmaxMemoryLayer`."""

    values: Tensor
    fired: Tensor
    slot_ids: Tensor
    top_scores: Tensor


class ZeroSoftmaxMemoryLayer(nn.Module):
    """Differentiable PyTorch drop-in residual associative memory layer.

    Uses :class:`ZeroSoftmaxBank` for high-capacity Voronoi indexing & BMR eviction,
    while executing the candidate-pool similarity and zero-softmax read directly in
    PyTorch autograd so ``q_proj``, ``out_proj``, ``residual_scale``, and ``x`` receive
    exact finite gradients whenever memory fires (and exact ``0.0`` perturbation when silent).
    """

    def __init__(
        self,
        d_model: int,
        key_dim: int = 64,
        val_dim: Optional[int] = None,
        *,
        max_slots: int = 16384,
        read_rule: str = "kwta",
        tau: float = 0.55,
        margin: float = 0.08,
        voronoi_min_slots: int = 512,
        voronoi_n_probes: int = 8,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
        self.val_dim = int(key_dim if val_dim is None else val_dim)
        self.read_rule = canonical_rule(read_rule)
        self.tau = float(tau)
        self.margin = float(margin)

        self.bank = ZeroSoftmaxBank(
            key_dim=self.key_dim,
            val_dim=self.val_dim,
            max_slots=max_slots,
            read_rule=self.read_rule,
            tau=self.tau,
            margin=self.margin,
            voronoi_min_slots=voronoi_min_slots,
            voronoi_n_probes=voronoi_n_probes,
            seed=seed,
        )
        self.q_proj = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.val_dim, bias=False)
        self.out_proj = nn.Linear(self.val_dim, self.d_model, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    @torch.no_grad()
    def write_batch(
        self,
        keys: Tensor,
        values: Tensor,
        *,
        valence: float | Tensor = 0.0,
        surprise: float | Tensor = 1.0,
    ) -> np.ndarray:
        """Write raw ``(keys, values)`` tensors into the backing :class:`ZeroSoftmaxBank`."""
        k_np = keys.detach().float().cpu().numpy().reshape(-1, self.key_dim)
        v_np = values.detach().float().cpu().numpy().reshape(-1, self.val_dim)
        val_np = valence.detach().float().cpu().numpy() if isinstance(valence, Tensor) else valence
        surp_np = surprise.detach().float().cpu().numpy() if isinstance(surprise, Tensor) else surprise
        return self.bank.write(k_np, v_np, valence=val_np, surprise=surp_np)

    @torch.no_grad()
    def write_from_hidden(self, x: Tensor, **kwargs) -> np.ndarray:
        """Project hidden states ``x`` through ``k_proj``/``v_proj`` and store in the bank."""
        return self.write_batch(self.k_proj(x), self.v_proj(x), **kwargs)

    def retrieve_differentiable(
        self,
        queries: Tensor,
        *,
        rule: Optional[str] = None,
        top_k: int = 2,
        use_voronoi: bool = True,
    ) -> TorchRecallSummary:
        """Differentiable read against the active (or Voronoi-routed) bank slots."""
        q_flat = F.normalize(queries.float().reshape(-1, self.key_dim), p=2, dim=-1, eps=1e-8)
        qn = int(q_flat.shape[0])
        dev = queries.device
        if self.bank.size == 0 or qn == 0:
            return TorchRecallSummary(
                values=torch.zeros((qn, self.val_dim), device=dev, dtype=queries.dtype),
                fired=torch.zeros((qn,), device=dev, dtype=torch.bool),
                slot_ids=torch.full((qn, top_k), -1, device=dev, dtype=torch.int64),
                top_scores=torch.zeros((qn, top_k), device=dev, dtype=queries.dtype),
            )

        use_v = bool(use_voronoi and self.bank.size >= self.bank.voronoi_min_slots)
        if use_v and (self.bank.router is None or self.bank._index_dirty):
            self.bank.build_voronoi_index()

        if use_v and self.bank.router is not None and self.bank.bucket_offsets is not None:
            q_np = q_flat.detach().cpu().numpy()
            top_c = self.bank.router.top_probes(q_np, n_probes=self.bank.voronoi_n_probes, use_bias=False)
            offs = self.bank.bucket_offsets
            assert self.bank.bucket_slot_ids is not None
            uniq_c = np.unique(top_c)
            spans = [(int(c), int(offs[c]), int(offs[c + 1])) for c in uniq_c.tolist() if offs[c + 1] > offs[c]]
            pool_slots_np = np.concatenate([self.bank.bucket_slot_ids[s:e] for _, s, e in spans])
            pool_cid_np = np.concatenate([np.full((e - s,), c, dtype=np.int64) for c, s, e in spans])
            c_mask = np.zeros((qn, self.bank.router.k_clusters), dtype=bool)
            c_mask[np.arange(qn)[:, None], top_c] = True
            valid_mask = torch.from_numpy(c_mask[:, pool_cid_np]).to(dev)
        else:
            pool_slots_np = np.flatnonzero(self.bank.active_mask)
            valid_mask = None

        k_p = torch.from_numpy(self.bank.keys[pool_slots_np]).to(dev)
        v_p = torch.from_numpy(self.bank.values[pool_slots_np]).to(dev)
        scores = torch.matmul(q_flat, k_p.T)
        if valid_mask is not None:
            scores = scores.masked_fill(~valid_mask, -1e9)

        vals_out, w_all, fired = zero_softmax_read_torch(
            scores,
            v_p,
            rule=self.read_rule if rule is None else rule,
            top_k=top_k,
            tau=self.tau,
            margin=self.margin,
            temperature=self.bank.temperature,
        )
        k_eff = min(top_k, int(w_all.shape[-1]))
        tw, tidx = torch.topk(w_all.detach(), k=k_eff, dim=-1)
        pool_t = torch.from_numpy(pool_slots_np).to(dev)
        act = (tw > 1e-6) & fired.unsqueeze(-1)
        slot_ids = torch.where(act, pool_t[tidx], torch.full_like(tidx, -1))
        top_s = scores.detach().gather(1, tidx)
        return TorchRecallSummary(
            values=vals_out.to(queries.dtype),
            fired=fired,
            slot_ids=slot_ids,
            top_scores=top_s.to(queries.dtype),
        )

    def forward(
        self,
        x: Tensor,
        *,
        rule: Optional[str] = None,
        top_k: int = 2,
        use_voronoi: bool = True,
    ) -> Tuple[Tensor, TorchRecallSummary]:
        """Residual associative update ``x + residual_scale * out_proj(mem(q_proj(x)))``."""
        summary = self.retrieve_differentiable(
            self.q_proj(x).reshape(-1, self.key_dim),
            rule=rule,
            top_k=top_k,
            use_voronoi=use_voronoi,
        )
        delta = self.residual_scale * self.out_proj(summary.values).view(*x.shape[:-1], self.d_model)
        return x + delta, summary


class AsyncShiftMemoryWrapper(nn.Module):
    """Exact 1-step causal asynchronous shift wrapper around :class:`ZeroSoftmaxMemoryLayer`.

    Applies ``out[:, shift:] = x[:, shift:] + delta[:, :-shift]`` with exact zero
    padding for ``t < shift``, matching 1-token asynchronous background execution
    with zero future causality leak.
    """

    def __init__(self, memory_layer: ZeroSoftmaxMemoryLayer, *, shift: int = 1) -> None:
        super().__init__()
        if shift < 1:
            raise ValueError(f"shift must be >= 1, got {shift}")
        self.memory_layer = memory_layer
        self.shift = int(shift)

    def forward(
        self,
        x: Tensor,
        *,
        rule: Optional[str] = None,
        top_k: int = 2,
        use_voronoi: bool = True,
    ) -> Tuple[Tensor, TorchRecallSummary]:
        if x.ndim != 3:
            raise ValueError(f"AsyncShiftMemoryWrapper expects 3D tensor (B, T, D), got {tuple(x.shape)}")
        b, t_len, d = x.shape
        summary = self.memory_layer.retrieve_differentiable(
            self.memory_layer.q_proj(x).reshape(-1, self.memory_layer.key_dim),
            rule=rule,
            top_k=top_k,
            use_voronoi=use_voronoi,
        )
        delta = self.memory_layer.residual_scale * self.memory_layer.out_proj(summary.values).view(b, t_len, d)
        if t_len <= self.shift:
            shifted_delta = torch.zeros_like(delta)
        else:
            pad = torch.zeros((b, self.shift, d), device=x.device, dtype=delta.dtype)
            shifted_delta = torch.cat([pad, delta[:, : -self.shift, :]], dim=1)
        return x + shifted_delta, summary


@dataclass
class HybridLayer2Summary:
    """Telemetry returned alongside Layer-2 output from :class:`HybridEngramLayer2Adapter`."""

    static_fired: Tensor       # (B, T) bool
    semantic_fired: Tensor     # (B, T) bool
    static_values: Tensor      # (B, T, engram_dim)
    semantic_values: Tensor    # (B, T, val_dim)
    semantic_slot_ids: Tensor  # (B, T, K) int64


class HybridEngramLayer2Adapter(nn.Module):
    """Layer-2 gated residual adapter fusing disk-backed ``mmap`` n-grams + writable semantic memory.

    Designed for offloading static encyclopedic phrasing/entity facts to a disk-backed
    :class:`MMapNGramEngram` while pairing it with a writable :class:`ZeroSoftmaxBank`
    for paraphrased recall, 2-hop associations, and 0-grad post-training fact injection
    and live overwrites.

    When ``share_value_proj=True`` (default when ``engram_dim == val_dim``), both the
    static ``mmap`` table and the writable semantic bank share the same trained Layer-2
    value projection and gating network — enabling brand-new facts injected into the
    writable bank *after* training to transfer zero-shot with zero gradient steps.
    """

    def __init__(
        self,
        d_model: int,
        engram_dim: int,
        *,
        key_dim: Optional[int] = None,
        val_dim: Optional[int] = None,
        static_engram: Optional[MMapNGramEngram] = None,
        semantic_bank: Optional[ZeroSoftmaxBank] = None,
        max_slots: int = 16384,
        read_rule: str = "kwta",
        tau: float = 0.55,
        margin: float = 0.08,
        voronoi_min_slots: int = 512,
        voronoi_n_probes: int = 8,
        share_value_proj: bool = True,
        semantic_overrides_static: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.engram_dim = int(engram_dim)
        self.key_dim = int(engram_dim if key_dim is None else key_dim)
        self.val_dim = int(engram_dim if val_dim is None else val_dim)
        self.read_rule = canonical_rule(read_rule)
        self.tau = float(tau)
        self.margin = float(margin)
        self.semantic_overrides_static = bool(semantic_overrides_static)
        self.share_value_proj = bool(share_value_proj and (self.engram_dim == self.val_dim))

        self.static_engram: Optional[MMapNGramEngram] = static_engram
        if static_engram is not None and static_engram.dim != self.engram_dim:
            raise ValueError(
                f"static_engram.dim ({static_engram.dim}) must equal engram_dim ({self.engram_dim})"
            )

        if semantic_bank is not None:
            if semantic_bank.key_dim != self.key_dim or semantic_bank.val_dim != self.val_dim:
                raise ValueError(
                    f"semantic_bank dims ({semantic_bank.key_dim}, {semantic_bank.val_dim}) "
                    f"must match ({self.key_dim}, {self.val_dim})"
                )
            self.semantic_bank = semantic_bank
        else:
            self.semantic_bank = ZeroSoftmaxBank(
                key_dim=self.key_dim,
                val_dim=self.val_dim,
                max_slots=max_slots,
                read_rule=self.read_rule,
                tau=self.tau,
                margin=self.margin,
                voronoi_min_slots=voronoi_min_slots,
                voronoi_n_probes=voronoi_n_probes,
                seed=seed,
            )

        self.q_proj = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.static_proj = nn.Linear(self.engram_dim, self.d_model, bias=False)
        self.static_norm = nn.LayerNorm(self.d_model)
        self.static_gate = nn.Linear(self.d_model * 2, self.d_model)
        self.static_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        if self.share_value_proj:
            self.sem_proj = self.static_proj
            self.sem_norm = self.static_norm
            self.sem_gate = self.static_gate
        else:
            self.sem_proj = nn.Linear(self.val_dim, self.d_model, bias=False)
            self.sem_norm = nn.LayerNorm(self.d_model)
            self.sem_gate = nn.Linear(self.d_model * 2, self.d_model)
        self.semantic_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Device-resident cache for small/medium non-Voronoi semantic banks (invalidated on writes)
        self._cache_step: int = -1
        self._cache_device: Optional[torch.device] = None
        self._cache_keys: Optional[Tensor] = None
        self._cache_vals: Optional[Tensor] = None
        self._cache_slots: Optional[Tensor] = None

    def attach_static_engram(self, static_engram: Optional[MMapNGramEngram]) -> None:
        """Attach or swap the disk-backed :class:`MMapNGramEngram`."""
        if static_engram is not None and static_engram.dim != self.engram_dim:
            raise ValueError(
                f"static_engram.dim ({static_engram.dim}) must equal engram_dim ({self.engram_dim})"
            )
        self.static_engram = static_engram

    @torch.no_grad()
    def write_semantic(
        self,
        keys: Tensor | np.ndarray,
        values: Tensor | np.ndarray,
        *,
        key_ids: Optional[list[str]] = None,
        valence: float = 1.0,
        surprise: float = 1.0,
        pinned: bool = False,
    ) -> np.ndarray:
        """Write live semantic facts into the writable :class:`ZeroSoftmaxBank` (0 grad steps)."""
        k_np = keys.detach().float().cpu().numpy() if isinstance(keys, Tensor) else np.asarray(keys, dtype=np.float32)
        v_np = (
            values.detach().float().cpu().numpy() if isinstance(values, Tensor) else np.asarray(values, dtype=np.float32)
        )
        self._cache_step = -1
        return self.semantic_bank.write(
            k_np,
            v_np,
            valence=valence,
            surprise=surprise,
            pinned=pinned,
            key_ids=key_ids,
            force=True,
        )

    @torch.no_grad()
    def overwrite_semantic(
        self,
        slot_or_id: int | str,
        key: Tensor | np.ndarray,
        value: Tensor | np.ndarray,
        *,
        valence: Optional[float] = None,
        surprise: Optional[float] = None,
        pinned: Optional[bool] = None,
    ) -> int:
        """Live 1-shot overwrite in the writable bank (supersedes stale static mmap facts too)."""
        k_np = key.detach().float().cpu().numpy() if isinstance(key, Tensor) else np.asarray(key, dtype=np.float32)
        v_np = value.detach().float().cpu().numpy() if isinstance(value, Tensor) else np.asarray(value, dtype=np.float32)
        self._cache_step = -1
        return self.semantic_bank.overwrite(
            slot_or_id,
            k_np,
            v_np,
            valence=valence,
            surprise=surprise,
            pinned=pinned,
        )

    def _retrieve_semantic_flat(
        self,
        queries: Tensor,
        *,
        rule: Optional[str] = None,
        top_k: int = 2,
        use_voronoi: bool = True,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Differentiable zero-softmax lookup on ``queries`` of shape ``(N, key_dim)``."""
        qn = int(queries.shape[0])
        dev = queries.device
        bank = self.semantic_bank
        if bank.size == 0 or qn == 0:
            return (
                torch.zeros((qn, self.val_dim), device=dev, dtype=queries.dtype),
                torch.zeros((qn,), device=dev, dtype=torch.bool),
                torch.full((qn, top_k), -1, device=dev, dtype=torch.int64),
            )

        q_f32 = queries.float()
        q_norm = torch.linalg.vector_norm(q_f32, dim=-1, keepdim=True)
        q_nonzero = (q_norm.squeeze(-1) > 1e-6)
        q_unit = torch.where(q_nonzero.unsqueeze(-1), q_f32 / q_norm.clamp_min(1e-8), torch.zeros_like(q_f32))

        use_v = bool(use_voronoi and bank.size >= bank.voronoi_min_slots)
        if use_v and (bank.router is None or bank._index_dirty):
            bank.build_voronoi_index()

        if use_v and bank.router is not None and bank.bucket_offsets is not None:
            q_np = q_unit.detach().cpu().numpy()
            top_c = bank.router.top_probes(q_np, n_probes=bank.voronoi_n_probes, use_bias=False)
            offs = bank.bucket_offsets
            assert bank.bucket_slot_ids is not None
            uniq_c = np.unique(top_c)
            spans = [(int(c), int(offs[c]), int(offs[c + 1])) for c in uniq_c.tolist() if offs[c + 1] > offs[c]]
            pool_slots_np = np.concatenate([bank.bucket_slot_ids[s:e] for _, s, e in spans])
            pool_cid_np = np.concatenate([np.full((e - s,), c, dtype=np.int64) for c, s, e in spans])
            c_mask = np.zeros((qn, bank.router.k_clusters), dtype=bool)
            c_mask[np.arange(qn)[:, None], top_c] = True
            valid_mask = torch.from_numpy(c_mask[:, pool_cid_np]).to(dev)
            k_p = torch.from_numpy(bank.keys[pool_slots_np]).to(dev)
            v_p = torch.from_numpy(bank.values[pool_slots_np]).to(dev)
            pool_t = torch.from_numpy(pool_slots_np).to(dev)
        else:
            if (
                self._cache_step != bank.step_counter
                or self._cache_device != dev
                or self._cache_keys is None
                or self._cache_vals is None
                or self._cache_slots is None
            ):
                pool_slots_np = np.flatnonzero(bank.active_mask)
                self._cache_keys = torch.from_numpy(bank.keys[pool_slots_np]).to(dev)
                self._cache_vals = torch.from_numpy(bank.values[pool_slots_np]).to(dev)
                self._cache_slots = torch.from_numpy(pool_slots_np).to(dev)
                self._cache_step = bank.step_counter
                self._cache_device = dev
            k_p = self._cache_keys
            v_p = self._cache_vals
            pool_t = self._cache_slots
            valid_mask = None

        scores = torch.matmul(q_unit, k_p.T)
        if valid_mask is not None:
            scores = scores.masked_fill(~valid_mask, -1e9)
        if not bool(q_nonzero.all()):
            scores = scores.masked_fill(~q_nonzero.unsqueeze(-1), -1e9)

        vals_out, w_all, fired = zero_softmax_read_torch(
            scores,
            v_p,
            rule=self.read_rule if rule is None else rule,
            top_k=top_k,
            tau=self.tau,
            margin=self.margin,
            temperature=bank.temperature,
        )
        k_eff = min(top_k, int(w_all.shape[-1]))
        tw, tidx = torch.topk(w_all.detach(), k=k_eff, dim=-1)
        act = (tw > 1e-6) & fired.unsqueeze(-1)
        slot_ids = torch.where(act, pool_t[tidx], torch.full_like(tidx, -1))
        if k_eff < top_k:
            pad = torch.full((qn, top_k - k_eff), -1, device=dev, dtype=torch.int64)
            slot_ids = torch.cat([slot_ids, pad], dim=-1)
        return vals_out.to(queries.dtype), fired, slot_ids

    def forward(
        self,
        h: Tensor,
        token_ids: Optional[Tensor] = None,
        *,
        semantic_queries: Optional[Tensor] = None,
        rule: Optional[str] = None,
        top_k: int = 2,
        shift: int = 0,
        use_voronoi: bool = True,
    ) -> Tuple[Tensor, HybridLayer2Summary]:
        """Inject gated static ``mmap`` + writable semantic engrams into Layer-2 hidden states ``(B, T, D)``."""
        if h.ndim != 3:
            raise ValueError(f"HybridEngramLayer2Adapter expects 3D tensor (B, T, D), got {tuple(h.shape)}")
        bsz, t_len, d_model = h.shape
        dev = h.device
        dtype = h.dtype

        # 1. Static disk-backed mmap n-gram lookup
        if self.static_engram is not None and token_ids is not None:
            tok_np = token_ids.detach().to("cpu").numpy()
            st_res = self.static_engram.lookup_tokens(tok_np)
            st_vals = torch.from_numpy(st_res.values).to(device=dev, dtype=dtype)
            st_fired = torch.from_numpy(st_res.fired).to(device=dev, dtype=torch.bool)
        else:
            st_vals = torch.zeros((bsz, t_len, self.engram_dim), device=dev, dtype=dtype)
            st_fired = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)

        # 2. Writable zero-softmax semantic lookup
        if self.semantic_bank.size > 0:
            q_in = self.q_proj(h) if semantic_queries is None else semantic_queries.to(device=dev, dtype=dtype)
            sem_vals_flat, sem_fired_flat, sem_slots_flat = self._retrieve_semantic_flat(
                q_in.reshape(-1, self.key_dim),
                rule=rule,
                top_k=top_k,
                use_voronoi=use_voronoi,
            )
            sem_vals = sem_vals_flat.view(bsz, t_len, self.val_dim)
            sem_fired = sem_fired_flat.view(bsz, t_len)
            sem_slots = sem_slots_flat.view(bsz, t_len, top_k)
        else:
            sem_vals = torch.zeros((bsz, t_len, self.val_dim), device=dev, dtype=dtype)
            sem_fired = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
            sem_slots = torch.full((bsz, t_len, top_k), -1, device=dev, dtype=torch.int64)

        # 3. Gated Layer-2 residual injection with optional writable-overrides-static arbitration
        eff_static_mask = st_fired & (~sem_fired) if self.semantic_overrides_static else st_fired
        delta = torch.zeros_like(h)

        if bool(eff_static_mask.any()):
            st_proj = self.static_norm(self.static_proj(st_vals))
            g_st = torch.sigmoid(self.static_gate(torch.cat([h, st_proj], dim=-1)))
            delta = delta + self.static_scale * g_st * st_proj * eff_static_mask.unsqueeze(-1).to(dtype)

        if bool(sem_fired.any()):
            sem_proj = self.sem_norm(self.sem_proj(sem_vals))
            g_sem = torch.sigmoid(self.sem_gate(torch.cat([h, sem_proj], dim=-1)))
            eff_sem_scale = self.static_scale if self.share_value_proj else self.semantic_scale
            delta = delta + eff_sem_scale * g_sem * sem_proj * sem_fired.unsqueeze(-1).to(dtype)

        if shift > 0:
            if t_len <= shift:
                delta = torch.zeros_like(delta)
            else:
                pad = torch.zeros((bsz, shift, d_model), device=dev, dtype=dtype)
                delta = torch.cat([pad, delta[:, :-shift, :]], dim=1)

        summary = HybridLayer2Summary(
            static_fired=st_fired,
            semantic_fired=sem_fired,
            static_values=st_vals,
            semantic_values=sem_vals,
            semantic_slot_ids=sem_slots,
        )
        return h + delta, summary


__all__ = [
    "AsyncShiftMemoryWrapper",
    "HybridEngramLayer2Adapter",
    "HybridLayer2Summary",
    "TorchRecallSummary",
    "ZeroSoftmaxMemoryLayer",
    "zero_softmax_read_torch",
]
