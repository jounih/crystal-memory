"""Tests for optional PyTorch drop-in bridge and core zero-torch import hygiene."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_core_package_does_not_import_torch():
    """Verify ``import crystal_memory`` stays lightweight and never imports PyTorch."""
    env = dict(os.environ)
    src_dir = str(PKG_ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", "import sys, crystal_memory; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.returncode == 0


def test_torch_bridge_gradients_and_causal_async_shift():
    torch = pytest.importorskip("torch")
    from crystal_memory.torch_bridge import (
        AsyncShiftMemoryWrapper,
        ZeroSoftmaxMemoryLayer,
        zero_softmax_read_torch,
    )

    torch.manual_seed(0)
    scores = torch.tensor([[0.92, 0.10, -0.05, 0.02]], requires_grad=True)
    values = torch.randn(4, 16)
    for rule in ("kwta", "relu2", "tropical"):
        s = scores.detach().clone().requires_grad_(True)
        out, _, fired = zero_softmax_read_torch(s, values, rule=rule, tau=0.55, margin=0.08)
        assert bool(fired.item())
        out.sum().backward()
        assert s.grad is not None and torch.isfinite(s.grad).all()

    layer = ZeroSoftmaxMemoryLayer(d_model=32, key_dim=16, max_slots=128, read_rule="kwta", tau=0.55, margin=0.08)
    # Tie key & query projection subspace so token 1 resonates strongly with its stored key
    with torch.no_grad():
        layer.k_proj.weight.copy_(layer.q_proj.weight)
    x = torch.randn(1, 6, 32, requires_grad=True)
    # Write token 1 into the associative bank so querying token 1 resonates strongly
    layer.write_from_hidden(x[:, 1:2, :].detach())

    # Exact 1-step causal shift: token 1's memory hit must ONLY appear at token 2, zero leak at <= 1
    wrapped = AsyncShiftMemoryWrapper(layer, shift=1)
    y, summary = wrapped(x)
    assert bool(summary.fired[1].item())
    # Position 0 has exact zero delta
    assert float((y[:, 0, :] - x[:, 0, :]).abs().max().item()) == 0.0
    # Gradients flow cleanly into x, q_proj, out_proj, residual_scale
    loss = y[:, 2, :].pow(2).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # Causal Jacobian check: output at t=2 must have exact 0.0 gradient w.r.t. future tokens t' > 2
    assert float(x.grad[:, 3:, :].abs().max().item()) == 0.0
    assert float(layer.q_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(layer.out_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(layer.residual_scale.grad.abs().item()) > 0.0
