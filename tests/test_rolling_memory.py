"""Tests for VerifiedSpeculativeRollingMemory (order invariance, isolation, regret, footprint)."""

from __future__ import annotations

import numpy as np
import pytest

from crystal_memory import (
    NormFlowEmbedder,
    VerifiedSpeculativeRollingMemory,
    margin_speculative_writer,
)


def _make_anisotropic_dataset(
    rng: np.random.Generator,
    *,
    num_classes: int = 8,
    dim: int = 24,
    per_class: int = 12,
    nuisance_scale: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build multi-class Gaussian data corrupted by a huge shared within-class nuisance subspace."""
    centers = rng.standard_normal((num_classes, dim)) * 0.6
    # Shared 4D nuisance subspace with huge variance that swamps raw Euclidean/cosine distance.
    nuisance_basis, _ = np.linalg.qr(rng.standard_normal((dim, 4)))
    xs = []
    ys = []
    for c in range(num_classes):
        iso_noise = rng.standard_normal((per_class, dim)) * 0.15
        nuisance = (rng.standard_normal((per_class, 4)) * nuisance_scale) @ nuisance_basis.T
        xs.append(centers[c][None, :] + iso_noise + nuisance)
        ys.append(np.full((per_class,), c, dtype=np.int64))
    x = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(x.shape[0])
    return x[perm], y[perm]


def test_exact_order_invariance_across_permutations_and_batch_splits():
    rng = np.random.default_rng(101)
    num_classes, dim = 6, 16
    x_seed = rng.standard_normal((num_classes, dim))
    y_seed = np.arange(num_classes, dtype=np.int64)
    x_extra = rng.standard_normal((42, dim))
    y_extra = rng.integers(0, num_classes, size=42)
    x_query = rng.standard_normal((20, dim))

    # Stream A: enroll seed, then add extra in forward order one big chunk.
    mem_a = VerifiedSpeculativeRollingMemory(num_classes=num_classes, dim=dim, within=True)
    mem_a.enroll(x_seed, y_seed)
    mem_a.update(checked=x_extra, labels=y_extra)

    # Stream B: enroll all at once in reversed order.
    x_all = np.vstack([x_seed, x_extra])
    y_all = np.concatenate([y_seed, y_extra])
    mem_b = VerifiedSpeculativeRollingMemory(num_classes=num_classes, dim=dim, within=True)
    mem_b.enroll(x_all[::-1], y_all[::-1])

    # Stream C: enroll seed, then stream extra in shuffled uneven micro-batches.
    perm = rng.permutation(x_extra.shape[0])
    mem_c = VerifiedSpeculativeRollingMemory(num_classes=num_classes, dim=dim, within=True)
    mem_c.enroll(x_seed, y_seed)
    for chunk in np.array_split(perm, 9):
        mem_c.update(checked=x_extra[chunk], labels=y_extra[chunk])

    for other in (mem_b, mem_c):
        np.testing.assert_allclose(mem_a.base, other.base, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(mem_a.mass, other.mass, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(mem_a.center, other.center, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(mem_a.scatter_tril, other.scatter_tril, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            mem_a.predict_proba(x_query, verified_only=True),
            other.predict_proba(x_query, verified_only=True),
            rtol=1e-10,
            atol=1e-10,
        )


def test_verified_expert_strictly_invariant_to_adversarial_speculative_poisoning():
    rng = np.random.default_rng(202)
    num_classes, dim = 5, 12
    x_train, y_train = _make_anisotropic_dataset(rng, num_classes=num_classes, dim=dim, per_class=8)
    x_test, _ = _make_anisotropic_dataset(rng, num_classes=num_classes, dim=dim, per_class=4)

    mem = VerifiedSpeculativeRollingMemory(num_classes=num_classes, dim=dim, within=True)
    mem.enroll(x_train, y_train)
    before_base = mem.base.copy()
    before_scatter = mem.scatter_tril.copy()
    before_center = mem.center.copy()
    before_verified_probs = mem.predict_proba(x_test, verified_only=True)

    # Inject massive adversarial speculative vectors using a custom writer that always writes.
    def always_write(q_unit, v_unit, counts):
        _ = v_unit, counts
        return np.zeros((q_unit.shape[0],), dtype=np.int64), np.full((q_unit.shape[0],), 50.0)

    mem.writer = always_write
    poison = rng.standard_normal((64, dim)) * 1e3
    mem.update(unlabeled=poison, gain=100.0)

    assert mem.stats().total_speculative_mass > 0.0
    np.testing.assert_array_equal(mem.base, before_base)
    np.testing.assert_array_equal(mem.scatter_tril, before_scatter)
    np.testing.assert_array_equal(mem.center, before_center)
    np.testing.assert_allclose(
        mem.predict_proba(x_test, verified_only=True),
        before_verified_probs,
        rtol=0.0,
        atol=0.0,
    )

    mem.reset_speculative()
    assert mem.stats().total_speculative_mass == 0.0
    np.testing.assert_allclose(
        mem.predict_proba(x_test),
        before_verified_probs,
        rtol=1e-12,
        atol=1e-12,
    )


def test_within_class_scatter_crushes_anisotropic_nuisance_and_auto_falls_back():
    rng = np.random.default_rng(303)
    num_classes, dim = 8, 24
    # First test single-shot enrollment (total_verified == num_classes) -> automatic fallback.
    x_one = rng.standard_normal((num_classes, dim))
    y_one = np.arange(num_classes, dtype=np.int64)
    mem_fallback = VerifiedSpeculativeRollingMemory(num_classes=num_classes, dim=dim, within=True)
    mem_fallback.enroll(x_one, y_one)
    assert mem_fallback.stats().within_scatter_active is False

    # Adding one repeated verified sample activates exact within-class scatter cleanly.
    mem_fallback.update(checked=x_one[:2] + 0.01, labels=y_one[:2])
    assert mem_fallback.stats().within_scatter_active is True

    # Now compare within-class scatter vs total scatter vs raw cosine under 25x shared nuisance.
    x_all, y_all = _make_anisotropic_dataset(
        rng, num_classes=num_classes, dim=dim, per_class=20, nuisance_scale=25.0
    )
    split = num_classes * 12
    x_tr, y_tr = x_all[:split], y_all[:split]
    x_te, y_te = x_all[split:], y_all[split:]

    mem_within = VerifiedSpeculativeRollingMemory(
        num_classes=num_classes, dim=dim, within=True, reg_scale=1e-3
    ).enroll(x_tr, y_tr)
    mem_total = VerifiedSpeculativeRollingMemory(
        num_classes=num_classes, dim=dim, within=False, reg_scale=1e-3
    ).enroll(x_tr, y_tr)

    acc_within = float(np.mean(mem_within.predict(x_te, verified_only=True) == y_te))
    acc_total = float(np.mean(mem_total.predict(x_te, verified_only=True) == y_te))

    # Plain cosine prototype baseline in raw space.
    protos = np.vstack([x_tr[y_tr == c].mean(axis=0) for c in range(num_classes)])
    protos /= np.linalg.norm(protos, axis=-1, keepdims=True)
    q_norm = x_te / np.linalg.norm(x_te, axis=-1, keepdims=True)
    acc_cosine = float(np.mean(np.argmax(q_norm @ protos.T, axis=1) == y_te))

    assert acc_within > 0.90
    assert acc_within > acc_cosine + 0.35
    assert acc_within >= acc_total - 1e-9


def test_exact_log_k_bayesian_regret_and_poison_shutdown():
    rng = np.random.default_rng(404)
    num_classes, dim = 6, 16
    scales = (0.0, 0.25, 1.0, 4.0)
    k = len(scales)

    centers = rng.standard_normal((num_classes, dim)) * 2.0
    x_seed = centers + rng.standard_normal((num_classes, dim)) * 0.2
    y_seed = np.arange(num_classes, dtype=np.int64)

    mem = VerifiedSpeculativeRollingMemory(
        num_classes=num_classes, dim=dim, within=True, scales=scales
    ).enroll(x_seed, y_seed)

    # Deliberately poison speculative memory with inverted labels via a malicious writer.
    def malicious_writer(q_unit, v_unit, counts):
        _ = v_unit, counts
        return rng.integers(0, num_classes, size=q_unit.shape[0]), np.full((q_unit.shape[0],), 5.0)

    mem.writer = malicious_writer

    cum_expert_ll = np.zeros((k,), dtype=np.float64)
    cum_mix_ll = 0.0
    for _block in range(6):
        y_blk = rng.integers(0, num_classes, size=12)
        x_blk = centers[y_blk] + rng.standard_normal((12, dim)) * 0.25
        poison_u = -centers[rng.integers(0, num_classes, size=24)] * 3.0
        report = mem.update(unlabeled=poison_u, checked=x_blk, labels=y_blk)
        assert report is not None
        cum_expert_ll += np.asarray(report.expert_log_likelihoods)
        cum_mix_ll += report.mixture_log_likelihood

    # Exact telescoping theorem: cumulative regret <= log(K) nats across ALL blocks combined!
    total_regret = float(np.max(cum_expert_ll) - cum_mix_ll)
    assert total_regret <= np.log(k) + 1e-10
    # Under poisoned speculative writes, posterior concentrates decisively on scale=0.0!
    post = mem.stats().posterior_weights
    assert post[0] > 0.95


def test_sub_megabyte_fp16_budget_and_state_dict_roundtrip():
    # Match the 137-class, 736-D real-world intent-stream benchmark budget (< 1 MB).
    mem_big = VerifiedSpeculativeRollingMemory(
        num_classes=137, dim=736, within=True, compact_fp16=True
    )
    fp16_bytes = mem_big.packed_bytes(as_fp16_deployment=True)
    assert fp16_bytes < 1_000_000  # 951,952 bytes (< 1 MB)

    rng = np.random.default_rng(505)
    mem = VerifiedSpeculativeRollingMemory(
        num_classes=5, dim=16, within=True, compact_fp16=True
    )
    x_seed = rng.standard_normal((15, 16))
    y_seed = np.repeat(np.arange(5), 3)
    mem.enroll(x_seed, y_seed)
    mem.update(unlabeled=rng.standard_normal((10, 16)), checked=x_seed[:5], labels=y_seed[:5])

    sd = mem.state_dict()
    restored = VerifiedSpeculativeRollingMemory(
        num_classes=5, dim=16, within=True, compact_fp16=True
    ).load_state_dict(sd)

    q = rng.standard_normal((8, 16))
    np.testing.assert_allclose(mem.predict_proba(q), restored.predict_proba(q), rtol=0.0, atol=0.0)


def test_integration_with_norm_flow_embedder_and_default_margin_writer():
    rng = np.random.default_rng(606)
    num_classes, dim = 4, 12
    # Construct l1-separated class prototypes, pass through odd NormFlowEmbedder,
    # then feed into VerifiedSpeculativeRollingMemory.
    embedder = NormFlowEmbedder(dim=dim, norm="l1")
    centers = np.eye(dim)[:num_classes] * 3.0
    xs = [centers[c] + rng.standard_normal((8, dim)) * 0.15 for c in range(num_classes)]
    x_seed = np.vstack([xc[:4] for xc in xs])
    y_seed = np.repeat(np.arange(num_classes), 4)
    x_unlab = np.vstack([xc[4:6] for xc in xs])
    x_chk = np.vstack([xc[6:] for xc in xs])
    y_chk = np.repeat(np.arange(num_classes), 2)

    z_seed = embedder.embed(x_seed)
    z_unlab = embedder.embed(x_unlab)
    z_chk = embedder.embed(x_chk)

    mem = VerifiedSpeculativeRollingMemory(
        num_classes=num_classes,
        dim=z_seed.shape[1],
        within=True,
        writer=margin_speculative_writer,
    ).enroll(z_seed, y_seed)

    # Unlabeled clean batch + verified feedback should run warning-free with high accuracy.
    rep = mem.update(unlabeled=z_unlab, checked=z_chk, labels=y_chk)
    assert rep is not None
    assert rep.regret_nats <= np.log(4) + 1e-10
    assert float(np.mean(mem.predict(z_chk) == y_chk)) >= 0.90


def test_validation_guards():
    with pytest.raises(ValueError):
        VerifiedSpeculativeRollingMemory(num_classes=0, dim=4)
    with pytest.raises(ValueError):
        VerifiedSpeculativeRollingMemory(num_classes=3, dim=4, scales=(-0.5, 0.0))

    mem = VerifiedSpeculativeRollingMemory(num_classes=3, dim=4)
    with pytest.raises(ValueError):
        mem.predict(np.zeros((2, 4)))
    with pytest.raises(ValueError):
        # Missing class 2
        mem.enroll(np.zeros((2, 4)), np.array([0, 1]))
