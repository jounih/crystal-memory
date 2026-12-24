"""Tests for zero-extra-FLOP Balanced Bregman Power-Voronoi Router (crystal-memory)."""

from __future__ import annotations

import numpy as np
import pytest

from crystal_memory import BalancedVoronoiRouter, BregmanVoronoiRouter


def _brute_force_bregman(x: np.ndarray, c: np.ndarray, div: str) -> np.ndarray:
    """Exact O(N K D) pairwise Bregman divergence matrix."""
    x_e = x[:, None, :]
    c_e = c[None, :, :]
    if div == "kl":
        return np.sum(x_e * np.log(x_e / c_e) - x_e + c_e, axis=-1)
    if div == "rev_kl":
        return np.sum(c_e * np.log(c_e / x_e) - c_e + x_e, axis=-1)
    if div == "itakura_saito":
        return np.sum((x_e / c_e) - np.log(x_e / c_e) - 1.0, axis=-1)
    if div == "sq_euclid":
        return 0.5 * np.sum((x_e - c_e) ** 2, axis=-1)
    raise ValueError(div)


@pytest.mark.parametrize("div", ["kl", "rev_kl", "itakura_saito", "sq_euclid"])
def test_bregman_voronoi_exact_bruteforce_argmin_parity(div: str) -> None:
    rng = np.random.default_rng(101)
    n, d, k = 1024, 16, 16
    if div in ("kl", "rev_kl"):
        keys = rng.dirichlet(np.full(d, 0.4), size=n)
    elif div == "itakura_saito":
        keys = np.exp(rng.uniform(-5.0, 5.0, size=(n, d)))
    else:
        keys = rng.normal(size=(n, d)) * rng.uniform(0.2, 5.0, size=(n, 1))

    router = BregmanVoronoiRouter(k_clusters=k, dim=d, divergence=div, balanced=True, seed=7)
    stats = router.fit(keys, epochs=4.0)
    assert stats.dead_clusters == 0
    assert stats.k_clusters == k
    assert stats.balance_cv < 0.35

    # Compare 1-SGEMM assign(use_bias=False) and assign(use_bias=True) against exact brute force!
    x_clean = router._sanitize_primal(keys[:256])
    assert router.centroids is not None
    dmat = _brute_force_bregman(x_clean, router.centroids, div)

    got_unbiased = router.assign(keys[:256], use_bias=False)
    ref_unbiased = np.argmin(dmat, axis=-1)
    assert float(np.mean(got_unbiased == ref_unbiased)) >= 0.995

    got_biased = router.assign(keys[:256], use_bias=True)
    ref_biased = np.argmin(dmat - router.biases[None, :].astype(np.float64), axis=-1)
    assert float(np.mean(got_biased == ref_biased)) >= 0.995

    probes = router.top_probes(keys[:32], n_probes=4, use_bias=False)
    assert probes.shape == (32, 4)
    assert np.all(probes[:, 0] == got_unbiased[:32])


def test_itakura_saito_voronoi_beats_cosine_on_multidecade_spectra() -> None:
    rng = np.random.default_rng(2026)
    # 16 resonant audio/power spectral templates sharing a dominant 0 dB fundamental carrier
    # (bin 0 ~ 1000) while differing in quiet -30 dB to -50 dB harmonic formants (bins 1..31):
    # Cosine/L2 is blinded by bin 0 (cos > 0.999999 everywhere), while Itakura-Saito weights
    # every spectral band by exact relative ratio!
    d, k = 32, 16
    n_per = 128
    templates = np.exp(rng.uniform(-7.0, -3.0, size=(k, d)))
    templates[:, 0] = 1000.0
    xs = []
    labels = []
    for c_id in range(k):
        jitter = np.exp(rng.normal(0.0, 0.20, size=(n_per, d)))
        xs.append(templates[c_id][None, :] * jitter)
        labels.append(np.full(n_per, c_id, dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(labels)

    is_router = BregmanVoronoiRouter(k_clusters=k, dim=d, divergence="itakura_saito", balanced=True, seed=11)
    st_is = is_router.fit(X, epochs=5.0)
    assert st_is.dead_clusters == 0
    is_ids = is_router.assign(X, use_bias=False)

    cos_router = BalancedVoronoiRouter(k_clusters=k, dim=d, balanced=True, seed=11)
    cos_router.fit(X, epochs=5.0)
    cos_ids = cos_router.assign(X, use_bias=False)

    def _purity(cluster_ids: np.ndarray) -> float:
        correct = 0
        for cid in range(k):
            m = cluster_ids == cid
            if np.any(m):
                correct += int(np.max(np.bincount(y[m])))
        return correct / float(len(y))

    p_is = _purity(is_ids)
    p_cos = _purity(cos_ids)
    assert p_is > p_cos + 0.50, f"Expected IS purity ({p_is:.3f}) >> cosine ({p_cos:.3f})"
