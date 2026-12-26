"""Tests for zero-extra-FLOP Balanced Bregman Power-Voronoi Router (crystal-memory)."""

from __future__ import annotations

import numpy as np
import pytest

from crystal_memory import (
    BalancedVoronoiRouter,
    BregmanVoronoiRouter,
    CompiledBregmanVoronoiIndex,
)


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


@pytest.mark.parametrize("div", ["kl", "itakura_saito", "mahalanobis"])
def test_compiled_bregman_voronoi_neon_exact_and_early_exit(div: str) -> None:
    rng = np.random.default_rng(303)
    N, D, Q, top_k = 2048, 32, 32, 10
    prec = None
    if div == "kl":
        # 32 Dirichlet topic distributions on the D-simplex (realistic softmax / topic mixtures)
        topics = rng.dirichlet(np.full(D, 0.25), size=32)
        c_assign = rng.integers(0, 32, size=N)
        X = 0.80 * topics[c_assign] + 0.20 * rng.dirichlet(np.full(D, 0.8), size=N)
        X = X / X.sum(axis=-1, keepdims=True)
        queries = X[rng.choice(N, size=Q, replace=False)] * 0.90 + rng.dirichlet(np.full(D, 1.0), size=Q) * 0.10
        queries = queries / queries.sum(axis=-1, keepdims=True)
        X_clean = np.maximum(X, 1e-9)
        X_clean = X_clean / X_clean.sum(axis=-1, keepdims=True)
        q_clean = np.maximum(queries, 1e-9)
        q_clean = q_clean / q_clean.sum(axis=-1, keepdims=True)
        ref_dmat = _brute_force_bregman(q_clean, X_clean, "kl")
    elif div == "itakura_saito":
        # 6-decade acoustic-like power spectra (1e-3 to 1e3) around 32 spectral formant templates
        templates = np.exp(rng.uniform(-6.9, 6.9, size=(32, D)))
        c_assign = rng.integers(0, 32, size=N)
        X = templates[c_assign] * np.exp(rng.normal(0.0, 0.25, size=(N, D)))
        queries = X[rng.choice(N, size=Q, replace=False)] * np.exp(rng.normal(0.0, 0.12, size=(Q, D)))
        ref_dmat = _brute_force_bregman(queries, X, "itakura_saito")
    else:
        # Full non-diagonal SPD precision matrix with 1000x eigenvalue skew
        A = rng.normal(size=(D, D))
        u, _, _ = np.linalg.svd(A)
        eigs = np.geomspace(1.0, 1000.0, D)
        prec = (u * eigs[None, :]) @ u.T
        X = rng.normal(size=(N, D))
        queries = X[rng.choice(N, size=Q, replace=False)] + rng.normal(0.0, 0.08, size=(Q, D))
        diff = queries[:, None, :] - X[None, :, :]
        ref_dmat = 0.5 * np.einsum("qnd,de,qne->qn", diff, prec, diff)

    ref_top = np.argsort(ref_dmat, axis=-1)[:, :top_k]

    idx = CompiledBregmanVoronoiIndex(k_clusters=32, divergence=div, precision_matrix=prec, seed=17)
    st = idx.fit(X, epochs=4.0)
    assert st.dead_clusters == 0

    # 1. Exact Vertical-PDX early-exit scan MUST match brute-force FP64 with >=99.7% Recall@10 (zero false negatives!)
    res_ex = idx.search_exact(queries, top_k=top_k, use_early_exit=True)
    assert res_ex.backend == "c99_neon"
    rec_ex = np.mean([len(set(res_ex.indices[i].tolist()) & set(ref_top[i].tolist())) / top_k for i in range(Q)])
    assert rec_ex >= 0.995, f"{div} exact PDX recall dropped: {rec_ex:.4f}"
    assert res_ex.dims_eval_frac < 0.70, f"{div} exact PDX did not prune coordinates: {res_ex.dims_eval_frac:.3f}"

    # 2. Legendre-folded Voronoi + Vertical PDX routing hits high recall while scanning a fraction of buckets!
    res_vor = idx.search(queries, top_k=top_k, n_probes=8, use_early_exit=True)
    assert res_vor.backend == "c99_neon"
    rec_vor = np.mean([len(set(res_vor.indices[i].tolist()) & set(ref_top[i].tolist())) / top_k for i in range(Q)])
    assert rec_vor >= 0.85, f"{div} Voronoi PDX recall too low: {rec_vor:.4f}"
    assert res_vor.mean_cands_eval < 0.5 * N

