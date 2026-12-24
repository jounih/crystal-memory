"""Unit tests for Gram-Whitened Relational Anchor Key Hashing (cross-width & rotation invariance)."""

from __future__ import annotations

import numpy as np

from crystal_memory import (
    GramWhitenedAnchorHasher,
    anchor_procrustes_transport,
    gram_whitened_relational_keys,
)


def test_gram_whitened_keys_exact_invariance_under_width_expansion() -> None:
    rng = np.random.default_rng(7)
    d_inf, d_adult, M, N = 32, 96, 40, 64
    # Anisotropic mean-shifted distribution (exposing naive dot-product squashing!)
    mean = rng.standard_normal(d_inf) * 2.5
    Z_inf = mean + rng.standard_normal((N, d_inf)) * 0.4
    A_inf = mean + rng.standard_normal((M, d_inf)) * 0.4

    # Arbitrary Stiefel width expansion Q in R^{96 x 32}, Q^T Q = I_32
    Q, _ = np.linalg.qr(rng.standard_normal((d_adult, d_inf)))
    Z_ad = Z_inf @ Q.T
    A_ad = A_inf @ Q.T

    R_inf = gram_whitened_relational_keys(Z_inf, A_inf, reg=1e-4)
    R_ad = gram_whitened_relational_keys(Z_ad, A_ad, reg=1e-4)
    assert np.max(np.abs(R_inf - R_ad)) < 1e-11

    # Hash table built on infant 32D keys queried from adult 96D queries with ZERO re-indexing!
    hasher = GramWhitenedAnchorHasher(n_anchors=M, n_bits=256, reg=1e-4, seed=11).build(Z_inf, A_inf)
    Q_noisy = Z_ad + rng.standard_normal(Z_ad.shape) * 0.05
    res_h = hasher.query_simhash(Q_noisy, A_ad, top_k=1)
    res_c = hasher.query_cosine(Q_noisy, A_ad, top_k=1)
    assert float(np.mean(res_h.indices[:, 0] == np.arange(N))) == 1.0
    assert float(np.mean(res_c.indices[:, 0] == np.arange(N))) == 1.0

    # Cross-width Procrustes transport check
    W = anchor_procrustes_transport(A_ad, A_inf, reg=1e-4)
    assert np.max(np.abs(Z_ad @ W - Z_inf)) < 1e-2
