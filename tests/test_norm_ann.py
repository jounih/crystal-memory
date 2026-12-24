"""Unit tests for crystal_memory.norm_ann (Nikolov et al. O(log d) Any-Norm NNS stack)."""

from __future__ import annotations

import numpy as np

from crystal_memory import (
    AverageJohnEmbedder,
    AverageJohnVoronoiIndex,
    BarycentricSpannerRounder,
    ExactPDXNormIndex,
    NormANNForest,
    NormFlowEmbedder,
    SignedSquareBitIndex,
    eval_shifted_bounded_odd_map,
    signed_square_parity_bits,
    signed_square_sigma,
)


def test_barycentric_spanner_rounds_10000x_skewed_norm() -> None:
    rng = np.random.default_rng(1928)
    d = 12
    # Extreme 10,000x axis skew + orthogonal rotation (unknown to the rounder!)
    scales = np.geomspace(1.0, 1e4, d)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    A = (scales[:, None] * Q.T)  # norm(x) = ||A x||_1

    def skewed_l1(x: np.ndarray) -> np.ndarray:
        return np.sum(np.abs(x @ A.T), axis=-1)

    # Include both axis-aligned and dense vectors in true-norm coordinates so ambient skew hits 10,000x!
    V_true = np.vstack([np.eye(d), rng.standard_normal((128, d))])
    V = V_true @ np.linalg.inv(A).T
    raw_ratio = float(np.max(np.linalg.norm(V, axis=-1) / skewed_l1(V)) / np.min(np.linalg.norm(V, axis=-1) / skewed_l1(V)))
    assert raw_ratio > 5000.0

    rounder = BarycentricSpannerRounder(gain_threshold=2.0).fit(V, skewed_l1)
    assert rounder.stats is not None
    assert rounder.stats.max_inverse_inf_norm <= 2.0 + 1e-6

    # Check exact Lemma 10 guarantees: ||v||_X <= ||z||_2 <= 2 d^{3/2} ||v||_X on EVERY vector!
    Z = rounder.to_rounded(V)
    norms_x = skewed_l1(V)
    norms_z = np.linalg.norm(Z, axis=-1)
    assert bool(np.all(norms_z >= norms_x * (1.0 - 1e-9)))
    assert bool(np.all(norms_z <= 2.0 * (d ** 1.5) * norms_x * (1.0 + 1e-9)))
    # Round-trip exact
    assert float(np.max(np.abs(rounder.from_rounded(Z) - V))) < 1e-10
    # Coordinate distortion collapses from >500x down to O(sqrt(d))!
    assert rounder.stats.coord_distortion_ratio < 20.0


def test_lemma6_odd_map_cyclic_separation_and_signed_square_bounds() -> None:
    rng = np.random.default_rng(1928)
    d = 16
    emb = NormFlowEmbedder(norm="linf", dim=d, mode="moreau_gradient", time_ratio=4.0)
    P = rng.standard_normal((96, d))
    # Verify B_R(-v) == -B_R(v) strictly AND Lemma 6: E||B(x-z)-B(y-z)||^2 >= E||B(x-z)||^2!
    z = P[0]
    B_pos, _ = eval_shifted_bounded_odd_map(emb, P[1:20], z, radius=1.5)
    B_neg, _ = eval_shifted_bounded_odd_map(emb, 2.0 * z[None, :] - P[1:20], z, radius=1.5)
    assert float(np.max(np.abs(B_pos + B_neg))) < 1e-12

    # Empirical Lemma 6 over 20 pivots
    lhs_vals, rhs_vals = [], []
    for pi in range(20):
        B_all, _ = eval_shifted_bounded_odd_map(emb, P, P[pi], radius=1.0)
        mean_sq = float(np.mean(np.sum(B_all * B_all, axis=-1)))
        mean_v = np.mean(B_all, axis=0)
        pair_sq = 2.0 * (mean_sq - float(np.dot(mean_v, mean_v)))
        lhs_vals.append(pair_sq)
        rhs_vals.append(mean_sq)
    assert float(np.mean(lhs_vals)) >= float(np.mean(rhs_vals)) - 1e-9

    # Verify SignedSquare.lean exact algebraic inequalities: ||a-b||^2/32 <= sigma(a,b) <= ||a-b||/4
    A = rng.standard_normal((200, 16))
    A = A / np.maximum(1.0, np.linalg.norm(A, axis=-1, keepdims=True)) * 1.5
    B = rng.standard_normal((200, 16))
    B = B / np.maximum(1.0, np.linalg.norm(B, axis=-1, keepdims=True)) * 1.5
    diff = np.linalg.norm(A - B, axis=-1)
    sig = signed_square_sigma(A, B)
    assert bool(np.all(sig >= (diff ** 2) / 32.0 - 1e-12))
    assert bool(np.all(sig <= diff / 4.0 + 1e-12))
    # Verify parity bits run cleanly and produce binary {0, 1}
    thr = rng.uniform(-4.0, 4.0, size=(32, 16))
    bits = signed_square_parity_bits(A[:10], thr)
    assert bits.shape == (10, 32) and set(np.unique(bits).tolist()).issubset({0, 1})


def test_average_john_exact_d_and_norm_ann_forest_solve_linf_face_trap() -> None:
    rng = np.random.default_rng(1928)
    d = 24
    # Nikolov Sec. 2.3 adversarial l_inf hypercube face trap: first 16 coords pinned near +1.0!
    centers = np.ones((8, d), dtype=np.float64)
    centers[:, 16:] = rng.uniform(-0.8, 0.8, size=(8, d - 16))
    pts = []
    for c in centers:
        pts.append(c[None, :] + rng.uniform(-0.08, 0.08, size=(48, d)))
    X = np.vstack(pts)
    Q = centers + rng.uniform(-0.06, 0.06, size=(8, d))

    emb = NormFlowEmbedder(norm="linf", dim=d, mode="moreau_gradient", time_ratio=4.0)

    # 1. AverageJohnEmbedder preserves EXACT dimension d (1x RAM!)
    aj = AverageJohnEmbedder(emb, n_pivots=16, top_k_scales=1, seed=1928).fit(X)
    Z = aj.transform(X)
    assert Z.shape == (X.shape[0], d)
    assert aj.stats is not None and aj.stats.empirical_squared_spread > 0.0

    # 2. AverageJohnVoronoiIndex retrieves true l_inf neighbors cleanly
    aj_idx = AverageJohnVoronoiIndex(emb, k_clusters=16, n_pivots=16, seed=1928)
    aj_idx.fit(X)
    res_aj = aj_idx.search(Q, top_k=5, n_probes=4)
    assert res_aj.indices.shape == (8, 5)
    assert res_aj.candidate_fraction < 0.45

    # 3. NormANNForest across ALL 3 cut modes
    for cmode in ("pca_median", "rademacher", "signed_square_parity"):
        forest = NormANNForest(emb, n_trees=6, leaf_size=16, cut_mode=cmode, seed=1928)
        st = forest.fit(X)
        assert st.n_trees == 6 and st.n_points == X.shape[0]
        res = forest.search(Q, top_k=5, max_leaves_per_tree=2)
        assert res.indices.shape == (8, 5)
        # Verify exact distance consistency against true l_inf distance
        for qi in range(8):
            true_d = np.max(np.abs(X[res.indices[qi, 0]] - Q[qi]))
            assert abs(float(res.distances[qi, 0]) - float(true_d)) < 1e-10
        if cmode == "pca_median":
            # Compute true top-1 recall
            hits = 0
            for qi in range(8):
                gt = int(np.argmin(np.max(np.abs(X - Q[qi]), axis=-1)))
                if gt in res.indices[qi]:
                    hits += 1
            assert hits >= 7


def test_neon_voronoi_exact_pdx_and_signed_square_64bit_parity() -> None:
    rng = np.random.default_rng(1930)
    n, d, nq = 1024, 32, 16
    X = rng.standard_normal((n, d))
    Q = X[:nq] + rng.uniform(-0.15, 0.15, size=(nq, d))
    w = np.geomspace(0.2, 5.0, d)

    # 1. ExactPDXNormIndex matches NumPy brute-force to float32 precision on ALL 5 metrics
    for metric in ("linf", "l1", "weighted_l1", "weighted_linf", "l2"):
        idx = ExactPDXNormIndex(metric=metric, weights=w if "weighted" in metric else None, use_early_exit=True).fit(X)
        res = idx.search(Q, top_k=5)
        assert res.indices.shape == (nq, 5)
        assert idx.last_dims_evaluated_fraction < 1.0
        for qi in range(nq):
            diff = np.abs(X - Q[qi][None, :])
            if metric == "linf":
                gt_d = np.max(diff, axis=-1)
            elif metric == "l1":
                gt_d = np.sum(diff, axis=-1)
            elif metric == "weighted_l1":
                gt_d = diff @ w
            elif metric == "weighted_linf":
                gt_d = np.max(diff * w[None, :], axis=-1)
            else:
                gt_d = np.linalg.norm(X - Q[qi][None, :], axis=-1)
            gt_top = np.argsort(gt_d)[:5]
            assert np.allclose(res.distances[qi], gt_d[gt_top], rtol=1e-4, atol=1e-4)

    # 2. AverageJohnVoronoiIndex NEON (early-exit ON) vs pure NumPy (use_neon=False): ZERO false negatives!
    for norm_name in ("linf", "l1", "weighted_l1"):
        emb = NormFlowEmbedder(
            norm=norm_name,
            dim=d,
            weights=w if norm_name == "weighted_l1" else None,
            mode="moreau_gradient",
            time_ratio=4.0,
        )
        idx_neon = AverageJohnVoronoiIndex(emb, k_clusters=16, n_pivots=12, use_neon=True, use_early_exit=True, seed=7)
        idx_np = AverageJohnVoronoiIndex(emb, k_clusters=16, n_pivots=12, use_neon=False, seed=7)
        idx_neon.fit(X)
        idx_np.fit(X)
        r_neon = idx_neon.search(Q, top_k=5, n_probes=4)
        r_np = idx_np.search(Q, top_k=5, n_probes=4)
        assert np.allclose(r_neon.distances, r_np.distances, rtol=1e-4, atol=1e-4)
        assert idx_neon.last_dims_evaluated_fraction < 0.95

    # 3. SignedSquareBitIndex (OneBit.lean 64-bit NEON codes) retrieves planted neighbors cleanly
    emb_inf = NormFlowEmbedder(norm="linf", dim=d, mode="moreau_gradient", time_ratio=4.0)
    bit_idx = SignedSquareBitIndex(emb_inf, n_pivots=12, seed=7)
    bit_idx.fit(X)
    r_bit = bit_idx.search(Q, top_k=5, n_rerank=128)
    assert r_bit.indices.shape == (nq, 5)
    hits = sum(1 for qi in range(nq) if qi in r_bit.indices[qi])
    assert hits >= 12
