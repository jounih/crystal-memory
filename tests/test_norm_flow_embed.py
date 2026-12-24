"""Comprehensive tests for Odd 1/2-Holder Discretized Norm-Gradient-Flow Embedding."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crystal_memory import (
    BalancedVoronoiRouter,
    NormFlowEmbedder,
    NormFlowVoronoiIndex,
    odd_norm_flow_embed,
    proj_dual_ball_frank_wolfe,
    proj_l1_ball,
    proj_polytope_dual_ball,
    proj_weighted_l1_ball,
    prox_l1,
    prox_linf,
    prox_polytope,
    prox_schatten_1,
    prox_schatten_inf,
    prox_weighted_l1,
    prox_weighted_linf,
)


def _check_prox_optimality(
    x: np.ndarray,
    u_star: np.ndarray,
    t: float,
    norm_fn,
    rng: np.random.Generator,
    n_perturb: int = 64,
    tol: float = 1e-8,
) -> None:
    """Verify u_star minimizes phi(u) = ||u||_X + (1/(2t)) ||u - x||_2^2 over random perturbations."""
    obj_star = float(norm_fn(u_star)) + 0.5 / t * float(np.sum((u_star - x) ** 2))
    for scale in (1e-5, 1e-3, 1e-1, 0.5):
        pert = rng.standard_normal((n_perturb,) + x.shape) * scale
        for p in pert:
            cand = u_star + p
            obj_cand = float(norm_fn(cand)) + 0.5 / t * float(np.sum((cand - x) ** 2))
            assert obj_cand + tol >= obj_star, (
                f"Prox optimality violated: obj(u_star)={obj_star:.10f} > obj(cand)={obj_cand:.10f}"
            )


def test_exact_proximal_operators_kkt_and_moreau_identities() -> None:
    rng = np.random.default_rng(123)
    d = 12
    x = rng.standard_normal(d) * 2.5
    w = rng.uniform(0.4, 3.0, size=d)

    for t in (0.15, 1.0, 3.5):
        # 1. l1 soft-thresholding & exact Moreau identity (dual ball = B_inf)
        u_l1 = prox_l1(x, t)
        _check_prox_optimality(x, u_l1, t, lambda z: np.sum(np.abs(z)), rng)
        moreau_l1 = x - t * np.clip(x / t, -1.0, 1.0)
        assert np.allclose(u_l1, moreau_l1, atol=1e-13)

        # 2. l_inf prox & l1-ball projection optimality
        u_inf = prox_linf(x, t)
        _check_prox_optimality(x, u_inf, t, lambda z: np.max(np.abs(z)), rng)
        g_inf = (x - u_inf) / t
        assert float(np.sum(np.abs(g_inf))) <= 1.0 + 1e-12
        assert np.allclose(proj_l1_ball(x / t, radius=1.0), g_inf, atol=1e-13)

        # 3. weighted l1 & weighted l_inf
        u_wl1 = prox_weighted_l1(x, t, w)
        _check_prox_optimality(x, u_wl1, t, lambda z: np.sum(w * np.abs(z)), rng)

        u_winf = prox_weighted_linf(x, t, w)
        _check_prox_optimality(x, u_winf, t, lambda z: np.max(w * np.abs(z)), rng)
        g_winf = proj_weighted_l1_ball(x / t, 1.0 / w, radius=1.0)
        assert float(np.sum((1.0 / w) * np.abs(g_winf))) <= 1.0 + 1e-12
        assert np.allclose(u_winf, x - t * g_winf, atol=1e-13)

    # 4. Schatten-1 & Schatten-inf on rectangular (5, 4) matrices
    mat = rng.standard_normal((5, 4)) * 1.8
    for t in (0.3, 1.5):
        u_s1 = prox_schatten_1(mat, t)
        _check_prox_optimality(
            mat, u_s1, t, lambda m: np.sum(np.linalg.svd(m, compute_uv=False)), rng, n_perturb=24
        )
        u_sinf = prox_schatten_inf(mat, t)
        _check_prox_optimality(
            mat, u_sinf, t, lambda m: np.max(np.linalg.svd(m, compute_uv=False)), rng, n_perturb=24
        )

    # 5. Polytope norm ||A x||_inf via FISTA dual projection
    a_mat = rng.standard_normal((16, 6))
    x6 = rng.standard_normal(6) * 2.0
    u_poly = prox_polytope(x6, 0.8, a_mat, max_iter=800, tol=1e-12)
    _check_prox_optimality(x6, u_poly, 0.8, lambda z: np.max(np.abs(a_mat @ z)), rng, n_perturb=32, tol=1e-6)


def test_semigroup_and_single_sort_fast_path_parity() -> None:
    rng = np.random.default_rng(7)
    d = 32
    x = rng.standard_normal((24, d))
    x /= np.max(np.abs(x), axis=-1, keepdims=True)

    # Semigroup identity J_{t1}(J_{t2}(x)) == J_{t1+t2}(x) holds identically for l_inf and l_1
    assert np.allclose(prox_linf(prox_linf(x, 1.3), 2.7), prox_linf(x, 4.0), atol=1e-13)
    assert np.allclose(prox_l1(prox_l1(x, 0.08), 0.17), prox_l1(x, 0.25), atol=1e-13)

    # Single-sort fast path for l_inf matches explicit per-scale prox_linf calls to machine precision
    for mode in ("moreau_gradient", "backward_euler", "moreau_increments", "moreau_snapshots"):
        emb = NormFlowEmbedder(norm="linf", dim=d, mode=mode)
        phi_fast = emb.embed_unnormalized(x, assume_unit_norm=True)
        phi_ref = emb._embed_general_batch(emb._to_john_coords(x))
        assert np.allclose(phi_fast, phi_ref, atol=1e-13), f"Fast-path mismatch for mode={mode}"

    # Polytope norm is genuinely non-semigroup (backward_euler != moreau_increments)
    a_mat = rng.standard_normal((20, 6))
    xp = rng.standard_normal((12, 6))
    emb_be = NormFlowEmbedder(norm="polytope", facet_matrix=a_mat, mode="backward_euler")
    emb_mi = NormFlowEmbedder(norm="polytope", facet_matrix=a_mat, mode="moreau_increments")
    f_be = emb_be.embed(xp)
    f_mi = emb_mi.embed(xp)
    assert float(np.max(np.linalg.norm(f_be - f_mi, axis=-1))) > 1e-4


@pytest.mark.parametrize("mode", ["moreau_gradient", "backward_euler", "moreau_increments", "moreau_snapshots"])
def test_strict_oddness_unit_sphere_and_row_independence(mode: str) -> None:
    rng = np.random.default_rng(2026)

    # 1. l_inf, l_1, weighted_linf, weighted_l1
    d = 16
    w = rng.uniform(0.5, 2.5, size=d)
    x_vec = rng.standard_normal((20, d))
    for norm_name, extra in (
        ("linf", {}),
        ("l1", {}),
        ("weighted_linf", {"weights": w}),
        ("weighted_l1", {"weights": w}),
    ):
        emb = NormFlowEmbedder(norm=norm_name, dim=d, mode=mode, **extra)
        f_pos = emb.embed(x_vec)
        f_neg = emb.embed(-x_vec)
        assert f_pos.shape == (20, emb.output_dim)
        assert float(np.max(np.linalg.norm(f_pos + f_neg, axis=-1))) < 1e-14
        assert float(np.max(np.abs(np.linalg.norm(f_pos, axis=-1) - 1.0))) < 1e-14
        # Exact zero stays zero (oddness at origin)
        assert float(np.linalg.norm(emb.embed(np.zeros(d)))) == 0.0
        # Single-vector call matches batch call bit-for-bit
        assert np.allclose(emb.embed(x_vec[0]), f_pos[0], atol=1e-14)

    # 2. Schatten-inf and Schatten-1 (including repeated singular values!)
    mats = rng.standard_normal((10, 4, 4))
    # Force an orthogonal matrix with repeated singular values == 1
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    mats[0] = q
    for norm_name in ("schatten_inf", "schatten_1"):
        emb = NormFlowEmbedder(norm=norm_name, matrix_shape=(4, 4), mode=mode)
        f_pos = emb.embed(mats)
        f_neg = emb.embed(-mats)
        assert f_pos.shape == (10, emb.output_dim)
        assert float(np.max(np.linalg.norm(f_pos + f_neg, axis=-1))) < 1e-13
        assert float(np.max(np.abs(np.linalg.norm(f_pos, axis=-1) - 1.0))) < 1e-14
        assert np.allclose(emb.embed(mats[0]), f_pos[0], atol=1e-13)

    # 3. Polytope norm (row-independent per-row adaptive-restart FISTA)
    a_mat = rng.standard_normal((18, 6))
    x_poly = rng.standard_normal((8, 6))
    emb_p = NormFlowEmbedder(norm="polytope", facet_matrix=a_mat, mode=mode, solver_max_iter=400, solver_tol=1e-11)
    fp_pos = emb_p.embed(x_poly)
    fp_neg = emb_p.embed(-x_poly)
    fp_neg_slice = emb_p.embed(-x_poly[:3])
    assert float(np.max(np.linalg.norm(fp_pos + fp_neg, axis=-1))) < 1e-14
    assert float(np.max(np.linalg.norm(fp_pos[:3] + fp_neg_slice, axis=-1))) < 1e-14
    assert float(np.max(np.abs(np.linalg.norm(fp_pos, axis=-1) - 1.0))) < 1e-14
    assert np.allclose(emb_p.embed(x_poly[0]), fp_pos[0], atol=1e-14)

    # 4. Exact power-of-two scale count (no sqrt(2^k)^2 float-rounding overshoot)
    for k_pow in (3, 4, 5, 6, 7):
        d_pow = 1 << k_pow
        e_pow = NormFlowEmbedder(norm="linf", dim=d_pow, mode=mode, time_ratio=2.0)
        assert e_pow.n_scales == k_pow
        assert e_pow.output_dim == (k_pow + 1) * d_pow


def test_oracle_norm_with_dual_proj_and_frank_wolfe_subgrad() -> None:
    rng = np.random.default_rng(55)
    d = 8
    x = rng.standard_normal((10, d))
    x /= np.max(np.abs(x), axis=-1, keepdims=True)

    # Oracle 1: exact dual-ball projection for l_inf (should match built-in linf identically!)
    emb_ref = NormFlowEmbedder(norm="linf", dim=d, mode="moreau_gradient")
    emb_proj = NormFlowEmbedder(
        norm="oracle",
        dim=d,
        mode="moreau_gradient",
        norm_fn=lambda v: np.max(np.abs(v), axis=-1),
        proj_dual_ball_fn=lambda v: proj_l1_ball(v, radius=1.0),
        john_aspect=math.sqrt(float(d)),
    )
    assert np.allclose(emb_proj.embed(x, assume_unit_norm=True), emb_ref.embed(x, assume_unit_norm=True), atol=1e-13)

    # Oracle 2: odd subgradient oracle for l_inf via Frank-Wolfe dual-ball projection
    def _odd_linf_subgrad(r: np.ndarray) -> np.ndarray:
        abs_r = np.abs(r)
        idx = np.argmax(abs_r, axis=-1)
        out = np.zeros_like(r)
        rows = np.arange(r.shape[0])
        out[rows, idx] = np.sign(r[rows, idx])
        return out

    # Test standalone proj_dual_ball_frank_wolfe accuracy & exact oddness
    v_test = x[:6] * 2.0
    p_fw = proj_dual_ball_frank_wolfe(v_test, _odd_linf_subgrad, max_iter=500, tol=1e-8)
    p_fw_neg = proj_dual_ball_frank_wolfe(-v_test, _odd_linf_subgrad, max_iter=500, tol=1e-8)
    p_exact = proj_l1_ball(v_test, radius=1.0)
    assert float(np.max(np.linalg.norm(p_fw + p_fw_neg, axis=-1))) < 1e-14
    assert float(np.max(np.linalg.norm(p_fw - p_exact, axis=-1))) < 2e-2

    emb_fw = NormFlowEmbedder(
        norm="oracle",
        dim=d,
        mode="moreau_gradient",
        norm_fn=lambda v: np.max(np.abs(v), axis=-1),
        subgrad_fn=_odd_linf_subgrad,
        john_aspect=math.sqrt(float(d)),
        solver_max_iter=300,
        solver_tol=1e-8,
    )
    f_fw = emb_fw.embed(x[:6], assume_unit_norm=True)
    f_fw_neg = emb_fw.embed(-x[:6], assume_unit_norm=True)
    assert float(np.max(np.linalg.norm(f_fw + f_fw_neg, axis=-1))) < 1e-14
    assert float(np.max(np.abs(np.linalg.norm(f_fw, axis=-1) - 1.0))) < 1e-14


def test_analytical_holder_theorem_bound_on_adversarial_pairs() -> None:
    rng = np.random.default_rng(99)

    for d in (16, 64, 128):
        # Adversarial l_inf pair: e_1 vs (1, d^{-1/2}, ..., d^{-1/2}) where naive l2 blows up as d^{1/4}
        e1 = np.zeros(d, dtype=np.float64)
        e1[0] = 1.0
        eps = 1.0 / math.sqrt(float(d))
        y = np.full(d, eps, dtype=np.float64)
        y[0] = 1.0
        rand_x = rng.standard_normal((64, d))
        rand_x /= np.max(np.abs(rand_x), axis=-1, keepdims=True)
        pts = np.vstack([e1[None, :], y[None, :], np.ones((1, d)), rand_x])

        emb = NormFlowEmbedder(norm="linf", dim=d, mode="moreau_gradient", time_ratio=2.0)
        phi = emb.embed_unnormalized(pts, assume_unit_norm=True)
        norms = np.linalg.norm(phi, axis=-1)
        # Exact analytical norm bounds: 1 <= ||Phi(x)||_2^2 <= 3 r = 6
        assert float(np.min(norms)) >= 1.0 - 1e-12
        assert float(np.max(norms)) <= math.sqrt(6.0) + 1e-12

        f = emb.embed(pts, assume_unit_norm=True)
        dx = np.max(np.abs(pts[:, None, :] - pts[None, :, :]), axis=-1)
        df = np.linalg.norm(f[:, None, :] - f[None, :, :], axis=-1)
        mask = dx > 1e-12
        emp_holder = float(np.max(df[mask] / np.sqrt(dx[mask])))
        assert emp_holder <= emb.holder_upper_bound() + 1e-9

        # Naive Euclidean blows up much worse on the adversarial (e1, y) pair at d=128
        if d == 128:
            fn = pts / np.linalg.norm(pts, axis=-1, keepdims=True)
            naive_ratio = float(np.linalg.norm(fn[0] - fn[1]) / math.sqrt(eps))
            flow_ratio = float(np.linalg.norm(f[0] - f[1]) / math.sqrt(eps))
            assert naive_ratio > 2.5
            assert flow_ratio < 1.8

    # Verify convenience function odd_norm_flow_embed matches class API
    mat = rng.standard_normal((4, 6, 6))
    f1 = odd_norm_flow_embed(mat, norm="schatten_inf")
    f2 = NormFlowEmbedder(norm="schatten_inf", matrix_shape=(6, 6)).embed(mat)
    assert np.allclose(f1, f2, atol=1e-14)


def test_norm_flow_voronoi_index_beats_naive_l2_on_spiky_l1_and_supports_schatten() -> None:
    rng = np.random.default_rng(314)
    n_db, n_q, d, k_clusters = 2048, 96, 64, 32
    n_modes = 32

    # Dense signed l1 templates corrupted by sparse spiky l1-small bursts
    # (small in l1 distance, but spikes dominate the Euclidean L2 norm by sqrt(d))
    centers = rng.choice([-1.0, 1.0], size=(n_modes, d)) * rng.dirichlet(np.full(d, 2.0), size=n_modes)
    centers /= np.sum(np.abs(centers), axis=-1, keepdims=True)

    def _sample(n: int) -> np.ndarray:
        cids = rng.integers(0, n_modes, size=n)
        out = centers[cids].copy()
        for i in range(n):
            eps = float(rng.uniform(0.12, 0.28))
            if rng.random() < 0.70:
                j = int(rng.integers(0, d))
                out[i, j] += float(rng.choice([-1.0, 1.0])) * eps
            else:
                p = rng.standard_normal(d)
                out[i] += p / float(np.sum(np.abs(p))) * eps
        out /= np.sum(np.abs(out), axis=-1, keepdims=True)
        return out

    x_db = _sample(n_db)
    x_q = _sample(n_q)

    # Exact l1 ground-truth top-10
    dists_gt = np.sum(np.abs(x_q[:, None, :] - x_db[None, :, :]), axis=-1)
    gt = np.argsort(dists_gt, axis=-1)[:, :10]

    # 1. NormFlowVoronoiIndex
    emb = NormFlowEmbedder(norm="l1", dim=d, mode="moreau_gradient")
    index = NormFlowVoronoiIndex(emb, k_clusters=k_clusters, balanced=True, seed=42)
    stats = index.fit(x_db, assume_unit_norm=True, epochs=5.0)
    assert stats.dead_clusters == 0
    res_flow = index.search(x_q, top_k=10, n_probes=2, assume_unit_norm=True)
    assert res_flow.indices.shape == (n_q, 10)
    assert res_flow.candidate_fraction < 0.12
    recall_flow = float(
        np.mean([len(set(res_flow.indices[i].tolist()).intersection(gt[i].tolist())) / 10.0 for i in range(n_q)])
    )

    # 2. Naive Euclidean spherical Voronoi baseline (same k_clusters, same n_probes=2)
    db_l2 = (x_db / np.linalg.norm(x_db, axis=-1, keepdims=True)).astype(np.float32)
    q_l2 = (x_q / np.linalg.norm(x_q, axis=-1, keepdims=True)).astype(np.float32)
    naive_router = BalancedVoronoiRouter(k_clusters=k_clusters, dim=d, balanced=True, seed=42)
    naive_router.fit(db_l2, epochs=5.0)
    assign_n = naive_router.assign(db_l2, use_bias=True)
    buckets_n = [np.flatnonzero(assign_n == c) for c in range(k_clusters)]
    probes_n = naive_router.top_probes(q_l2, n_probes=2, use_bias=False)
    hits_n = []
    for i in range(n_q):
        cand = np.concatenate([buckets_n[int(c)] for c in probes_n[i]])
        hits_n.append(len(set(cand.tolist()).intersection(gt[i].tolist())) / 10.0)
    recall_naive = float(np.mean(hits_n))

    assert recall_flow > recall_naive + 0.15, (
        f"Expected NormFlowVoronoiIndex recall ({recall_flow:.3f}) >> naive l2 ({recall_naive:.3f})"
    )

    # Single-query path sanity check
    res_one = index.search(x_q[0], top_k=5, n_probes=2, assume_unit_norm=True)
    assert res_one.indices.shape == (5,)
    assert np.all(res_one.distances[:-1] <= res_one.distances[1:] + 1e-12)

    # Schatten-inf matrix Voronoi index end-to-end check
    emb_mat = NormFlowEmbedder(norm="schatten_inf", matrix_shape=(4, 4), mode="moreau_gradient")
    mats = rng.standard_normal((128, 4, 4))
    idx_mat = NormFlowVoronoiIndex(emb_mat, k_clusters=8, balanced=True, seed=7)
    st_mat = idx_mat.fit(mats, epochs=3.0)
    assert st_mat.dead_clusters == 0
    res_mat = idx_mat.search(mats[:4], top_k=3, n_probes=4)
    assert res_mat.indices.shape == (4, 3)
    # Exact self-match should be distance 0 at index i
    assert np.all(res_mat.indices[:, 0] == np.arange(4))
    assert float(np.max(res_mat.distances[:, 0])) < 1e-12
