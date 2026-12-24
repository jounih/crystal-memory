"""Unit tests for 8D Octonion (1 dot + 7 cross) holographic binding in crystal-memory."""

from __future__ import annotations

import numpy as np

from crystal_memory import (
    OctonionRelationalMemory,
    bind_octonion,
    block_cosine,
    conj_octonion,
    octonion_associator,
    octonion_cross_7d,
    random_unit_octonion_vector,
    unbind_octonion_left,
    unbind_octonion_right,
)


def test_octonion_7d_cross_and_moufang_unbinding() -> None:
    rng = np.random.default_rng(1575)
    u = rng.standard_normal((32, 7))
    v = rng.standard_normal((32, 7))
    w = rng.standard_normal((32, 7))

    uxv = octonion_cross_7d(u, v)
    # 1. Exact antisymmetry, orthogonality, Lagrange identity, and cyclic triple product
    assert np.allclose(uxv, -octonion_cross_7d(v, u), atol=1e-13)
    assert np.max(np.abs(np.sum(uxv * u, axis=-1))) < 1e-12
    assert np.max(np.abs(np.sum(uxv * v, axis=-1))) < 1e-12
    lhs = np.sum(uxv * uxv, axis=-1)
    rhs = np.sum(u * u, axis=-1) * np.sum(v * v, axis=-1) - np.sum(u * v, axis=-1) ** 2
    assert np.max(np.abs(lhs - rhs)) < 1e-11
    # Cyclic identity: (u x_7 v) . w == (w x_7 u) . v
    tp1 = np.sum(uxv * w, axis=-1)
    tp2 = np.sum(octonion_cross_7d(w, u) * v, axis=-1)
    assert np.max(np.abs(tp1 - tp2)) < 1e-12

    # 2. Exact Moufang alternativity: conj(a)*(a*b) == b and (a*b)*conj(b) == a
    a = random_unit_octonion_vector(128, rng)
    b = random_unit_octonion_vector(128, rng)
    c = random_unit_octonion_vector(128, rng)
    ab = bind_octonion(a, b)
    ba = bind_octonion(b, a)
    assert np.max(np.abs(unbind_octonion_left(a, ab) - b)) < 1e-13
    assert np.max(np.abs(unbind_octonion_right(ab, b) - a)) < 1e-13
    # Strictly non-commutative and non-associative
    assert block_cosine(ab, ba) < 0.35
    assoc = octonion_associator(a, b, c)
    assert float(np.linalg.norm(assoc)) > 0.5 * float(np.linalg.norm(ab))


def test_octonion_relational_memory_roles_and_tree_bracketing() -> None:
    mem = OctonionRelationalMemory(dim=256, seed=1575)
    # Role reversal: store ("dog", "man") without storing ("man", "dog")
    mem.store_pair("dog", "man")
    mem.store_pair("cat", "bird")
    mem.store_pair("alice", "bob")
    assert mem.query_right_partner("dog")[0] == "man"
    assert mem.query_left_partner("man")[0] == "dog"
    # Reversed query must NOT confuse subject with object
    assert mem.query_right_partner("man")[0] != "dog"

    # Syntax tree bracketing in a superposed flat vector (zero shift/position tags!)
    tmem = OctonionRelationalMemory(dim=256, seed=99)
    n_correct = 0
    trees = []
    for k in range(12):
        a, b, c = f"a{k}", f"b{k}", f"c{k}"
        br = "left" if (k % 2 == 0) else "right"
        tmem.store_tree(a, b, c, br)
        trees.append((a, b, c, br))
    for a, b, c, br in trees:
        dec = tmem.decode_tree_bracketing(a, b, c)
        if dec.predicted_bracketing == br:
            n_correct += 1
        assert dec.margin > 0.05
    assert n_correct == len(trees)
