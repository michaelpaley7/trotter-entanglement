"""Validation: NumPy path vs Qiskit/Aer, sparse vs dense, leading-order error operator.

Run with:  python -m pytest -q tests   (or python tests/test_validation.py)
"""
import os
import sys

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qiskit.quantum_info import SparsePauliOp  # noqa: E402

from trotterlab import formulas, metrics, models, states  # noqa: E402
from trotterlab.qiskit_circuits import aer_evolve  # noqa: E402

RNG = np.random.default_rng(0)


def _models(n):
    return {"ising": models.mixed_field_ising(n), "heisenberg": models.heisenberg(n, h=0.3)}


def test_sparse_matches_qiskit_operator():
    n = 5
    for name, groups in _models(n).items():
        for g in groups:
            ref = SparsePauliOp.from_list([(g.qiskit_label(k), c) for k, (c, _) in enumerate(g.terms)]).to_matrix()
            assert np.allclose(g.to_sparse().toarray(), ref), name
            psi = states.haar(n, RNG)
            assert np.allclose(g.matvec(psi), ref @ psi), name


def test_groups_commute_and_exponentiate_exactly():
    n = 5
    for name, groups in _models(n).items():
        for g in groups:
            assert g.commutes_internally(), name
            psi = states.haar(n, RNG)
            assert np.allclose(g.evolve_commuting(psi, 0.37), expm(-0.37j * g.to_sparse().toarray()) @ psi), name


def test_numpy_matches_aer():
    n = 6
    for name, groups in _models(n).items():
        for order in (1, 2):
            for r in (1, 3):
                psi = states.haar(n, RNG)
                a = formulas.trotter_evolve(groups, psi, 0.8, r, order)
                b = aer_evolve(groups, psi, 0.8, r, order)
                assert np.allclose(a, b, atol=1e-10), (name, order, r, np.max(np.abs(a - b)))


def test_exact_evolver():
    n = 6
    for name, groups in _models(n).items():
        ex = formulas.ExactEvolver(groups)
        H = ex.H.toarray()
        psi = states.haar(n, RNG)
        assert np.allclose(ex.evolve(psi, 1.3), expm(-1.3j * H) @ psi, atol=1e-10), name


def test_leading_order_error_operator():
    """||(S1(dt) - U(dt)) psi - dt^2 F psi|| must shrink like dt^3, and <F> must be imaginary."""
    n = 6
    for name, groups in _models(n).items():
        ex = formulas.ExactEvolver(groups)
        psi = states.random_product(n, RNG)
        Fpsi = formulas.F_apply(groups, psi)
        assert abs(np.vdot(psi, Fpsi).real) < 1e-10, name
        res = []
        for dt in (0.02, 0.01, 0.005):
            diff = formulas.pf1_step(groups, psi, dt) - ex.evolve(psi, dt)
            res.append(np.linalg.norm(diff - dt**2 * Fpsi))
        slopes = np.diff(np.log(res)) / np.diff(np.log([0.02, 0.01, 0.005]))
        assert np.all(slopes > 2.8), (name, slopes)


def test_state_families():
    n = 8
    for chi in (1, 2, 4):
        psi = states.random_mps(n, chi, RNG)
        assert abs(np.linalg.norm(psi) - 1) < 1e-12
        assert metrics.half_chain_entropy(psi, n) <= np.log2(chi) + 1e-9
    for s in (1, 3):
        psi = states.subset_phase(n, s, RNG)
        assert metrics.half_chain_entropy(psi, n) <= s + 1e-9
    assert metrics.half_chain_entropy(states.random_product(n, RNG), n) < 1e-9
    assert abs(metrics.half_chain_entropy(states.ghz(n), n) - 1) < 1e-9
    # qubit ordering: neel state has <Z_q> = (-1)^q
    psi = states.neel(n)
    assert [round(metrics.expect_z(psi, n, q)) for q in range(n)] == [(-1) ** q for q in range(n)]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
