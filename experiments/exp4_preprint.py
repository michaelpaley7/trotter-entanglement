"""Experiment 4: checks of Kulkarni, arXiv:2602.00555 (v1, 31 Jan 2026).

(a) Theorem 3.1(a) with the paper's explicit constants, for product initial states (S_max = 0), as t -> 0.
(b) The claim sum_k sqrt(lambda_k) <= 2^{S/2} inside the proof of Lemma 3.7.
(c) Eq. (38): ||(S_1 - e^{-iH tau}) psi|| <= (tau^2/2) sum_{j<k} |<psi|[H_j, H_k]|psi>| over individual terms.
"""
import numpy as np

from common import build_state, formulas, get_model, metrics, save
from trotterlab.paulis import PauliSum

out = {}
C1, CG, D = 8.0, 4 * np.log2(np.e), 2  # Remark 3.2 constants; chain graph has degree d = 2


def kulkarni_bound(t, n, J, r=1, s_max=0.0):
    return C1 * t**2 * J**2 * D * (s_max + CG * D * J * t) * np.log2(n) ** 2 / r


# (a)
out["a"] = []
for model in ["ising", "heisenberg"]:
    for n in [8, 12]:
        groups = get_model(model, n)
        J = max(abs(c) for g in groups for c, _ in g.terms)  # max ||H_j|| over individual terms
        ex = formulas.ExactEvolver(groups)
        for kind in ["aligned product", "neel"]:
            psi = build_state(kind, model, n, np.random.default_rng(0))
            assert metrics.half_chain_entropy(psi, n) < 1e-9
            for t in np.logspace(-4, -0.5, 15):
                a, e = formulas.pf1_step(groups, psi, t), ex.evolve(psi, t)
                out["a"].append(dict(model=model, n=n, kind=kind, t=float(t), J=J,
                                     l2=metrics.l2_error(a, e), pf=metrics.phase_free_error(a, e),
                                     bound=kulkarni_bound(t, n, J)))
viol = [r for r in out["a"] if r["l2"] > r["bound"]]
print(f"(a) Theorem 3.1(a) violated in {len(viol)}/{len(out['a'])} cases (l2 metric); "
      f"phase-free violations: {sum(r['pf'] > r['bound'] for r in out['a'])}")
for model in ["ising", "heisenberg"]:
    for kind in ["aligned product", "neel"]:
        rs = [r for r in out["a"] if r["model"] == model and r["n"] == 12 and r["kind"] == kind]
        tmax = max([r["t"] for r in rs if r["pf"] > r["bound"]], default=None)
        print(f"   {model:10s} {kind:16s} n=12: phase-free error exceeds the bound for all t <= {tmax:.2e}")

# (b)
out["b"] = []
for K in [10, 100, 1000, 10000]:
    lam = np.array([0.9] + [0.1 / K] * K)
    S = float(-np.sum(lam * np.log2(lam)))
    out["b"].append(dict(K=K, S=S, sum_sqrt=float(np.sum(np.sqrt(lam))), bound=2 ** (S / 2)))
    print(f"(b) lambda=(0.9, {K} x 0.1/{K}): S={S:.3f}  sum sqrt={np.sum(np.sqrt(lam)):.3f}  claimed max 2^(S/2)={2**(S/2):.3f}")
rng = np.random.default_rng(1)
viol = 0
for _ in range(100000):
    k = int(rng.integers(2, 64))
    lam = rng.dirichlet(np.ones(k) * rng.uniform(0.05, 5))
    lam = lam[lam > 1e-300]
    S = -np.sum(lam * np.log2(lam))
    viol += np.sum(np.sqrt(lam)) > 2 ** (S / 2) * (1 + 1e-12)
out["b_random_violations"] = int(viol)
print(f"(b) random non-uniform distributions violating the claim: {viol}/100000")

# (c)
out["c"] = []
for model, kind in [("heisenberg", "neel"), ("ising", "neel")]:
    n = 10
    groups = get_model(model, n)
    terms = [PauliSum(n, [t]) for g in groups for t in g.terms]
    psi = build_state(kind, model, n, np.random.default_rng(0))
    hp = [h.matvec(psi) for h in terms]
    s = 0.0
    for j in range(len(terms)):
        for k in range(j + 1, len(terms)):
            s += abs(np.vdot(hp[j], hp[k]) - np.vdot(hp[k], hp[j]))  # |<[H_j,H_k]>|
    ex = formulas.ExactEvolver(groups)
    tau = 0.05
    # PF1 over individual terms (as in the preprint): groups contain commuting terms, so this equals pf1_step
    err = metrics.l2_error(formulas.pf1_step(groups, psi, tau), ex.evolve(psi, tau))
    out["c"].append(dict(model=model, kind=kind, n=n, tau=tau, rhs=tau**2 / 2 * s, lhs=err))
    print(f"(c) {model} {kind} n={n}: RHS of Eq.(38) = {tau**2/2*s:.3e}, actual one-step error = {err:.3e}")
save("exp4_preprint.json", out)
