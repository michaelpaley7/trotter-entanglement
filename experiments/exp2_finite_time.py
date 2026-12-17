"""Experiment 2: finite-time evolution (t = 1, dt = 0.02) with PF1 and PF2.

Records the l2 error, the phase-free error, the relative global phase, and the error of a
local observable <Z> on the central qubit, for n = 6..14.
"""
import numpy as np

from common import build_state, formulas, get_model, is_random, metrics, save

KINDS = ["aligned product", "neel", "random product", "cat (GHZ-type)", "haar"]
T, DT = 1.0, 0.02
R = int(round(T / DT))
rng = np.random.default_rng(23)
rows = []
for model in ["ising", "heisenberg"]:
    for n in [6, 8, 10, 12, 14]:
        groups = get_model(model, n)
        ex = formulas.ExactEvolver(groups)
        for kind in KINDS:
            for s in range(4 if is_random(kind) else 1):
                psi = build_state(kind, model, n, rng)
                exact = ex.evolve(psi, T)
                for order in (1, 2):
                    a = formulas.trotter_evolve(groups, psi, T, R, order)
                    q = n // 2
                    rows.append(dict(model=model, n=n, kind=kind, sample=s, order=order, t=T, r=R,
                                     l2=metrics.l2_error(a, exact), pf=metrics.phase_free_error(a, exact),
                                     phase=metrics.relative_phase(a, exact),
                                     obs=abs(metrics.expect_z(a, n, q) - metrics.expect_z(exact, n, q))))
        print(model, n, "done", flush=True)
save("exp2_finite_time.json", rows)
