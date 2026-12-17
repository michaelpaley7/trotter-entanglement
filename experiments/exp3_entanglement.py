"""Experiment 3: does entanglement predict the one-step Trotter error? (n = 12, PF1, dt = 0.02)

Many state families spanning zero to near-maximal half-chain entanglement. For each state we record
half-chain entropy, mean 2-qubit entropy deficit, <F>, Var(F), and the l2 / phase-free errors.
"""
import numpy as np

from common import build_state, formulas, get_model, metrics, save

N, DT = 12, 0.02
FAMILIES = ([("mps chi=%d" % c, 4) for c in (1, 2, 4, 8, 16, 32, 64)]
            + [("subset s=%d" % s, 4) for s in (1, 3, 5, 7, 9, 11)]
            + [("random product", 8), ("haar", 4), ("aligned product", 1), ("neel", 1),
               ("cat (GHZ-type)", 1), ("interleaved", 4), ("interleaved cat", 4)])
rng = np.random.default_rng(31)
rows = []
for model in ["ising", "heisenberg"]:
    groups = get_model(model, N)
    ex = formulas.ExactEvolver(groups)
    for kind, reps in FAMILIES:
        for _ in range(reps):
            psi = build_state(kind, model, N, rng)
            exact = ex.evolve(psi, DT)
            a = formulas.pf1_step(groups, psi, DT)
            m, v = formulas.F_mean_var(groups, psi)
            rows.append(dict(model=model, n=N, kind=kind, S_half=metrics.half_chain_entropy(psi, N),
                             deficit2=metrics.local_entropy_deficit(psi, N, 2),
                             mean_abs=abs(m), var=v,
                             l2=metrics.l2_error(a, exact), pf=metrics.phase_free_error(a, exact)))
        print(model, kind, "done", flush=True)
save("exp3_entanglement.json", rows)
