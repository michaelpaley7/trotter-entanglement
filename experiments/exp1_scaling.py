"""Experiment 1: scaling with system size.

(a) One Trotter step (dt = 0.02), PF1 and PF2: l2 and phase-free errors vs n = 4..16.
(b) Leading-order 'order parameters' |<F>| and Var(F) vs n = 4..20 (PF1; no time evolution needed).
"""
import time

import numpy as np

from common import build_state, formulas, get_model, is_random, metrics, save

KINDS = ["aligned product", "neel", "random product", "cat (GHZ-type)", "interleaved", "mps chi=4", "haar"]
SAMPLES = {True: 6, False: 1}
DT = 0.02
rng = np.random.default_rng(11)
res = {"errors": [], "order_params": []}

for model in ["ising", "heisenberg"]:
    for n in [4, 6, 8, 10, 12, 14, 16]:
        t0 = time.time()
        groups = get_model(model, n)
        ex = formulas.ExactEvolver(groups)
        for kind in KINDS:
            rows = []
            for _ in range(SAMPLES[is_random(kind)]):
                psi = build_state(kind, model, n, rng)
                exact = ex.evolve(psi, DT)
                row = {}
                for order, step in [(1, formulas.pf1_step), (2, formulas.pf2_step)]:
                    a = step(groups, psi, DT)
                    row[f"l2_pf{order}"] = metrics.l2_error(a, exact)
                    row[f"pf_pf{order}"] = metrics.phase_free_error(a, exact)
                rows.append(row)
            agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            agg.update({k + "_std": float(np.std([r[k] for r in rows])) for k in rows[0]})
            res["errors"].append(dict(model=model, n=n, kind=kind, dt=DT, samples=len(rows), **agg))
        print(f"{model} n={n} errors done in {time.time()-t0:.1f}s", flush=True)

    for n in [4, 6, 8, 10, 12, 14, 16, 18, 20]:
        groups = get_model(model, n)
        for kind in KINDS:
            ms, vs, ss = [], [], []
            for _ in range(SAMPLES[is_random(kind)]):
                psi = build_state(kind, model, n, rng)
                m, v = formulas.F_mean_var(groups, psi)
                ms.append(abs(m))
                vs.append(v)
            res["order_params"].append(dict(model=model, n=n, kind=kind, mean_abs=float(np.mean(ms)),
                                            mean_abs_std=float(np.std(ms)), var=float(np.mean(vs)),
                                            var_std=float(np.std(vs))))
        print(f"{model} n={n} order parameters done", flush=True)

save("exp1_scaling.json", res)
