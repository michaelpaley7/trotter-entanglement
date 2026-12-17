"""Numerical checks of the leading-order theory (Section 3 of the report).

Lemma 1 (one step):  l2 error ~ dt^2 sqrt(|<F>|^2 + Var F),  phase-free error ~ dt^2 sqrt(Var F).
Lemma 2 (r steps):   relative phase ~ dt^2 sum_m Im<F>_{psi_m};  errors from the accumulated
                     operator K psi = dt^2 sum_m U^{r-m} F psi_m (computed in the final frame).
"""
import numpy as np

from common import build_state, formulas, get_model, metrics, save

rng = np.random.default_rng(2026)
KINDS = ["aligned product", "neel", "random product", "cat (GHZ-type)", "interleaved",
         "interleaved cat", "mps chi=4", "haar"]
out = {"lemma1": [], "lemma2": []}

for model in ["ising", "heisenberg"]:
    n = 10
    groups = get_model(model, n)
    ex = formulas.ExactEvolver(groups)
    print(f"\n=== {model}, n={n} ===")
    print("Lemma 1 (one PF1 step, dt=0.02): actual / predicted")
    for kind in KINDS:
        psi = build_state(kind, model, n, rng)
        dt = 0.02
        a, e = formulas.pf1_step(groups, psi, dt), ex.evolve(psi, dt)
        mean, var = formulas.F_mean_var(groups, psi)
        l2, pf = metrics.l2_error(a, e), metrics.phase_free_error(a, e)
        pl2, ppf = dt**2 * np.sqrt(abs(mean) ** 2 + var), dt**2 * np.sqrt(var)
        print(f"  {kind:18s} l2 {l2:.3e}/{pl2:.3e} ({l2/pl2:.3f})   phase-free {pf:.3e}/{ppf:.3e} ({pf/ppf:.3f})"
              f"   |<F>|={abs(mean):6.2f} Var={var:7.2f} S_half={metrics.half_chain_entropy(psi, n):.2f}")
        out["lemma1"].append(dict(model=model, n=n, kind=kind, dt=dt, l2=l2, pf=pf, pred_l2=pl2, pred_pf=ppf,
                                  mean_abs=abs(mean), mean_imag=mean.imag, var=var,
                                  S_half=metrics.half_chain_entropy(psi, n)))

    print("Lemma 2 (PF1, t=1, r=20): actual vs accumulated-operator prediction")
    t, r = 1.0, 20
    dt = t / r
    U1 = lambda v: ex.evolve(v, dt)  # noqa: E731
    for kind in ["aligned product", "neel", "random product", "cat (GHZ-type)", "haar"]:
        psi = build_state(kind, model, n, rng)
        acc = np.zeros_like(psi)
        phase_pred = 0.0
        cur = psi.copy()
        for m in range(r):
            Fp = formulas.F_apply(groups, cur)
            phase_pred += dt**2 * np.vdot(cur, Fp).imag
            acc = U1(acc + dt**2 * Fp)
            cur = U1(cur)
        exact = cur
        approx = formulas.trotter_evolve(groups, psi, t, r, 1)
        mean_acc = np.vdot(exact, acc)  # <psi|K|psi> expressed in the final frame
        pl2 = np.linalg.norm(acc)
        ppf = np.sqrt(max(pl2**2 - abs(mean_acc) ** 2, 0))
        l2, pf = metrics.l2_error(approx, exact), metrics.phase_free_error(approx, exact)
        ph = metrics.relative_phase(approx, exact)
        print(f"  {kind:18s} phase {ph:+.4f}/{phase_pred:+.4f}  l2 {l2:.4f}/{pl2:.4f}  phase-free {pf:.4f}/{ppf:.4f}")
        out["lemma2"].append(dict(model=model, n=n, kind=kind, t=t, r=r, phase=ph, phase_pred=phase_pred,
                                  l2=l2, pred_l2=pl2, pf=pf, pred_pf=ppf))

print("\nLemma 2 convergence in r (ising, n=10, t=1): predicted/actual -> 1 as dt -> 0")
out["lemma2_convergence"] = []
model, n, t = "ising", 10, 1.0
groups = get_model(model, n)
ex = formulas.ExactEvolver(groups)
for kind in ["aligned product", "cat (GHZ-type)"]:
    psi = build_state(kind, model, n, np.random.default_rng(5))
    for r in [20, 50, 100, 200]:
        dt = t / r
        acc = np.zeros_like(psi)
        phase_pred = 0.0
        cur = psi.copy()
        for m in range(r):
            Fp = formulas.F_apply(groups, cur)
            phase_pred += dt**2 * np.vdot(cur, Fp).imag
            acc = ex.evolve(acc + dt**2 * Fp, dt)
            cur = ex.evolve(cur, dt)
        approx = formulas.trotter_evolve(groups, psi, t, r, 1)
        mean_acc = np.vdot(cur, acc)
        pl2 = np.linalg.norm(acc)
        ppf = np.sqrt(max(pl2**2 - abs(mean_acc) ** 2, 0))
        l2, pf = metrics.l2_error(approx, cur), metrics.phase_free_error(approx, cur)
        ph = metrics.relative_phase(approx, cur)
        print(f"  {kind:16s} r={r:3d}  phase ratio {phase_pred/ph:.3f}  l2 ratio {pl2/l2:.3f}  phase-free ratio {ppf/pf:.3f}")
        out["lemma2_convergence"].append(dict(kind=kind, r=r, phase=ph, phase_pred=phase_pred, l2=l2,
                                              pred_l2=pl2, pf=pf, pred_pf=ppf))

save("theory_checks.json", out)
