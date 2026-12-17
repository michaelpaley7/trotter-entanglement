"""Checks added after the audit: interleaved cat and exact GHZ variance up to N=20, and the tau->0 limit for Eq. (38)."""
import sys, numpy as np, time
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from trotterlab import formulas, states, metrics
from common import get_model, build_state
# 1) interleaved cat & true GHZ, Ising, leading-order quantities
rows = []
for n in [8, 10, 12, 14, 16, 18, 20]:
    g = get_model('ising', n)
    vs, ms, Ss = [], [], []
    for seed in range(3 if n <= 16 else 2):
        psi = build_state('interleaved cat', 'ising', n, np.random.default_rng(100 + seed))
        m, v = formulas.F_mean_var(g, psi); vs.append(v); ms.append(abs(m))
        if n <= 18: Ss.append(metrics.half_chain_entropy(psi, n))
    ghz = np.zeros(2**n, complex); ghz[0] = ghz[-1] = 1/np.sqrt(2)
    mg, vg = formulas.F_mean_var(g, ghz)
    rows.append((n, np.mean(vs), np.mean(ms), np.mean(Ss) if Ss else np.nan, vg, abs(mg)))
    print('n=%d  icat Var=%.2f |mean|=%.3f S_half=%.2f   GHZ Var=%.2f Var/N^2=%.4f |mean|=%.1e' % (n, np.mean(vs), np.mean(ms), np.mean(Ss) if Ss else np.nan, vg, vg/n**2, abs(mg)), flush=True)
ns = np.array([r[0] for r in rows]); 
print('icat var slope 8-20: %.2f ; 12-20: %.2f' % (np.polyfit(np.log(ns), np.log([r[1] for r in rows]), 1)[0], np.polyfit(np.log(ns[2:]), np.log([r[1] for r in rows][2:]), 1)[0]))
print('GHZ var slope 8-20: %.2f ; (hx hy)^2 = %.4f' % (np.polyfit(np.log(ns), np.log([r[4] for r in rows]), 1)[0], (0.8090*0.9045)**2))
# 2) Eq (38) asymptotics: Heisenberg Neel N=10
n = 10; g = get_model('heisenberg', n); psi = states.neel(n)
m, v = formulas.F_mean_var(g, psi); print('Heis Neel N=10: |<F>|=%.2e sqrtVar=%.3f' % (abs(m), np.sqrt(v)))
ex = formulas.ExactEvolver(g)
for tau in [0.05, 0.02, 0.01, 0.005]:
    a = formulas.trotter_evolve(g, psi, tau, 1, order=1); b = ex.evolve(psi, tau)
    print('  tau=%.3f  e/tau^2=%.3f' % (tau, np.linalg.norm(a - b)/tau**2))
