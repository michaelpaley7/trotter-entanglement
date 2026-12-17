"""Volume-law GHZ-type state after Prop. 2: Haar on even sites, |0..0> / |1..1> on odd sites."""
import sys, numpy as np
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from trotterlab import formulas, states, metrics
from common import get_model, embed_even_odd
hxhy = 0.8090 * 0.9045
for n in [8, 12, 16, 20]:
    g = get_model('ising', n); vs = []; Ss = []
    for seed in range(2):
        chi = states.haar((n + 1) // 2, np.random.default_rng(200 + seed))
        a = embed_even_odd(n, chi, np.array([1, 0], complex)); b = embed_even_odd(n, chi, np.array([0, 1], complex))
        psi = (a + b) / np.sqrt(2)
        m, v = formulas.F_mean_var(g, psi); vs.append(v)
        if n <= 16: Ss.append(metrics.half_chain_entropy(psi, n))
    print('n=%d Var=%.1f  bound (hxhy*N/2)^2=%.1f  ratio=%.2f  S_half=%s' % (n, np.mean(vs), (hxhy*n/2)**2, np.mean(vs)/(hxhy*n/2)**2, ('%.2f' % np.mean(Ss)) if Ss else '-'))
