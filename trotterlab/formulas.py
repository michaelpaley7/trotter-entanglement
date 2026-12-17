"""Product formulas, exact evolution, and the leading-order Trotter error operator.

Ordering convention: groups H_1, ..., H_G are applied in that order, so
    S_1(dt) = e^{-i H_G dt} ... e^{-i H_1 dt}            (first order, PF1)
    S_2(dt) = e^{-i H_1 dt/2} ... e^{-i H_G dt} ... e^{-i H_1 dt/2}   (Strang, PF2)

By the Baker-Campbell-Hausdorff formula,
    S_1(dt) = exp(-i H dt + dt^2 F + O(dt^3)),   F = (1/2) sum_{j<k} [H_j, H_k],
which is anti-Hermitian. Hence S_1(dt) - e^{-iH dt} = dt^2 F + O(dt^3).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import expm_multiply

from .paulis import PauliSum


def pf1_step(groups: list[PauliSum], psi: np.ndarray, dt: float) -> np.ndarray:
    for g in groups:
        psi = g.evolve_commuting(psi, dt)
    return psi


def pf2_step(groups: list[PauliSum], psi: np.ndarray, dt: float) -> np.ndarray:
    for g in groups[:-1]:
        psi = g.evolve_commuting(psi, dt / 2)
    psi = groups[-1].evolve_commuting(psi, dt)
    for g in reversed(groups[:-1]):
        psi = g.evolve_commuting(psi, dt / 2)
    return psi


STEPS = {1: pf1_step, 2: pf2_step}


def trotter_evolve(groups, psi, t, r, order=1, return_path=False):
    """Apply r steps of the order-`order` product formula for total time t."""
    step = STEPS[order]
    dt = t / r
    path = [psi]
    for _ in range(r):
        psi = step(groups, psi, dt)
        if return_path:
            path.append(psi)
    return (psi, path) if return_path else psi


class ExactEvolver:
    """Exact e^{-iHt} psi via sparse Krylov/Taylor action (scipy expm_multiply)."""

    def __init__(self, groups: list[PauliSum]):
        self.H = sum(g.to_sparse() for g in groups).tocsr()

    def evolve(self, psi, t):
        return expm_multiply(-1j * t * self.H, psi)

    def path(self, psi, t, r):
        """States psi_m = e^{-iH m t/r} psi for m = 0..r."""
        dt = t / r
        out = [psi]
        for _ in range(r):
            psi = expm_multiply(-1j * dt * self.H, psi)
            out.append(psi)
        return out


def F_apply(groups: list[PauliSum], psi: np.ndarray) -> np.ndarray:
    """Leading-order PF1 error operator applied to psi: F psi, F = (1/2) sum_{j<k} [H_j, H_k]."""
    out = np.zeros_like(psi)
    hpsi = [g.matvec(psi) for g in groups]
    for j in range(len(groups)):
        for k in range(j + 1, len(groups)):
            out += 0.5 * (groups[j].matvec(hpsi[k]) - groups[k].matvec(hpsi[j]))
    return out


def F_mean_var(groups, psi):
    """Return (<F>, Var(F)) with Var(F) = <F^dag F> - |<F>|^2 for the PF1 error operator."""
    fpsi = F_apply(groups, psi)
    mean = np.vdot(psi, fpsi)
    second = np.vdot(fpsi, fpsi).real
    return mean, max(second - abs(mean) ** 2, 0.0)
