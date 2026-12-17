"""Error metrics and entanglement diagnostics."""
from __future__ import annotations

import numpy as np


def l2_error(approx: np.ndarray, exact: np.ndarray) -> float:
    """Phase-sensitive state error ||approx - exact|| (the metric used by Zhao-Zhou-Childs)."""
    return float(np.linalg.norm(approx - exact))


def phase_free_error(approx: np.ndarray, exact: np.ndarray) -> float:
    """min_phi ||approx - e^{i phi} exact|| = sqrt(2 - 2|<exact|approx>|).

    Insensitive to a global phase, so it controls the error of every observable.
    Computed as ||approx - e^{i arg<exact|approx>} exact||, which is the same quantity
    but does not lose digits when the error is tiny (sqrt(2 - 2|ov|) cancels catastrophically).
    """
    ov = np.vdot(exact, approx)
    phase = ov / abs(ov) if abs(ov) > 0 else 1.0
    return float(np.linalg.norm(approx - phase * exact))


def relative_phase(approx: np.ndarray, exact: np.ndarray) -> float:
    return float(np.angle(np.vdot(exact, approx)))


def expect_z(psi: np.ndarray, n: int, q: int) -> float:
    idx = np.arange(2**n)
    sign = 1.0 - 2.0 * ((idx >> q) & 1)
    return float(np.sum(sign * np.abs(psi) ** 2))


def reduced_density_matrix(psi: np.ndarray, n: int, sites: list[int]) -> np.ndarray:
    """RDM on `sites`; qubit q is axis (n-1-q) of the reshaped tensor."""
    T = psi.reshape([2] * n)
    axes = [n - 1 - q for q in sites]
    rest = [a for a in range(n) if a not in axes]
    M = np.transpose(T, axes + rest).reshape(2 ** len(sites), -1)
    return M @ M.conj().T


def entropy(rho: np.ndarray) -> float:
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-14]
    return float(-np.sum(w * np.log2(w)))


def half_chain_entropy(psi: np.ndarray, n: int) -> float:
    return entropy(reduced_density_matrix(psi, n, list(range(n // 2))))


def local_entropy_deficit(psi: np.ndarray, n: int, k: int = 2) -> float:
    """Mean of (k - S) over contiguous k-qubit blocks: 0 iff every block is maximally mixed."""
    return float(np.mean([k - entropy(reduced_density_matrix(psi, n, list(range(i, i + k))))
                          for i in range(n - k + 1)]))
