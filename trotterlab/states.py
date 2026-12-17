"""Families of input states with very different entanglement structure."""
from __future__ import annotations

from functools import reduce

import numpy as np


def basis(n: int, bits: int = 0) -> np.ndarray:
    psi = np.zeros(2**n, complex)
    psi[bits] = 1.0
    return psi


def product(qubit_states: list[np.ndarray]) -> np.ndarray:
    """Tensor product; qubit_states[q] is the state of qubit q (qubit 0 = least significant)."""
    return reduce(np.kron, list(reversed(qubit_states)))


def bloch(theta: float, phi: float) -> np.ndarray:
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])


def uniform_product(n: int, theta: float, phi: float) -> np.ndarray:
    return product([bloch(theta, phi)] * n)


def neel(n: int) -> np.ndarray:
    """|0101...>: qubit q is |q mod 2>."""
    return basis(n, sum(1 << q for q in range(n) if q % 2))


def random_product(n: int, rng) -> np.ndarray:
    qs = []
    for _ in range(n):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        qs.append(v / np.linalg.norm(v))
    return product(qs)


def random_basis(n: int, rng) -> np.ndarray:
    return basis(n, int(rng.integers(2**n)))


def ghz(n: int) -> np.ndarray:
    psi = np.zeros(2**n, complex)
    psi[0] = psi[-1] = 1 / np.sqrt(2)
    return psi


def cat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = a + b
    return v / np.linalg.norm(v)


def haar(n: int, rng) -> np.ndarray:
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def subset_phase(n: int, s: int, rng) -> np.ndarray:
    """Uniform superposition over a random set of 2^s basis strings with random phases.

    Schmidt rank across any cut is at most 2^s, so the entanglement entropy across
    every bipartition is at most s bits (cf. subset/subset-phase states in the
    quantum pseudorandomness literature).
    """
    idx = rng.choice(2**n, size=2**s, replace=False)
    psi = np.zeros(2**n, complex)
    psi[idx] = np.exp(2j * np.pi * rng.random(2**s))
    return psi / np.linalg.norm(psi)


def random_mps(n: int, chi: int, rng) -> np.ndarray:
    """Random open-boundary MPS with bond dimension chi (Gaussian tensors), contracted to a vector.

    Qubit 0 is the least-significant bit, so tensors are contracted with qubit n-1 first.
    """
    dims = [1] + [min(chi, 2 ** min(k, n - k)) for k in range(1, n)] + [1]
    psi = np.ones((1, 1), complex)  # (physical so far, right bond)
    for k in range(n):
        q = n - 1 - k  # most significant qubit first
        dl, dr = dims[k], dims[k + 1]
        A = rng.normal(size=(dl, 2, dr)) + 1j * rng.normal(size=(dl, 2, dr))
        psi = np.einsum("pa,asb->psb", psi, A).reshape(-1, dr)
    v = psi.reshape(-1)
    return v / np.linalg.norm(v)
