"""Hamiltonians, each given as a list of internally commuting groups (PauliSums).

The product formula exponentiates group by group, so every group must consist
of mutually commuting Pauli terms.
"""
from __future__ import annotations

from .paulis import PauliSum

# Parameters of the "typical" mixed-field Ising model used by Zhao, Zhou and
# Childs (Nature Physics 2025): H = hx sum X + hy sum Y + J sum X X.
QIMF_TYPICAL = dict(hx=0.8090, hy=0.9045, J=1.0)


def mixed_field_ising(n: int, hx: float = 0.8090, hy: float = 0.9045, J: float = 1.0):
    """Open-chain quantum Ising model with mixed fields, split into two groups.

    A = J sum_j X_j X_{j+1} + hx sum_j X_j   (all X-type, mutually commuting)
    B = hy sum_j Y_j
    """
    A = [(J, {j: "X", j + 1: "X"}) for j in range(n - 1)] + [(hx, {j: "X"}) for j in range(n)]
    B = [(hy, {j: "Y"}) for j in range(n)]
    return [PauliSum(n, A), PauliSum(n, B)]


def heisenberg(n: int, J: float = 1.0, h: float = 0.0):
    """Open-chain Heisenberg model J sum (XX + YY + ZZ) + h sum Z, split by Pauli type."""
    gx = [(J, {j: "X", j + 1: "X"}) for j in range(n - 1)]
    gy = [(J, {j: "Y", j + 1: "Y"}) for j in range(n - 1)]
    gz = [(J, {j: "Z", j + 1: "Z"}) for j in range(n - 1)] + [(h, {j: "Z"}) for j in range(n) if h != 0]
    return [PauliSum(n, gx), PauliSum(n, gy), PauliSum(n, gz)]


MODELS = {"ising": mixed_field_ising, "heisenberg": heisenberg}
