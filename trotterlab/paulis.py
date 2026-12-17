"""Pauli strings on n qubits and their action on statevectors.

Conventions
-----------
* Qubit 0 is the least-significant bit of the computational-basis index
  (the same convention as Qiskit).
* A Pauli term is stored as (coeff, label) where ``label`` is a dict
  {qubit: 'X' | 'Y' | 'Z'}; identity on all other qubits.
* Internally a Pauli is P = i^{n_Y} X^x Z^z with bitmasks (x, z), where n_Y is
  the number of Y factors (qubits with both bits set).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def masks(label: dict[int, str]) -> tuple[int, int, int]:
    """Return (xmask, zmask, number of Y factors) for a Pauli label."""
    x = z = ny = 0
    for q, p in label.items():
        if p == "X":
            x |= 1 << q
        elif p == "Z":
            z |= 1 << q
        elif p == "Y":
            x |= 1 << q
            z |= 1 << q
            ny += 1
        else:
            raise ValueError(f"bad Pauli letter {p!r}")
    return x, z, ny


class PauliSum:
    """A Hermitian sum of Pauli strings, sum_k c_k P_k with real c_k."""

    def __init__(self, n: int, terms: list[tuple[float, dict[int, str]]]):
        self.n = n
        self.terms = [(float(c), dict(lbl)) for c, lbl in terms]
        self._idx = np.arange(2**n, dtype=np.int64)
        self._compiled = []
        for c, lbl in self.terms:
            x, z, ny = masks(lbl)
            sign = 1.0 - 2.0 * (np.bitwise_count(self._idx & z) & 1)
            phase = (1j) ** ny
            self._compiled.append((c, x, phase * sign))

    # -- action on states ---------------------------------------------------
    def apply_term(self, k: int, psi: np.ndarray) -> np.ndarray:
        """Return P_k psi (without the coefficient)."""
        _, x, diag = self._compiled[k]
        out = np.empty_like(psi)
        out[self._idx ^ x] = diag * psi
        return out

    def matvec(self, psi: np.ndarray) -> np.ndarray:
        """Return H psi."""
        out = np.zeros_like(psi)
        for k, (c, _, _) in enumerate(self._compiled):
            out += c * self.apply_term(k, psi)
        return out

    def evolve_commuting(self, psi: np.ndarray, t: float) -> np.ndarray:
        """Return exp(-i t H) psi, assuming all terms of H mutually commute.

        Each factor exp(-i t c P) = cos(tc) I - i sin(tc) P is applied exactly.
        """
        out = psi.copy()
        for k, (c, _, _) in enumerate(self._compiled):
            th = t * c
            out = np.cos(th) * out - 1j * np.sin(th) * self.apply_term(k, out)
        return out

    # -- matrix forms ---------------------------------------------------------
    def to_sparse(self) -> sp.csr_matrix:
        dim = 2**self.n
        mat = sp.csr_matrix((dim, dim), dtype=complex)
        for c, x, diag in self._compiled:
            mat = mat + sp.csr_matrix((c * diag, (self._idx ^ x, self._idx)), shape=(dim, dim))
        return mat

    def commutes_internally(self) -> bool:
        """Check that all terms commute pairwise (symplectic product test)."""
        ms = [masks(lbl)[:2] for _, lbl in self.terms]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                (x1, z1), (x2, z2) = ms[i], ms[j]
                if (bin(x1 & z2).count("1") + bin(z1 & x2).count("1")) % 2:
                    return False
        return True

    def qiskit_label(self, k: int) -> str:
        """Big-endian Qiskit label of term k (rightmost character = qubit 0)."""
        _, lbl = self.terms[k]
        return "".join(lbl.get(q, "I") for q in reversed(range(self.n)))
