"""Qiskit construction of the same product formulas, simulated with Qiskit Aer.

Each Pauli term c P of group H_g contributes PauliEvolutionGate(P, time=c*tau),
which implements exp(-i c tau P). Terms within a group commute, so their order
inside a group does not matter.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator


def _append_group(qc: QuantumCircuit, g, tau: float):
    for k, (c, _) in enumerate(g.terms):
        qc.append(PauliEvolutionGate(Pauli(g.qiskit_label(k)), time=c * tau), range(g.n))


def product_formula_circuit(groups, t: float, r: int, order: int = 1) -> QuantumCircuit:
    n = groups[0].n
    dt = t / r
    qc = QuantumCircuit(n)
    for _ in range(r):
        if order == 1:
            for g in groups:
                _append_group(qc, g, dt)
        elif order == 2:
            for g in groups[:-1]:
                _append_group(qc, g, dt / 2)
            _append_group(qc, groups[-1], dt)
            for g in reversed(groups[:-1]):
                _append_group(qc, g, dt / 2)
        else:
            raise ValueError("order must be 1 or 2")
    return qc


def aer_evolve(groups, psi: np.ndarray, t: float, r: int, order: int = 1) -> np.ndarray:
    """Run the product-formula circuit on Aer's statevector simulator from initial state psi."""
    n = groups[0].n
    qc = QuantumCircuit(n)
    qc.set_statevector(psi)
    qc.compose(product_formula_circuit(groups, t, r, order), inplace=True)
    qc.save_statevector()
    sim = AerSimulator(method="statevector")
    from qiskit import transpile
    res = sim.run(transpile(qc, sim, optimization_level=0)).result()
    return np.asarray(res.get_statevector())
