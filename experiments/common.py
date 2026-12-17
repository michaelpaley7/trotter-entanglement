"""Shared helpers for the experiments: state constructors by name and the 'aligned' product state."""
from __future__ import annotations

import functools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trotterlab import formulas, metrics, models, states  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data")
FIGS = os.path.join(ROOT, "figures")


def get_model(name: str, n: int):
    if name == "ising":
        return models.mixed_field_ising(n)
    if name == "heisenberg":
        return models.heisenberg(n, J=1.0, h=0.0)
    raise ValueError(name)


@functools.lru_cache(maxsize=None)
def aligned_angles(model: str, n_probe: int = 8, grid: int = 40):
    """Uniform product state (theta, phi) maximizing |<F>| per qubit (the 'aligned' worst-case direction)."""
    groups = get_model(model, n_probe)
    best = (0.0, 0.0, -1.0)
    for th in np.linspace(0, np.pi, grid):
        for ph in np.linspace(0, 2 * np.pi, 2 * grid, endpoint=False):
            psi = states.uniform_product(n_probe, th, ph)
            m, _ = formulas.F_mean_var(groups, psi)
            if abs(m) > best[2]:
                best = (th, ph, abs(m))
    return best[0], best[1]


def partner_angles(model: str):
    """Uniform product direction whose mean error <F> is exactly minus that of the aligned state.

    Mixed-field Ising: every term of F contains exactly one Z, so reflecting z -> -z flips <F>.
    Heisenberg: every term of F is a product of three distinct Paulis, so the antipode flips <F>.
    """
    th, ph = aligned_angles(model)
    if model == "ising":
        return np.pi - th, ph
    return np.pi - th, ph + np.pi


def embed_even_odd(n: int, even_vec: np.ndarray, odd_qubit: np.ndarray) -> np.ndarray:
    """State with `even_vec` on qubits 0,2,4,... and the single-qubit state `odd_qubit` on every odd qubit."""
    ev = [q for q in range(n) if q % 2 == 0]
    od = [q for q in range(n) if q % 2 == 1]
    T = even_vec.reshape([2] * len(ev))  # axis i <-> qubit ev[len(ev)-1-i]
    for _ in od:
        T = np.multiply.outer(T, odd_qubit)
    # current axis order: even qubits (most significant first), then odd qubits in order od[0], od[1], ...
    cur = [ev[len(ev) - 1 - i] for i in range(len(ev))] + od
    target = list(reversed(range(n)))  # axis a <-> qubit n-1-a
    perm = [cur.index(q) for q in target]
    return np.transpose(T, perm).reshape(-1)


def build_state(kind: str, model: str, n: int, rng):
    th, ph = aligned_angles(model)
    up = states.bloch(th, ph)
    down = states.bloch(*partner_angles(model))
    if kind == "aligned product":
        return states.product([up] * n)
    if kind == "neel":
        return states.neel(n)
    if kind == "random product":
        return states.random_product(n, rng)
    if kind == "cat (GHZ-type)":
        return states.cat(states.product([up] * n), states.product([down] * n))
    if kind == "interleaved":
        return embed_even_odd(n, states.haar((n + 1) // 2, rng), up)
    if kind == "interleaved cat":
        ev = states.haar((n + 1) // 2, rng)
        return states.cat(embed_even_odd(n, ev, up), embed_even_odd(n, ev, down))
    if kind == "haar":
        return states.haar(n, rng)
    if kind.startswith("mps chi="):
        return states.random_mps(n, int(kind.split("=")[1]), rng)
    if kind.startswith("subset s="):
        return states.subset_phase(n, int(kind.split("=")[1]), rng)
    raise ValueError(kind)


RANDOM_KINDS = {"random product", "interleaved", "interleaved cat", "haar"}


def is_random(kind: str) -> bool:
    return kind in RANDOM_KINDS or kind.startswith("mps") or kind.startswith("subset")


def save(name: str, obj):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name: str):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)
