"""Reference implementations for the tests: the SDP of the paper without any symmetry reduction, and test states."""

from __future__ import annotations

import itertools
import math
import warnings

import cvxpy as cp
import numpy as np

from entanglement_bounds import SymmetricPolynomial
from entanglement_bounds.solvers import QICS


def permutation_matrix(dims: list[int], perm: list[int]) -> np.ndarray:
    """P with P |x_0 ... x_{q-1}> = |x_{perm[0]} ... x_{perm[q-1]}> (register perm[t] moved to slot t)."""
    n = math.prod(dims)
    idx = np.arange(n).reshape(dims).transpose(perm).reshape(-1)
    P = np.zeros((n, n))
    P[np.arange(n), idx] = 1
    return P


def brute_force_bound(rho, dims, polynomial: SymmetricPolynomial, k: int, m: int) -> float:
    """min tr((O_P (x) 1_B) Phi) over Phi on (C^dA (x) C^dB)^{ot k} (x) (C^dA)^{ot (m-k)}, with every constraint of the
    paper written out on the full space: Bose symmetry of the k full copies, the marginal, permutation invariance of
    tr_B Phi under every transposition of Alice copies, and every partial transpose."""
    dA, dB = dims
    e = m - k
    regs = [dA, dB] * k + [dA] * e  # A_1 B_1 ... A_k B_k A'_1 ... A'_e
    n = math.prod(regs)
    real = not np.iscomplexobj(rho)
    Phi = cp.Variable((n, n), symmetric=True) if real else cp.Variable((n, n), hermitian=True)
    cons = [Phi >> 0]

    # Bose symmetry of the full copies: Phi P = Phi for every transposition P of two full copies.
    for t in range(k - 1):
        perm = list(range(len(regs)))
        perm[2 * t], perm[2 * t + 2] = perm[2 * t + 2], perm[2 * t]
        perm[2 * t + 1], perm[2 * t + 3] = perm[2 * t + 3], perm[2 * t + 1]
        cons.append(Phi @ permutation_matrix(regs, perm) == Phi)

    # Marginal.
    X = Phi
    dims_now = list(regs)
    for t in range(len(regs) - 1, 1, -1):
        X = cp.partial_trace(X, dims_now, axis=t)
        dims_now.pop()
    cons.append(X == rho)

    # tr_B Phi invariant under all transpositions of Alice copies.
    XA, dims_now = Phi, list(regs)
    for t in reversed(range(k)):
        XA = cp.partial_trace(XA, dims_now, axis=2 * t + 1)
        dims_now.pop(2 * t + 1)
    for a, b in itertools.combinations(range(m), 2):
        perm = list(range(m))
        perm[a], perm[b] = b, a
        P = permutation_matrix([dA] * m, perm)
        cons.append(P @ XA @ P.T == XA)

    # Every partial transpose (a cut and its complement are equivalent: fix copy 0 outside S).
    copies = [[2 * t, 2 * t + 1] for t in range(k)] + [[2 * k + t] for t in range(e)]
    for size in range(1, m):
        for S in itertools.combinations(range(1, m), size):
            Y = Phi
            for c in S:
                for reg in copies[c]:
                    Y = cp.partial_transpose(Y, regs, axis=reg)
            cons.append((Y + Y.H) / 2 >> 0 if not real else (Y + Y.T) / 2 >> 0)

    O = np.kron(polynomial.observable(dA), np.eye(dA ** (m - polynomial.degree)))
    obj = cp.real(cp.trace(O @ XA)) if not real else cp.trace(O @ XA)
    problem = cp.Problem(cp.Minimize(obj), cons)
    # QICS is the most accurate here, but fails on a few of these unreduced (and degenerate) problems.
    try:
        problem.solve(solver=QICS())
    except cp.error.SolverError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "solution may be inaccurate": the tests compare at 1e-6
            problem.solve(solver="CLARABEL")
    return float(problem.value)


# ---------------------------------------------------------------------- states
def werner(p: float) -> np.ndarray:
    """p |Phi+><Phi+| + (1 - p) 1/4 on two qubits."""
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    return p * np.outer(bell, bell) + (1 - p) * np.eye(4) / 4


def tiles_upb() -> np.ndarray:
    """The bound entangled state from the Tiles unextendible product basis (rank 4, 3 x 3)."""
    e = np.eye(3)
    vectors = [
        np.kron(e[0], e[0] - e[1]),
        np.kron(e[2], e[1] - e[2]),
        np.kron(e[0] - e[1], e[2]),
        np.kron(e[1] - e[2], e[0]),
        np.kron(e.sum(0), e.sum(0)),
    ]
    rho = np.eye(9)
    for v in vectors:
        rho -= np.outer(v, v) / (v @ v)
    return rho / 4


def random_state(D: int, rank: int, rng: np.random.Generator, real: bool = False) -> np.ndarray:
    X = rng.normal(size=(D, rank)) + (0 if real else 1j * rng.normal(size=(D, rank)))
    rho = X @ X.conj().T
    return rho / np.trace(rho).real


def concurrence(rho: np.ndarray) -> float:
    """Wootters' concurrence of a two-qubit state."""
    Y = np.array([[0, -1j], [1j, 0]])
    R = rho @ np.kron(Y, Y) @ rho.conj() @ np.kron(Y, Y)
    s = np.sqrt(np.maximum(np.sort(np.linalg.eigvals(R).real)[::-1], 0))
    return float(max(0.0, s[0] - s[1] - s[2] - s[3]))
