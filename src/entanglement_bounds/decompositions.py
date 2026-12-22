r"""Decompositions of $\rho$ extracted from a solved relaxation (Sec. VII and Appendix H of the paper).

When the relaxation is tight, the full copies of its optimal variable are
$\Omega_k = \sum_i p_i\, |\psi_i\rangle\langle\psi_i|^{\otimes k}$, and for $k \ge 3$ this
decomposition is unique when the $|\psi_i\rangle\langle\psi_i|$ are linearly independent
(Kruskal). `extract_decomposition` recovers it:

1. $\Omega_k$ is written in an orthonormal basis $\{G_\mu\}$ of Hermitian operators on
   $\mathrm{supp}\,\rho$, giving a real symmetric tensor
   $T_{\mu_1 \dots \mu_k} = \mathrm{tr}((G_{\mu_1} \otimes \dots \otimes G_{\mu_k})\Omega_k)
   \approx \sum_i p_i\, x_i^{\otimes k}$,
   where $x_i$ are the coordinates of $|\psi_i\rangle\langle\psi_i|$;
2. a symmetric CP decomposition of $T$ is found by Jennrich's algorithm (exact without noise)
   and refined by alternating least squares; each $x_i$ is turned back into the top
   eigenvector $|c_i\rangle$ of $\sum_\mu x_{i\mu} G_\mu$;
3. the result decomposes $\sigma = \sum_i p_i |c_i\rangle\langle c_i|$, close to $\rho$. It is
   repaired into an exact decomposition of $\rho$ with
   $|\varphi_i\rangle = \rho^{1/2}\sigma^{-1/2}\sqrt{p_i}\,|c_i\rangle$, which satisfies
   $\sum_i |\varphi_i\rangle\langle\varphi_i| = \rho$ whenever $\sigma$ is invertible on $\mathrm{supp}\,\rho$.

The repaired decomposition is a genuine decomposition of $\rho$ (up to rounding, reported as
``rho_error``), whatever the quality of the fit, so every average over it is an upper bound on
the corresponding convex roof.

When the optimum is reached by many decompositions, the solver returns a mixture of them, of
too high rank to be extracted well; `reduce_rank` first moves the solution to a low-rank point
of the optimal face. The steps are also available separately: `decompose_tensor_power` for an
operator that does not come from a `Relaxation`, and `repair_decomposition` for step 3.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import reduce
from typing import Any

import cvxpy as cp
import numpy as np

from .relaxation import Relaxation
from .solvers import default_solver


@dataclass(frozen=True)
class Decomposition:
    r"""A decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$."""

    probabilities: np.ndarray
    """The weights $p_i > 0$, summing to 1."""
    states: np.ndarray
    r"""The unit vectors $|\psi_i\rangle$ on $\mathbb{C}^{d_A} \otimes \mathbb{C}^{d_B}$, one per column."""
    rho_error: float
    r"""The trace distance between $\sum_i p_i |\psi_i\rangle\langle\psi_i|$ and $\rho$."""
    fit_error: float = 0.0
    r"""The relative error of the CP fit of $\Omega_k$, before the repair (0 if not extracted from a relaxation)."""

    def spectra(self, dims: tuple[int, int]) -> np.ndarray:
        r"""The entanglement spectra of the states, sorted decreasingly, one row of length $d_A$ per state."""
        dA, dB = dims
        out = np.zeros((self.states.shape[1], dA))
        for i, psi in enumerate(self.states.T):
            s = np.linalg.svd(psi.reshape(dA, dB), compute_uv=False) ** 2
            out[i, : len(s)] = s[:dA]
        return out

    def average(self, function, dims: tuple[int, int]) -> float:
        r"""$\sum_i p_i F(\alpha_i)$ for a function $F$ of the entanglement spectrum."""
        return float(sum(p * function(a) for p, a in zip(self.probabilities, self.spectra(dims))))


def extract_decomposition(
    relaxation: Relaxation, *, rank_tol: float = 1e-6, restarts: int = 5, seed: int = 0
) -> Decomposition | None:
    r"""Extract a decomposition of $\rho$ from the current value of a solved `Relaxation`.

    Args:
        relaxation: a `Relaxation` with $k \ge 3$ whose variables hold a solution (after
            `Relaxation.minimize` or any cvxpy solve that includes its constraints).
        rank_tol: eigenvalues of $\Omega_k$ below ``rank_tol`` (it has unit trace) are treated as
            zero; the number of terms is the rank of $\Omega_k$.
        restarts: the number of random starts of Jennrich's algorithm; the best fit is kept.
        seed: seed of the random starts.

    Returns:
        The repaired `Decomposition`, or ``None`` when $\Omega_k$ has more than $r^2$ terms
        ($r = \mathrm{rank}\,\rho$), beyond the reach of the method.

    Examples:
        >>> import numpy as np
        >>> from entanglement_bounds import Relaxation, linear_entropy
        >>> rho = np.diag([0.5, 0, 0, 0.5])                   # (|00><00| + |11><11|) / 2
        >>> R = Relaxation(rho, (2, 2), k=3)
        >>> R.minimize(linear_entropy()).value < 1e-8
        True
        >>> decomposition = extract_decomposition(R)
        >>> np.round(decomposition.probabilities, 6), decomposition.rho_error < 1e-8
        (array([0.5, 0.5]), True)
    """
    if relaxation.k < 3:
        raise ValueError(f"extracting a decomposition needs k >= 3, but k = {relaxation.k}.")
    if any(Y.value is None for Y in relaxation.variables):
        raise ValueError("the relaxation has not been solved.")
    return _decompose(
        _full_copies(relaxation), relaxation.k, relaxation._rho_r, relaxation._support, rank_tol, restarts, seed
    )


def decompose_tensor_power(
    omega: np.ndarray,
    rho: np.ndarray,
    k: int,
    *,
    rank_tol: float = 1e-6,
    restarts: int = 5,
    seed: int = 0,
    tol: float = 1e-9,
) -> Decomposition | None:
    r"""A decomposition of $\rho$ from an operator $\Omega \approx \sum_i p_i |\psi_i\rangle\langle\psi_i|^{\otimes k}$.

    The same extraction as `extract_decomposition`, for an operator that does not come from a
    `Relaxation` (another solver, or a model of the decomposition). $\Omega$ is restricted to
    $(\mathrm{supp}\,\rho)^{\otimes k}$, decomposed, and the result repaired into an exact
    decomposition of $\rho$ with `repair_decomposition`.

    Args:
        omega: $\Omega$ on $(\mathbb{C}^D)^{\otimes k}$, a $D^k \times D^k$ positive matrix of unit
            trace, with $D$ the dimension of $\rho$.
        rho: the $D \times D$ density matrix.
        k: the number of copies, at least 3.
        rank_tol: eigenvalues of $\Omega$ below ``rank_tol`` times the largest are treated as zero;
            the number of terms is the rank of $\Omega$.
        restarts: the number of random starts of Jennrich's algorithm; the best fit is kept.
        seed: seed of the random starts.
        tol: eigenvalues of $\rho$ below ``tol`` are treated as zero.

    Returns:
        The repaired `Decomposition`, or ``None`` when $\Omega$ has more than $r^2$ terms
        ($r = \mathrm{rank}\,\rho$) or the fitted states do not span $\mathrm{supp}\,\rho$.

    Examples:
        >>> import numpy as np
        >>> from functools import reduce
        >>> states = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 1] / np.sqrt(2)]).T
        >>> p = np.array([0.5, 0.3, 0.2])
        >>> rho = (states * p) @ states.T
        >>> omega = sum(w * reduce(np.kron, [np.outer(s, s)] * 3) for w, s in zip(p, states.T))
        >>> d = decompose_tensor_power(omega, rho, 3)
        >>> np.sort(np.round(d.probabilities, 8)), d.rho_error < 1e-12
        (array([0.2, 0.3, 0.5]), True)
    """
    k = int(k)
    if k < 3:
        raise ValueError(f"extracting a decomposition needs k >= 3, but k = {k}.")
    rho = np.asarray(rho)
    D = rho.shape[0]
    omega = np.asarray(omega)
    if omega.shape != (D**k, D**k):
        raise ValueError(f"omega must be {D**k} x {D**k} for k = {k} copies of C^{D}, not {omega.shape}.")
    support, rho_r = _support_of(rho, tol)
    if support is not None:
        Uk = reduce(np.kron, [support] * k)
        omega = Uk.conj().T @ omega @ Uk
    return _decompose(omega, k, rho_r, support, rank_tol, restarts, seed)


def repair_decomposition(
    probabilities: np.ndarray, states: np.ndarray, rho: np.ndarray, *, tol: float = 1e-9
) -> Decomposition | None:
    r"""Turn an approximate decomposition of $\rho$ into an exact one.

    The ensemble $\{p_i, |c_i\rangle\}$ decomposes some $\sigma = \sum_i p_i |c_i\rangle\langle c_i|$
    close to $\rho$. The vectors $|\varphi_i\rangle = \rho^{1/2}\sigma^{-1/2}\sqrt{p_i}\,|c_i\rangle$
    (on $\mathrm{supp}\,\rho$) satisfy $\sum_i |\varphi_i\rangle\langle\varphi_i| = \rho$ exactly
    whenever $\sigma$ is invertible on $\mathrm{supp}\,\rho$, and stay close to the $\sqrt{p_i}|c_i\rangle$
    when $\sigma \approx \rho$.

    Args:
        probabilities: the weights $p_i$.
        states: the vectors $|c_i\rangle$, one per column ($D \times n$).
        rho: the $D \times D$ density matrix.
        tol: eigenvalues of $\rho$ below ``tol`` are treated as zero.

    Returns:
        The exact `Decomposition` (its ``rho_error`` is rounding only), or ``None`` when
        $\sigma$ is singular on $\mathrm{supp}\,\rho$.

    Examples:
        >>> import numpy as np
        >>> rho = np.diag([0.6, 0.4])
        >>> d = repair_decomposition([0.5, 0.5], np.eye(2), rho)    # sigma = I/2, not rho
        >>> np.round(d.probabilities, 12), d.rho_error < 1e-15
        (array([0.6, 0.4]), True)
    """
    rho = np.asarray(rho)
    states = np.asarray(states)
    p = np.asarray(probabilities, dtype=float)
    support, rho_r = _support_of(rho, tol)
    C = states if support is None else support.conj().T @ states
    norms = np.linalg.norm(C, axis=0)
    keep = norms > 1e-12
    return _repair(p[keep], C[:, keep] / norms[keep], rho_r, support, 0.0)


def reduce_rank(
    relaxation: Relaxation,
    constraints: Iterable[cp.Constraint] = (),
    *,
    iterations: int = 6,
    delta: float = 1e-2,
    perturbation: float = 0.1,
    rank_tol: float = 1e-6,
    seed: int = 0,
    solver: str | Any | None = None,
    **solver_options: Any,
) -> Iterator[int]:
    r"""Lower the rank of the full copies $\Omega_k$ of a solved relaxation, keeping ``constraints``.

    An interior-point solver returns a solution of maximal rank on the optimal face, which mixes
    all the optimal decompositions, and a mixture of too many terms cannot be extracted.
    Reweighted trace minimization pushes it towards a vertex of the face: each step solves

    $$
    \min\ \mathrm{tr}(W_t\, \Omega_k) \quad\text{s.t. the relaxation and ``constraints``},
    \qquad W_t \propto (\Omega_k^{(t)} + \delta\, \mathbb{1})^{-1},
    $$

    where $\Omega_k^{(t)}$ is the previous solution, so that small eigenvalues are pushed to zero.
    A random positive matrix of relative size ``perturbation`` is added to $W_t$: minimizing a
    generic linear function over the optimal face ends at a vertex, which has low rank, and it
    breaks the symmetry of solutions such as $\Omega_k \propto \mathbb{1}$, where
    $\mathrm{tr}(W_t\,\Omega_k)$ would otherwise be constant.
    ``constraints`` keep the solution (nearly) optimal, for instance
    ``[R.expectation(P) <= value + 1e-6]`` after ``value = R.minimize(P).value``.

    This is a generator: after each step the relaxation holds the new solution, and it yields
    the rank of $\Omega_k$, so that the caller can extract a decomposition, and stop, at every
    step. It stops by itself after ``iterations`` steps, when $\Omega_k$ no longer changes, or
    when a solve fails.

    Args:
        relaxation: a solved `Relaxation` (its variables hold a solution).
        constraints: extra cvxpy constraints, which may involve other variables.
        iterations: the largest number of steps.
        delta: the regularization $\delta$ of the weights.
        perturbation: the relative size of the random part of the weights (0 for none).
        rank_tol: eigenvalues of $\Omega_k$ below ``rank_tol`` count as zero in the rank.
        seed: seed of the random part of the weights.
        solver: a cvxpy solver; `default_solver()` when omitted.
        **solver_options: passed to ``cvxpy.Problem.solve``.

    Yields:
        The rank of $\Omega_k$ after each step.

    Examples:
        The maximally mixed two-qubit state has many product decompositions, so the roof of the
        linear entropy (0) is reached on a large face. The first solution mixes them, with
        $\Omega_3$ of rank 16, and the decomposition extracted from it is far from optimal:

        >>> import numpy as np
        >>> from entanglement_bounds import Relaxation, linear_entropy
        >>> R = Relaxation(np.eye(4) / 4, (2, 2), k=3)
        >>> P, S_L = linear_entropy(), lambda a: 1 - np.sum(a**2)
        >>> value = R.minimize(P).value
        >>> extract_decomposition(R).average(S_L, (2, 2)) > 1e-3
        True
        >>> ranks = list(reduce_rank(R, [R.expectation(P) <= value + 1e-6]))
        >>> ranks[-1]                      # four product states, an orthonormal product basis
        4
        >>> extract_decomposition(R).average(S_L, (2, 2)) < 1e-5
        True
    """
    R = relaxation
    if any(Y.value is None for Y in R.variables):
        raise ValueError("the relaxation has not been solved.")
    S = R._S
    W = cp.Parameter((S, S), symmetric=R.is_real, hermitian=not R.is_real)
    omega = 0
    for mu, Y in zip(R.blocks, R.variables):
        f, w = len(R._schur[mu]), R._schur[mu][0].shape[1]
        omega = omega + f * (cp.partial_trace(Y, [S, w], axis=1) if w > 1 else Y)
    objective = cp.trace(W @ omega) if R.is_real else cp.real(cp.trace(W @ omega))
    problem = cp.Problem(cp.Minimize(objective), R.constraints + list(constraints))
    solver = solver or default_solver()
    rng = np.random.default_rng(seed)
    current = _omega_sym(R)
    for _ in range(iterations):
        Winv = np.linalg.inv(current + delta * np.eye(S))
        Winv = (Winv + Winv.conj().T) / 2
        Winv = Winv / np.linalg.norm(Winv, 2)
        if perturbation > 0:
            G = rng.normal(size=(S, S)) + (0 if R.is_real else 1j * rng.normal(size=(S, S)))
            G = G @ G.conj().T
            Winv = Winv + perturbation * G / np.linalg.norm(G, 2)
        W.value = Winv.real if R.is_real else Winv
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                problem.solve(solver=solver, **solver_options)
            except cp.SolverError:
                return
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return
        previous, current = current, _omega_sym(R)
        yield _rank(current, rank_tol)
        if np.linalg.norm(current - previous) < 1e-7:
            return


def _rank(omega: np.ndarray, rank_tol: float) -> int:
    return int(np.count_nonzero(np.linalg.eigvalsh(omega) > rank_tol))


def _support_of(rho: np.ndarray, tol: float) -> tuple[np.ndarray | None, np.ndarray]:
    """The isometry onto supp(rho) (None when rho has full rank) and rho on it."""
    w, V = np.linalg.eigh(rho)
    keep = w > tol
    if keep.all():
        return None, rho
    U = V[:, keep]
    return U, np.diag(w[keep]).astype(rho.dtype)


def _full_copies(relaxation: Relaxation) -> np.ndarray:
    r"""$\Omega_k$ on $(\mathbb{C}^r)^{\otimes k}$ at the current value of the relaxation (extra copies traced out)."""
    omega = _omega_sym(relaxation)
    Vk = relaxation._Vk  # S x r^k, its rows an orthonormal basis of Sym^k(C^r)
    return np.asarray(Vk.T @ (Vk.T @ omega.T).T)  # Vk^T omega Vk


def _omega_sym(R: Relaxation) -> np.ndarray:
    r"""$\Omega_k$ in the basis of $\mathrm{Sym}^k(\mathbb{C}^r)$: $\sum_\mu f^\mu\, \mathrm{tr}_2 Y_\mu$."""
    S = R._S
    omega = np.zeros((S, S), dtype=complex)
    for mu, Y in zip(R.blocks, R.variables):
        f, w = len(R._schur[mu]), R._schur[mu][0].shape[1]
        omega += f * np.trace(np.asarray(Y.value).reshape(S, w, S, w), axis1=1, axis2=3)
    omega = (omega + omega.conj().T) / 2
    return omega.real if R.is_real else omega


def _decompose(
    omega: np.ndarray,
    k: int,
    rho_r: np.ndarray,
    support: np.ndarray | None = None,
    rank_tol: float = 1e-6,
    restarts: int = 5,
    seed: int = 0,
) -> Decomposition | None:
    r"""Decompose $\Omega_k \approx \sum_i p_i (|c_i\rangle\langle c_i|)^{\otimes k}$ on the support, then repair it.

    Args:
        omega: $\Omega_k$, an $r^k \times r^k$ positive matrix of unit trace.
        k: the number of copies, at least 3.
        rho_r: $\rho$ on its support, $r \times r$.
        support: the $D \times r$ isometry onto $\mathrm{supp}\,\rho$ (``None`` for the identity).
        rank_tol, restarts, seed: as in `extract_decomposition`.
    """
    r = rho_r.shape[0]
    rng = np.random.default_rng(seed)
    eigenvalues = np.linalg.eigvalsh(omega)
    n_terms = int(np.count_nonzero(eigenvalues > rank_tol * max(1.0, eigenvalues.max())))
    if n_terms > r * r or n_terms == 0:
        return None
    if r == 1:
        weights, C, fit_error = np.ones(1), np.ones((1, 1), dtype=complex), 0.0
    else:
        G = hermitian_basis(r)
        T = _coordinates(omega, G, k)
        X, w, fit_error = _symmetric_cp(T, n_terms, rng, restarts)
        weights, C = _to_states(X, w, G, k)
    return _repair(weights, C, rho_r, support, fit_error)


def hermitian_basis(r: int) -> np.ndarray:
    r"""An orthonormal basis of the $r \times r$ Hermitian matrices (Hilbert–Schmidt), as an ``(r*r, r, r)`` array."""
    out = []
    for i in range(r):
        E = np.zeros((r, r), dtype=complex)
        E[i, i] = 1
        out.append(E)
    for i in range(r):
        for j in range(i + 1, r):
            E = np.zeros((r, r), dtype=complex)
            E[i, j] = E[j, i] = 1 / np.sqrt(2)
            out.append(E)
            E = np.zeros((r, r), dtype=complex)
            E[i, j], E[j, i] = -1j / np.sqrt(2), 1j / np.sqrt(2)
            out.append(E)
    return np.array(out)


def _coordinates(omega: np.ndarray, G: np.ndarray, k: int) -> np.ndarray:
    r"""$T_{\mu_1 \dots \mu_k} = \mathrm{tr}((G_{\mu_1} \otimes \dots \otimes G_{\mu_k})\,\Omega)$, a real tensor."""
    r = G.shape[1]
    X = np.asarray(omega).reshape([r] * (2 * k))  # axes a_1..a_k, b_1..b_k
    for left in range(k, 0, -1):
        # Contract the leading pair (a_t, b_t) with G[mu, b, a], appending mu as the last axis.
        X = np.tensordot(X, G, axes=([0, left], [2, 1]))
    return X.real


def _jennrich(T: np.ndarray, n_terms: int, rng: np.random.Generator) -> np.ndarray:
    r"""Starting factors $X$ ($n \times$ ``n_terms``) for $T = \sum_i w_i x_i^{\otimes k}$, exact without noise."""
    n = T.shape[0]
    Q = np.linalg.svd(T.reshape(n, -1), full_matrices=False)[0][:, :n_terms]
    a, b = rng.normal(size=n), rng.normal(size=n)
    Ta, Tb = T, T
    for _ in range(T.ndim - 2):
        Ta, Tb = Ta @ a, Tb @ b
    Ta, Tb = Q.T @ Ta @ Q, Q.T @ Tb @ Q
    # T_a = Y D_a Y^T and T_b = Y D_b Y^T in the range Q, so the columns of Y = Q^T X are the
    # eigenvectors of T_a T_b^{-1}. Noise can turn two real eigenvalues into a complex pair, whose
    # eigenvectors w, conj(w) are replaced by Re w, Im w (the same plane).
    vals, Z = np.linalg.eig(Ta @ np.linalg.pinv(Tb))
    return Q @ np.where(vals.imag >= 0, Z.real, Z.imag)


def _symmetric_cp(T: np.ndarray, n_terms: int, rng: np.random.Generator, restarts: int, iterations: int = 300):
    """Unit factors X, weights w and relative error of T ~ sum_i w_i X[:, i]^{ot k}, best of ``restarts``."""
    k = T.ndim
    norm_T = np.linalg.norm(T)
    best = None
    for _ in range(restarts):
        X = _jennrich(T, n_terms, rng)
        X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)
        error = np.inf
        for _ in range(iterations):
            w, error_new = _weights(T, X, norm_T)
            # Symmetric ALS step: the least-squares update of one factor with the others fixed at X.
            M = np.stack([_contract(T, x, k - 1) for x in X.T], axis=1)  # (n, n_terms)
            gram = (X.T @ X) ** (k - 1)
            Xn = np.linalg.lstsq(gram, M.T, rcond=None)[0].T
            Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=0), 1e-300)
            # Keep the orientation of the columns (the sign is carried by the weights).
            Xn = Xn * np.sign(np.sum(Xn * X, axis=0) + 1e-300)
            if error_new > error - 1e-14:
                break
            X, error = Xn, error_new
        w, _ = _weights(T, X, norm_T)
        error = _residual(T, X, w) / norm_T
        if best is None or error < best[2]:
            best = (X, w, error)
    return best


def _residual(T: np.ndarray, X: np.ndarray, w: np.ndarray) -> float:
    """||T - sum_i w_i x_i^{ot k}||, computed directly (the expanded form loses half the digits)."""
    R = T.copy()
    for weight, x in zip(w, X.T):
        R -= weight * reduce(np.multiply.outer, [x] * T.ndim)
    return float(np.linalg.norm(R))


def _contract(T: np.ndarray, x: np.ndarray, times: int) -> np.ndarray:
    for _ in range(times):
        T = T @ x
    return T


def _weights(T: np.ndarray, X: np.ndarray, norm_T: float) -> tuple[np.ndarray, float]:
    """Least-squares weights for fixed factors, and the relative error of the fit."""
    k = T.ndim
    b = np.array([float(_contract(T, x, k)) for x in X.T])
    gram = (X.T @ X) ** k
    w = np.linalg.lstsq(gram, b, rcond=None)[0]
    residual2 = norm_T**2 - 2 * w @ b + w @ gram @ w
    return w, float(np.sqrt(max(residual2, 0.0)) / norm_T)


def _to_states(X: np.ndarray, w: np.ndarray, G: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Weights $p_i$ and unit vectors $c_i$ (columns) from the factors in the Hermitian basis."""
    p, C = [], []
    for weight, x in zip(w, X.T):
        U = np.tensordot(x, G, axes=1)
        trace = np.trace(U).real
        if abs(trace) < 1e-12:
            continue
        vals, vecs = np.linalg.eigh(U / trace)
        p.append(weight * trace**k)
        C.append(vecs[:, -1])
    p = np.clip(np.array(p), 0.0, None)
    return p, (np.array(C).T if C else np.zeros((G.shape[1], 0)))


def _repair(p, C, rho_r, support, fit_error) -> Decomposition | None:
    r"""$|\varphi_i\rangle = \rho^{1/2}\sigma^{-1/2}\sqrt{p_i}|c_i\rangle$, an exact decomposition of $\rho$."""
    keep = p > 1e-12
    p, C = p[keep], C[:, keep]
    if len(p) == 0:
        return None
    sigma = (C * p) @ C.conj().T
    s_vals, s_vecs = np.linalg.eigh((sigma + sigma.conj().T) / 2)
    if s_vals.min() <= 1e-10 * s_vals.max():
        return None  # sigma is singular on supp(rho): rho^{1/2} sigma^{-1/2} cannot reproduce rho
    r_vals, r_vecs = np.linalg.eigh(rho_r)
    sqrt_rho = (r_vecs * np.sqrt(np.clip(r_vals, 0, None))) @ r_vecs.conj().T
    inv_sqrt_sigma = (s_vecs / np.sqrt(s_vals)) @ s_vecs.conj().T
    Phi = sqrt_rho @ inv_sqrt_sigma @ (C * np.sqrt(p))
    q = np.sum(np.abs(Phi) ** 2, axis=0)
    keep = q > 1e-14
    Phi, q = Phi[:, keep], q[keep]
    states = Phi / np.sqrt(q)
    error = 0.5 * np.abs(np.linalg.eigvalsh((states * q) @ states.conj().T - rho_r)).sum()
    if support is not None:
        states = support @ states
    return Decomposition(q / q.sum(), states, float(error), float(fit_error))
