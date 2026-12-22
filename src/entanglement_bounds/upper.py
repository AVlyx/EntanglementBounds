r"""Upper bounds on convex roofs by HJW gradient descent over decompositions of $\rho$ (Sec. VII of the paper).

Every decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$ gives an upper bound
$\widehat F(\rho) \le \sum_i p_i F(\alpha_i)$, with $\alpha_i$ the entanglement spectrum of
$\psi_i$. Together with the lower bounds of the SDP hierarchy, it brackets the roof.

By the Hughston–Jozsa–Wootters theorem, the decompositions of $\rho$ into $M \ge r = \mathrm{rank}\,\rho$
(unnormalized) states are the columns of $V = W U$, where $W = (\sqrt{\lambda_1} e_1, \dots,
\sqrt{\lambda_r} e_r, 0, \dots, 0)$ comes from the eigendecomposition of $\rho$ and $U$ runs over the
unitaries $U(M)$. `roof_upper_bound` minimizes

$$
f(U) = \sum_{i=1}^M t_i\, F\big(\lambda(\rho_{A,i}) / t_i\big),
\qquad \rho_{A,i} = \mathrm{tr}_B |v_i\rangle\langle v_i|,
\quad t_i = \mathrm{tr}\,\rho_{A,i} = p_i,
$$

by Riemannian gradient descent on $U(M)$, with steps $U \leftarrow e^{-s A} U$ along the
skew-Hermitian gradient $A$ and a backtracking line search. Every iterate is an exact
decomposition, so its value is a valid upper bound whatever the descent does; the descent only
makes it smaller. By Carathéodory's theorem $M = r^2$ states are enough to reach the roof, but the
problem is not convex, so the result depends on the starting point: several random unitaries are
tried, and a decomposition such as one returned by `extract_decomposition` can be added as a start.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
from schur_weyl import SymmetricPolynomial

from .decompositions import Decomposition
from .relaxation import _check_state


@dataclass(frozen=True)
class UpperBound:
    r"""The outcome of `roof_upper_bound`."""

    value: float
    r"""$\sum_i p_i F(\alpha_i)$ over ``decomposition``, an upper bound on $\widehat F(\rho)$."""
    decomposition: Decomposition
    """The best decomposition of $\\rho$ found."""
    values: np.ndarray = field(repr=False)
    """The final value of the descent from each start (the ``start`` first, if given)."""


def roof_upper_bound(
    rho: np.ndarray,
    dims: tuple[int, int],
    function: Callable[[np.ndarray], float] | SymmetricPolynomial,
    *,
    terms: int | None = None,
    restarts: int = 8,
    start: Decomposition | None = None,
    iterations: int = 3000,
    tol: float = 1e-13,
    seed: int = 0,
    gradient: Callable[[np.ndarray], np.ndarray] | None = None,
) -> UpperBound:
    r"""Upper bound on the convex roof $\widehat F(\rho)$ by gradient descent over decompositions of $\rho$.

    Args:
        rho: the bipartite density matrix.
        dims: $(d_A, d_B)$.
        function: $F$, a function of the entanglement spectrum (a 1-d array of length $d_A$),
            such as `entanglement_entropy`, `vidal_monotone(j)` or a `SymmetricPolynomial`.
            Its gradient is the attribute ``gradient`` when it has one (the functions of this
            package do), and is computed by finite differences otherwise.
        terms: the number $M$ of states in the decompositions; defaults to $\max(r^2, r + 1)$.
        restarts: the number of random starting unitaries.
        start: a decomposition of $\rho$ to start from as well, for instance from
            `extract_decomposition`. Its value is never made worse.
        iterations: the largest number of steps of each descent.
        tol: a descent stops when a step improves the value by less than ``tol``.
        seed: seed of the random starts.
        gradient: $\nabla F$, a function of the spectrum returning an array of length $d_A$;
            defaults to the attribute ``gradient`` of ``function``.

    Returns:
        An `UpperBound`, whose ``value`` is the bound and ``decomposition`` the decomposition reaching it.

    Examples:
        The Werner state below has entanglement of formation $0.5919$ (Wootters):

        >>> import numpy as np
        >>> from entanglement_bounds import entanglement_entropy
        >>> bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        >>> rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4
        >>> bound = roof_upper_bound(rho, (2, 2), entanglement_entropy, restarts=2)
        >>> round(bound.value, 4), bound.decomposition.rho_error < 1e-10
        (0.5919, True)
    """
    dA, dB = (int(x) for x in dims)
    rho = _check_state(rho, dA * dB, 1e-9)
    w, E = np.linalg.eigh(rho)
    keep = w > 1e-12
    W0 = E[:, keep] * np.sqrt(w[keep])
    r = W0.shape[1]
    M = int(terms) if terms is not None else max(r * r, r + 1)
    if M < r:
        raise ValueError(f"terms = {M} is below the rank {r} of rho.")
    if restarts < 0 or (restarts == 0 and start is None):
        raise ValueError("give at least one start: restarts >= 1 or a start decomposition.")
    values_and_slopes = _spectral_function(function, gradient)
    rng = np.random.default_rng(seed)

    def value_and_gradient(V: np.ndarray) -> tuple[float, np.ndarray]:
        X = V.T.reshape(-1, dA, dB)
        lam, Q = np.linalg.eigh(X @ X.conj().transpose(0, 2, 1))
        t = lam.sum(axis=1)
        live = np.flatnonzero(t > 1e-15)
        a = np.clip(lam[live] / t[live, None], 0.0, None)
        f, dG = values_and_slopes(a)
        G = np.zeros_like(V)
        Ql = Q[live]
        G[:, live] = ((Ql * dG[:, None, :]) @ Ql.conj().transpose(0, 2, 1) @ X[live]).reshape(len(live), -1).T
        return float(t[live] @ f), G

    starts = []
    if start is not None:
        Ws = np.asarray(start.states) * np.sqrt(np.asarray(start.probabilities))
        Ws = np.hstack([Ws, np.zeros((Ws.shape[0], max(M - Ws.shape[1], 0)))]).astype(complex)
        starts.append((Ws, np.eye(Ws.shape[1], dtype=complex)))
    base = np.hstack([W0, np.zeros((W0.shape[0], M - r))]).astype(complex)
    for _ in range(restarts):
        U, R = np.linalg.qr(rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M)))
        starts.append((base, U * (np.diag(R) / np.abs(np.diag(R)))))  # Haar distributed

    values, best_value, best_V = [], np.inf, None
    for B, U in starts:
        U, value = _descend(B, U, value_and_gradient, iterations, tol)
        values.append(value)
        if value < best_value:
            best_value, best_V = value, B @ U
    return UpperBound(float(best_value), _decomposition(best_V, rho), np.array(values))


def _descend(B, U, value_and_gradient, iterations, tol):
    """Riemannian descent of U -> f(B U) on the unitary group, with a backtracking (Armijo) line search."""
    value, G = value_and_gradient(B @ U)
    GU = B.conj().T @ G
    step = 1.0
    for _ in range(iterations):
        A = GU @ U.conj().T - U @ GU.conj().T  # skew-Hermitian
        slope = np.linalg.norm(A) ** 2 / 2
        if slope < 1e-18:
            break
        while step > 1e-14:
            U_new = scipy.linalg.expm(-step * A) @ U
            value_new, G_new = value_and_gradient(B @ U_new)
            if value_new <= value - 1e-4 * step * slope:
                break
            step /= 2
        else:
            break
        improvement = value - value_new
        U, value, GU = U_new, value_new, B.conj().T @ G_new
        step *= 2
        if improvement < tol:
            break
    return U, float(value)


def _spectral_function(function, gradient=None) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    r"""$F$ and the gradient of $G(\lambda) = t\,F(\lambda / t)$, $t = \sum_i \lambda_i$, at the rows $a$ of an array.

    $\partial_i G = F(a) + \partial_i F(a) - \sum_j a_j \partial_j F(a)$, for any extension of $F$ off
    the simplex (a change of $\nabla F$ along $(1, \dots, 1)$ cancels).
    """
    if isinstance(function, SymmetricPolynomial) and gradient is None:

        def evaluate(A, h=1e-6):
            n, d = A.shape
            shifts = h * np.eye(d)
            up, down = (A[:, None, :] + shifts).reshape(-1, d), (A[:, None, :] - shifts).reshape(-1, d)
            points = np.concatenate([A, up, down])
            values = function.values(points).real
            f, plus, minus = values[:n], values[n : n + n * d].reshape(n, d), values[n + n * d :].reshape(n, d)
            g = (plus - minus) / (2 * h)
            return f, f[:, None] + g - np.sum(A * g, axis=1, keepdims=True)

        return evaluate

    gradient = gradient if gradient is not None else getattr(function, "gradient", None)

    def evaluate(A, h=1e-7):
        f = np.array([float(function(a)) for a in A])
        if gradient is not None:
            g = np.array([np.asarray(gradient(a), dtype=float) for a in A])
            return f, f[:, None] + g - np.sum(A * g, axis=1, keepdims=True)
        # Forward differences of G itself, which stay on the simplex: G(a + h e_i) = (1 + h) F((a + h e_i) / (1 + h)).
        d = A.shape[1]
        dG = np.empty_like(A)
        for row, (a, fa) in enumerate(zip(A, f)):
            shifted = (a[None, :] + h * np.eye(d)) / (1 + h)
            dG[row] = [((1 + h) * float(function(x)) - fa) / h for x in shifted]
        return f, dG

    return evaluate


def _decomposition(V: np.ndarray, rho: np.ndarray) -> Decomposition:
    p = np.sum(np.abs(V) ** 2, axis=0)
    nonzero = p > 1e-14
    p, states = p[nonzero], V[:, nonzero] / np.sqrt(p[nonzero])
    error = 0.5 * np.abs(np.linalg.eigvalsh((states * p) @ states.conj().T - rho)).sum()
    return Decomposition(p / p.sum(), states, float(error))
