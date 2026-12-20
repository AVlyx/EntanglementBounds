r"""Lower bounds on convex roofs of non-polynomial functions of the entanglement spectrum.

For a function $F$ of the spectrum, such as the entropy (whose roof is the entanglement of
formation), every symmetric polynomial $P \le F$ gives $\widehat F(\rho) \ge \widehat P(\rho)$,
and so any lower bound on $\widehat P$ from the SDP bounds $\widehat F$. The best polynomial
of degree $n$ for the given state solves

$$
F_{\mathrm{LB}} = \max_{P \le F,\ \deg P \le n}\ \min_{\Phi}\ \mathrm{tr}\big((O_P \otimes \mathbb{1}_B)\Phi\big).
$$

Writing $P = \sum_{\lambda \vdash n} c_\lambda s_\lambda$, imposing $P \le F$ on a finite set
of spectra $\{\alpha_g\}$ and dualizing the inner linear program turns this into one SDP
(Appendix E of the paper):

$$
F_{\mathrm{LB}} = \min_{\Phi,\ y \ge 0} \sum_g y_g F(\alpha_g)
\quad\text{s.t.}\quad
\sum_g y_g\, s_\lambda(\alpha_g) = \mathrm{tr}\big((\Pi^\lambda/f^\lambda \otimes \mathbb{1})\Phi\big)
\ \ \forall \lambda \vdash n,
$$

a probability distribution over the points whose Schur moments match those of $\Phi$. The
coefficients $c_\lambda$ of the optimal polynomial are the dual variables of the moment
constraints.

`spectral_lower_bound` solves this with cutting planes: it starts from a lattice of spectra,
then repeatedly searches the simplex for the spectra where the current $P$ exceeds $F$ most,
adds them and solves again. Finally the largest excess $\epsilon = \max_\alpha (P - F)$ found by
an independent search is subtracted, since $P - \epsilon \le F$. The search is numerical, so
$\epsilon$ is numerical evidence rather than a proof.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import scipy.optimize
from schur_weyl import SymmetricPolynomial, partitions, schur_polynomials

from .relaxation import Cut, Relaxation
from .solvers import default_solver


@dataclass(frozen=True)
class SpectralBound:
    """The outcome of `spectral_lower_bound`."""

    value: float
    r"""The lower bound on $\widehat F(\rho)$: ``sdp_value - excess``."""
    sdp_value: float
    """The optimal value of the SDP on the final set of points."""
    excess: float
    r"""$\max(0, \max_\alpha P(\alpha) - F(\alpha))$ over the final search."""
    polynomial: SymmetricPolynomial
    r"""The optimal polynomial $P \le F + $ ``excess``, homogeneous of degree $n$ in the Schur basis."""
    rounds: int
    """The number of SDPs solved."""
    points: np.ndarray = field(repr=False)
    """The spectra the constraint $P \\le F$ was imposed on, one per row."""
    status: str = "optimal"
    """The cvxpy status of the last solve."""
    problem: cp.Problem | None = field(default=None, repr=False)
    """The last cvxpy problem solved."""


def spectral_lower_bound(
    rho: np.ndarray,
    dims: tuple[int, int],
    function: Callable[[np.ndarray], float],
    k: int,
    m: int | None = None,
    *,
    degree: int | None = None,
    ppt: bool | Iterable[Cut] = True,
    resolution: int | None = None,
    tol: float = 1e-8,
    max_rounds: int = 30,
    samples: int = 20000,
    seed: int = 0,
    relaxation: Relaxation | None = None,
    solver: str | Any | None = None,
    **solver_options: Any,
) -> SpectralBound:
    r"""Lower bound on the convex roof $\widehat F(\rho)$ of a function of the entanglement spectrum.

    Args:
        rho: the bipartite density matrix.
        dims: $(d_A, d_B)$.
        function: $F$, a function of the spectrum of $\rho_A$ (a 1-d array of length $d_A$,
            non-negative, summing to 1) that is symmetric in its entries, for instance
            `entanglement_entropy` or `vidal_monotone(j)`.
        k: the number of full copies.
        m: the number of copies of Alice's marginal; defaults to ``k``.
        degree: the degree $n \le m$ of the polynomial; defaults to $m$.
        ppt: the partial-transpose constraints, as in `Relaxation`.
        resolution: the initial lattice is $\{\alpha : N\alpha \in \mathbb{Z}^{r_A}\}$ for this $N$;
            by default the finest one with at most 300 points.
        tol: points are added while $P - F$ exceeds ``tol`` somewhere.
        max_rounds: the largest number of SDPs solved.
        samples: the number of random spectra in each search for the largest excess.
        seed: seed of the random search.
        relaxation: a `Relaxation` to reuse (built from the other arguments if omitted).
        solver: a cvxpy solver; `default_solver()` when omitted.
        **solver_options: passed to ``cvxpy.Problem.solve``.

    Returns:
        A `SpectralBound`, whose ``value`` is the bound.

    Examples:
        >>> import numpy as np
        >>> from entanglement_bounds import vidal_monotone
        >>> bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        >>> rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4
        >>> bound = spectral_lower_bound(rho, (2, 2), vidal_monotone(1), k=2)
        >>> round(bound.value, 5)                       # (1 - sqrt(1 - C^2)) / 2, exact
        0.14293
    """
    dA = dims[0]
    R = relaxation if relaxation is not None else Relaxation(rho, dims, k, m, ppt=ppt)
    n = R.m if degree is None else degree
    if n > R.m:
        raise ValueError(f"degree {n} needs m >= {n}, but m = {R.m}.")
    rA = R.rank_A
    rng = np.random.default_rng(seed)
    lams = list(partitions(n, max_height=rA))
    moments = R.schur_moments(n)
    mu = cp.hstack([moments[lam] for lam in lams])

    def F(points: np.ndarray) -> np.ndarray:
        padded = np.zeros((len(points), dA))
        padded[:, :rA] = points
        return np.array([float(function(x)) for x in padded])

    points = _lattice(rA, n, resolution)
    values = F(points)
    scale = max(1.0, float(np.abs(values).max()))
    solver = solver or default_solver()

    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        y = cp.Variable(len(points), nonneg=True)
        match = schur_polynomials(lams, points).T @ y == mu
        problem = cp.Problem(cp.Minimize(values @ y), R.constraints + [match])
        problem.solve(solver=solver, **solver_options)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"the SDP finished with status {problem.status!r}.")
        # Stationarity in y: F(alpha_g) + sum_lam nu_lam s_lam(alpha_g) >= 0, so P = -nu.
        P = SymmetricPolynomial(dict(zip(lams, (-np.asarray(match.dual_value, dtype=float)).tolist())))
        new = _largest_excess(P, F, rA, rng, samples, points)
        new = new[new[:, -1] > tol * scale]
        if len(new) == 0:
            break
        points = np.vstack([points, new[:, :-1]])
        values = np.concatenate([values, F(new[:, :-1])])
    else:
        warnings.warn(f"P - F still exceeds tol after {max_rounds} rounds.", RuntimeWarning, stacklevel=2)

    final = _largest_excess(P, F, rA, np.random.default_rng(seed + 1), 5 * samples, points)
    excess = max(0.0, float(final[:, -1].max()) if len(final) else 0.0)
    sdp_value = float(problem.value)
    return SpectralBound(sdp_value - excess, sdp_value, excess, P, rounds, points, str(problem.status), problem)


def _lattice(d: int, n: int, resolution: int | None, max_points: int = 300) -> np.ndarray:
    r"""Sorted spectra $\alpha$ with $N \alpha$ integral, as the rows of a ``(points, d)`` array."""
    if resolution is None:
        resolution = max(n, 1)
        while len(list(partitions(resolution + 1, max_height=d))) <= max_points and resolution < 1000:
            resolution += 1
    rows = []
    for lam in partitions(resolution, max_height=d):
        rows.append(list(lam) + [0] * (d - len(lam)))
    return np.array(rows, dtype=float) / resolution


def _largest_excess(P, F, d, rng, samples, known, keep=10) -> np.ndarray:
    r"""Spectra where $P - F$ is largest, refined by local search, as rows ``[alpha..., P(alpha) - F(alpha)]``.

    Candidates are random spectra (uniform, and on every face of the simplex, since excesses of
    non-smooth $F$ like the entropy sit near the boundary) together with the ``known`` points.
    """
    candidates = [known]
    for support in range(1, d + 1):
        x = np.zeros((samples // d + 1, d))
        x[:, :support] = rng.dirichlet(np.ones(support), size=len(x))
        candidates.append(x)
    X = -np.sort(-np.vstack(candidates), axis=1)
    excess = P.values(X) - F(X)
    best = np.argsort(excess)[::-1][:keep]
    out = []
    for t in best:
        x, value = _refine(P, F, X[t], excess[t])
        out.append(np.concatenate([x, [value]]))
    out = np.array(out)
    # Drop near-duplicates.
    _, unique = np.unique(np.round(out[:, :-1], 9), axis=0, return_index=True)
    return out[np.sort(unique)]


def _refine(P, F, x0, value0):
    """Local maximization of P - F from x0 over the face of the simplex that contains x0."""
    support = x0 > 0
    if support.sum() <= 1:
        return x0, value0
    d = len(x0)

    def embed(z):
        w = np.abs(z)
        x = np.zeros(d)
        x[support] = w / w.sum()
        return -np.sort(-x)

    def objective(z):
        x = embed(z)
        return -(P.values(x[None])[0] - F(x[None])[0])

    res = scipy.optimize.minimize(
        objective, x0[support], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 400}
    )
    if -res.fun > value0:
        return embed(res.x), float(-res.fun)
    return x0, value0
