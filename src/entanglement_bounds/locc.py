r"""Certificates that a pure state cannot be converted into a mixed state by LOCC.

By Jonathan and Plenio, a pure state $\psi$ can be converted into a mixed state $\rho$ by
LOCC if and only if some decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$ satisfies

$$
\sum_i p_i\, E_j(\psi_i) \le E_j(\psi) \qquad \text{for all } j = 1, \dots, d_A - 1,
$$

with Vidal's monotones $E_j(\alpha) = 1 - \sum_{i \le j} \alpha_i^\downarrow$. All the
inequalities must hold for the *same* decomposition, so bounding each roof $\widehat E_j(\rho)$
on its own is not enough. Section IX and Appendix G of the paper combine the linear programs of
`spectral_lower_bound` for all $j$ into one SDP,

$$
s_{k,m} = \min_{\Phi,\ y^{(j)} \ge 0,\ s}\ s
\quad\text{s.t.}\quad
\sum_g y^{(j)}_g\, s_\lambda(\alpha_g) = \mu_\lambda(\Phi),
\quad
\sum_g y^{(j)}_g\, E_j(\alpha_g) - E_j(\psi) \le s
\quad \forall j,\ \forall \lambda \vdash n,
$$

whose value is the smallest largest violation of the inequalities over the relaxation. Its
dual gives weights $t_j \ge 0$ with $\sum_j t_j = 1$ (the duals of the last constraints) and
polynomials $Q_j = t_j P_j$ with $P_j \le E_j$ on the points $\alpha_g$ (from the duals of the
moment constraints). If

$$
s_{k,m} > \sum_j \epsilon_j, \qquad \epsilon_j = \max_\alpha \big(Q_j(\alpha) - t_j E_j(\alpha)\big),
$$

then $\psi$ cannot be converted into $\rho$ (Result 7 of the paper). The test is valid at
every level, including $k = 1$, and becomes complete as $k \to \infty$ and the points cover the
simplex. A value $s_{k,m} \le \sum_j \epsilon_j$ is inconclusive: it does not show that the
conversion is possible.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
from schur_weyl import SymmetricPolynomial, partitions, schur_polynomials

from .relaxation import Cut, Relaxation
from .solvers import default_solver
from .spectral import _largest_excess, _lattice


@dataclass(frozen=True)
class LOCCCertificate:
    """The outcome of `locc_nonconvertibility`."""

    impossible: bool
    r"""Whether $\psi \to \rho$ by LOCC is excluded: ``value > tol``."""
    value: float
    r"""$s_{k,m} - \sum_j \epsilon_j$; positive values certify that the conversion is impossible."""
    sdp_value: float
    r"""The optimal value $s_{k,m}$ of the SDP on the final set of points."""
    excess: float
    r"""$\sum_j \epsilon_j$, the largest excesses $\max_\alpha (Q_j - t_j E_j)$ found on the simplex."""
    monotones: np.ndarray
    r"""Vidal's monotones $E_j(\psi)$ of the initial state, for the $j$ in the SDP."""
    weights: np.ndarray
    r"""The optimal weights $t_j$, which say which inequalities are violated."""
    polynomials: tuple[SymmetricPolynomial | None, ...]
    r"""The polynomials $P_j = Q_j / t_j$, with $P_j \le E_j + \epsilon_j / t_j$ (``None`` where $t_j = 0$)."""
    rounds: int
    """The number of SDPs solved."""
    points: np.ndarray = field(repr=False)
    r"""The spectra on which $P_j \le E_j$ was imposed, one per row."""
    status: str = "optimal"
    """The cvxpy status of the last solve."""
    problem: cp.Problem | None = field(default=None, repr=False)
    """The last cvxpy problem solved."""


def locc_nonconvertibility(
    psi: Sequence[float] | np.ndarray,
    rho: np.ndarray,
    dims: tuple[int, int],
    k: int,
    m: int | None = None,
    *,
    degree: int | None = None,
    ppt: bool | Iterable[Cut] = True,
    coefficient_bound: float | None = 100.0,
    resolution: int | None = None,
    tol: float = 1e-8,
    max_rounds: int = 30,
    samples: int = 20000,
    seed: int = 0,
    relaxation: Relaxation | None = None,
    solver: str | Any | None = None,
    **solver_options: Any,
) -> LOCCCertificate:
    r"""Test whether the pure state $\psi$ can be shown not to convert into $\rho$ by LOCC.

    Args:
        psi: the initial pure state, either as a state vector of length $d_A d_B$ or as its
            entanglement spectrum (the squared Schmidt coefficients, at most $d_A$ of them).
        rho: the target density matrix.
        dims: $(d_A, d_B)$.
        k: the number of full copies.
        m: the number of copies of Alice's marginal; defaults to ``k``.
        degree: the degree $n \le m$ of the polynomials $P_j$; defaults to $m$.
        ppt: the partial-transpose constraints, as in `Relaxation`.
        coefficient_bound: a bound $C$ on the Schur coefficients of the $P_j$, implemented
            as an $\ell_1$ penalty $C\,\|\mu(\Phi) - \sum_g y^{(j)}_g s(\alpha_g)\|_1$ on the
            moment constraints. It keeps the SDP feasible when no distribution on the points
            matches the moments of any feasible $\Phi$ (for example for pure targets), and
            the certificate stays valid, since it only restricts the polynomials. ``None``
            imposes the moment constraints exactly, as in Eq. (55) of the paper.
        resolution: the initial lattice of spectra, as in `spectral_lower_bound`.
        tol: points are added while some $Q_j - t_j E_j$ exceeds ``tol``, and the conversion is
            declared impossible when ``value > tol``.
        max_rounds: the largest number of SDPs solved.
        samples: the number of random spectra in each search for the largest excess.
        seed: seed of the random search.
        relaxation: a `Relaxation` of ``rho`` to reuse (built from the other arguments if omitted).
        solver: a cvxpy solver; `default_solver()` when omitted.
        **solver_options: passed to ``cvxpy.Problem.solve``.

    Returns:
        An `LOCCCertificate`; ``impossible`` is ``True`` when the conversion is excluded.

    Examples:
        For two qubits only $E_1$ matters, and $\psi \to \rho$ iff $E_1(\psi) \ge \widehat E_1(\rho)$,
        which is $0.1429$ for this state:

        >>> import numpy as np
        >>> bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        >>> rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4
        >>> result = locc_nonconvertibility([0.9, 0.1], rho, (2, 2), k=2)
        >>> result.impossible, round(result.value, 5)
        (True, 0.04293)
        >>> locc_nonconvertibility([0.8, 0.2], rho, (2, 2), k=2).impossible
        False
    """
    dA, dB = (int(x) for x in dims)
    alpha = _initial_spectrum(psi, dA, dB)
    R = relaxation if relaxation is not None else Relaxation(rho, dims, k, m, ppt=ppt)
    n = R.m if degree is None else degree
    if n > R.m:
        raise ValueError(f"degree {n} needs m >= {n}, but m = {R.m}.")
    rA = R.rank_A
    # Every psi_i in a decomposition of rho lives in supp(rho_A) (x) C^dB, so E_j(psi_i) = 0 for
    # j >= r_A, and those inequalities always hold. They are left out (keeping j = 1 if r_A = 1).
    js = list(range(1, max(2, rA)))
    E_psi = np.array([1.0 - alpha[:j].sum() for j in js])
    lams = list(partitions(n, max_height=rA))
    moments = R.schur_moments(n)
    mu = cp.hstack([moments[lam] for lam in lams])
    rng = np.random.default_rng(seed)
    solver = solver or default_solver()

    def vidal(j: int, points: np.ndarray) -> np.ndarray:
        # Sorted spectra on supp(rho_A): E_j is the sum of all but the j largest entries.
        return 1.0 - np.sort(points, axis=1)[:, ::-1][:, :j].sum(axis=1)

    points = _lattice(rA, n, resolution)
    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        problem, t, Q = _solve(R, points, lams, mu, js, E_psi, vidal, coefficient_bound, solver, solver_options)
        new = []
        for i, j in enumerate(js):
            if t[i] <= 0:
                continue
            found = _largest_excess(Q[i], lambda X, w=t[i], j=j: w * vidal(j, X), rA, rng, samples, points)
            new.append(found[found[:, -1] > tol, :-1])
        new = np.vstack(new) if new else np.zeros((0, rA))
        if len(new) == 0:
            break
        _, unique = np.unique(np.round(new, 9), axis=0, return_index=True)
        points = np.vstack([points, new[np.sort(unique)]])
    else:
        warnings.warn(f"Q_j - t_j E_j still exceeds tol after {max_rounds} rounds.", RuntimeWarning, stacklevel=2)

    final_rng = np.random.default_rng(seed + 1)
    excess = 0.0
    for i, j in enumerate(js):
        if t[i] <= 0:
            continue
        found = _largest_excess(Q[i], lambda X, w=t[i], j=j: w * vidal(j, X), rA, final_rng, 5 * samples, points)
        excess += max(0.0, float(found[:, -1].max()) if len(found) else 0.0)
    s = float(problem.value)
    value = s - excess
    polynomials = tuple(
        SymmetricPolynomial({lam: c / t[i] for lam, c in Q[i].coefficients.items()}) if t[i] > 0 else None
        for i in range(len(js))
    )
    return LOCCCertificate(
        impossible=value > tol,
        value=value,
        sdp_value=s,
        excess=excess,
        monotones=E_psi,
        weights=t,
        polynomials=polynomials,
        rounds=rounds,
        points=points,
        status=str(problem.status),
        problem=problem,
    )


def _solve(R, points, lams, mu, js, E_psi, vidal, bound, solver, options):
    """One solve of the joint SDP on ``points``; returns the problem, the weights t and the polynomials Q_j."""
    S = schur_polynomials(lams, points).T  # (partitions, points)
    s = cp.Variable()
    matches, epigraphs = [], []
    for i, j in enumerate(js):
        y = cp.Variable(len(points), nonneg=True)
        cost = vidal(j, points) @ y
        if bound is None:
            matches.append(S @ y == mu)
        else:
            u = cp.Variable(len(lams))
            matches.append(S @ y + u == mu)
            cost = cost + bound * cp.norm1(u)
        epigraphs.append(cost - E_psi[i] <= s)
    problem = cp.Problem(cp.Minimize(s), R.constraints + matches + epigraphs)
    problem.solve(solver=solver, **options)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"the SDP finished with status {problem.status!r}.")
    # Stationarity in y^(j): t_j E_j(alpha_g) + sum_lam nu_lam s_lam(alpha_g) >= 0, so Q_j = -nu <= t_j E_j.
    t = np.array([max(0.0, float(c.dual_value)) for c in epigraphs])
    Q = [SymmetricPolynomial(dict(zip(lams, (-np.asarray(c.dual_value, dtype=float)).tolist()))) for c in matches]
    return problem, t, Q


def _initial_spectrum(psi, dA: int, dB: int) -> np.ndarray:
    r"""The sorted entanglement spectrum of $\psi$, padded to length $d_A$."""
    psi = np.asarray(psi)
    if psi.ndim != 1:
        raise ValueError("psi must be a state vector or a spectrum (a 1-d array).")
    if len(psi) == dA * dB and dB > 1:
        norm = np.linalg.norm(psi)
        if not np.isclose(norm, 1.0, atol=1e-8):
            raise ValueError(f"the state vector psi must be normalized, but has norm {norm}.")
        alpha = np.linalg.svd(psi.reshape(dA, dB), compute_uv=False) ** 2
    elif len(psi) <= dA:
        if np.iscomplexobj(psi) or np.any(psi < -1e-12) or not np.isclose(psi.sum(), 1.0, atol=1e-8):
            raise ValueError("a spectrum psi must be non-negative and sum to 1.")
        alpha = np.clip(psi.astype(float), 0.0, None)
    else:
        raise ValueError(f"psi must have length {dA * dB} (a state) or at most {dA} (a spectrum), not {len(psi)}.")
    out = np.zeros(dA)
    out[: len(alpha)] = np.sort(alpha)[::-1][:dA]
    return out
