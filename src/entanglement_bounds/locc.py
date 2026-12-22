r"""Whether a pure state can be converted into a mixed state by LOCC (Section IX of the paper).

By Jonathan and Plenio, a pure state $\psi$ can be converted into a mixed state $\rho$ by
LOCC if and only if some decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$ satisfies

$$
\sum_i p_i\, E_j(\psi_i) \le E_j(\psi) \qquad \text{for all } j = 1, \dots, d_A - 1,
$$

with Vidal's monotones $E_j(\alpha) = 1 - \sum_{i \le j} \alpha_i^\downarrow$. All the
inequalities must hold for the *same* decomposition, so bounding each roof $\widehat E_j(\rho)$
on its own is not enough. Appendix G of the paper combines the linear programs of
`spectral_lower_bound` for all $j$ into one SDP,

$$
s_{k,m} = \min_{\Phi,\ y^{(j)} \ge 0,\ s}\ s
\quad\text{s.t.}\quad
\sum_g y^{(j)}_g\, s_\lambda(\alpha_g) = \mu_\lambda(\Phi),
\quad
\sum_g y^{(j)}_g\, E_j(\alpha_g) - E_j(\psi) \le s
\quad \forall j,\ \forall \lambda \vdash n,
$$

whose value is the smallest largest violation of the inequalities over the relaxation.

**Impossible.** The dual gives weights $t_j \ge 0$ with $\sum_j t_j = 1$ (the duals of the last
constraints) and polynomials $Q_j = t_j P_j$ with $P_j \le E_j$ on the points $\alpha_g$ (from the
duals of the moment constraints). If

$$
s_{k,m} > \sum_j \epsilon_j, \qquad \epsilon_j = \max_\alpha \big(Q_j(\alpha) - t_j E_j(\alpha)\big),
$$

then $\psi$ cannot be converted into $\rho$ (Result 7 of the paper). This is valid at every
level, including $k = 1$.

**Possible.** Otherwise, decompositions of $\rho$ are tried (Result 6 of the paper): the
spectral decomposition, and, for $k \ge 3$, decompositions extracted from low-rank solutions of
the SDP with `extract_decomposition`. If one of them satisfies all the inequalities, evaluated
exactly on its states, the conversion is possible. If neither test succeeds the result is
inconclusive.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import cvxpy as cp
import numpy as np
from schur_weyl import SymmetricPolynomial, partitions, schur_polynomials

from .decompositions import Decomposition, _omega_sym, decompose_tensor_power, full_copies
from .excess import certified_excess, search
from .functions import vidal_monotone
from .relaxation import Cut, Relaxation
from .solvers import default_solver
from .spectral import _lattice

Verdict = Literal["impossible", "possible", "inconclusive"]


@dataclass(frozen=True)
class LOCCResult:
    r"""The outcome of `locc_conversion`."""

    verdict: Verdict
    r"""``"impossible"`` (certified by the SDP), ``"possible"`` (by ``decomposition``) or ``"inconclusive"``."""
    value: float
    r"""$s_{k,m} - \sum_j \epsilon_j$; positive values certify that the conversion is impossible."""
    sdp_value: float
    r"""The optimal value $s_{k,m}$ of the SDP on the final set of points."""
    excess: float
    r"""$\sum_j \epsilon_j$, with $\epsilon_j = \max_\alpha (Q_j - t_j E_j)$: the largest values found by
    search, or their certified upper bounds when ``certified``."""
    monotones: np.ndarray
    r"""Vidal's monotones $E_j(\psi)$ of the initial state, for $j = 1, \dots, \max(1, r_A - 1)$."""
    weights: np.ndarray
    r"""The optimal weights $t_j$, which say which inequalities are violated."""
    polynomials: tuple[SymmetricPolynomial | None, ...]
    r"""The polynomials $P_j = Q_j / t_j$, with $P_j \le E_j + \epsilon_j / t_j$ (``None`` where $t_j = 0$)."""
    decomposition: Decomposition | None = None
    r"""The decomposition of $\rho$ that proves the conversion possible, or else the one with the
    smallest violation among those tried (``None`` if none was tried)."""
    averages: np.ndarray | None = None
    r"""$\sum_i p_i E_j(\psi_i)$ over ``decomposition``, to compare with ``monotones``."""
    rounds: int = 0
    """The number of SDPs solved for the bound (the rank reduction is not counted)."""
    points: np.ndarray | None = field(default=None, repr=False)
    r"""The spectra on which $P_j \le E_j$ was imposed, one per row."""
    status: str = "optimal"
    """The cvxpy status of the last solve of the bound."""
    problem: cp.Problem | None = field(default=None, repr=False)
    """The last cvxpy problem solved for the bound."""
    certified: bool = False
    r"""Whether ``excess`` is proven (``certify=True``) rather than found by search."""

    @property
    def impossible(self) -> bool:
        r"""Whether $\psi \to \rho$ is certified impossible."""
        return self.verdict == "impossible"

    @property
    def possible(self) -> bool:
        r"""Whether $\psi \to \rho$ is certified possible."""
        return self.verdict == "possible"


def locc_conversion(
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
    certify: bool = False,
    extract: bool = True,
    rank_iterations: int = 6,
    rank_tol: float = 1e-6,
    relaxation: Relaxation | None = None,
    solver: str | Any | None = None,
    **solver_options: Any,
) -> LOCCResult:
    r"""Decide, when possible, whether the pure state $\psi$ converts into $\rho$ by LOCC.

    Args:
        psi: the initial pure state, either as a state vector of length $d_A d_B$ or as its
            entanglement spectrum (the squared Schmidt coefficients, at most $d_A$ of them).
        rho: the target density matrix.
        dims: $(d_A, d_B)$.
        k: the number of full copies. Decompositions are only extracted for $k \ge 3$.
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
        max_rounds: the largest number of SDPs solved for the bound.
        samples: the number of random spectra in each search for the largest excess.
        seed: seed of the random searches.
        certify: prove the excesses $\epsilon_j$ with `largest_excess` instead of only searching for
            them, so that ``"impossible"`` is proven (up to the solver's accuracy). Vidal's monotones
            are linear on the sorted spectra, so this is cheap.
        extract: whether to look for a decomposition proving the conversion possible when the
            bound does not exclude it.
        rank_iterations: the largest number of extra SDPs solved to lower the rank of the
            solution before extracting a decomposition.
        rank_tol: eigenvalues of $\Omega_k$ below this are treated as zero when extracting.
        relaxation: a `Relaxation` of ``rho`` to reuse (built from the other arguments if omitted).
        solver: a cvxpy solver; `default_solver()` when omitted.
        **solver_options: passed to ``cvxpy.Problem.solve``.

    Returns:
        An `LOCCResult`, whose ``verdict`` is ``"impossible"``, ``"possible"`` or ``"inconclusive"``.

    Examples:
        For two qubits only $E_1$ matters, and $\psi \to \rho$ iff $E_1(\psi) \ge \widehat E_1(\rho)$,
        which is $0.1429$ for this state:

        >>> import numpy as np
        >>> bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        >>> rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4
        >>> result = locc_conversion([0.9, 0.1], rho, (2, 2), k=2)
        >>> result.verdict, round(result.value, 5)
        ('impossible', 0.04293)
        >>> locc_conversion([0.8, 0.2], rho, (2, 2), k=3).verdict
        'possible'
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

    points = _lattice(rA, n, resolution)
    slopes = {j: vidal_monotone(j).gradient for j in js}  # gradients of E_j, for the search
    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        sdp = _JointSDP(R, points, lams, mu, js, E_psi, coefficient_bound)
        t, Q = sdp.solve(solver, solver_options)
        new = []
        for i, j in enumerate(js):
            if t[i] <= 0:
                continue
            F = lambda X, w=t[i], j=j: w * _vidal(j, X)  # noqa: E731
            dF = lambda x, w=t[i], j=j: w * slopes[j](x)  # noqa: E731
            found = search(Q[i], F, rA, rng, samples, points, gradient=dF)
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
        F = lambda X, w=t[i], j=j: w * _vidal(j, X)  # noqa: E731
        dF = lambda x, w=t[i], j=j: w * slopes[j](x)  # noqa: E731
        found = search(Q[i], F, rA, final_rng, 5 * samples, points, gradient=dF)
        epsilon = float(found[:, -1].max())
        if certify:
            best = int(np.argmax(found[:, -1]))
            epsilon, _, converged, *_ = certified_excess(Q[i], F, rA, epsilon, found[best, :-1], 1e-9, 200_000)
            if not converged:
                warnings.warn(
                    f"the certificate of epsilon_{j} did not reach 1e-9; it is valid but looser.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        excess += max(0.0, epsilon)
    s = float(sdp.problem.value)
    value = s - excess
    polynomials = tuple(
        SymmetricPolynomial({lam: c / t[i] for lam, c in Q[i].coefficients.items()}) if t[i] > 0 else None
        for i in range(len(js))
    )
    common = dict(
        value=value,
        sdp_value=s,
        excess=excess,
        monotones=E_psi,
        weights=t,
        polynomials=polynomials,
        rounds=rounds,
        points=points,
        status=str(sdp.problem.status),
        problem=sdp.problem,
        certified=certify,
    )
    if value > tol:
        return LOCCResult(verdict="impossible", **common)
    if not extract:
        return LOCCResult(verdict="inconclusive", **common)

    best = _Candidates((dA, dB), js, E_psi)
    best.add(_spectral_decomposition(rho))
    if R.k >= 3 and not best.proves:
        best.add(_extract(R, rank_tol, seed))
        if not best.proves:
            _reduce_rank(R, sdp, best, rank_iterations, rank_tol, seed, solver, solver_options)
    verdict: Verdict = "possible" if best.proves else "inconclusive"
    return LOCCResult(verdict=verdict, decomposition=best.decomposition, averages=best.averages, **common)


class _JointSDP:
    """The joint SDP on a set of points, kept to rerun it with another objective for the rank reduction."""

    def __init__(self, R, points, lams, mu, js, E_psi, bound):
        S = schur_polynomials(lams, points).T  # (partitions, points)
        self.s = cp.Variable()
        self.matches, self.epigraphs = [], []
        for i, j in enumerate(js):
            y = cp.Variable(len(points), nonneg=True)
            cost = _vidal(j, points) @ y
            if bound is None:
                self.matches.append(S @ y == mu)
            else:
                u = cp.Variable(len(lams))
                self.matches.append(S @ y + u == mu)
                cost = cost + bound * cp.norm1(u)
            self.epigraphs.append(cost - E_psi[i] <= self.s)
        self.constraints = R.constraints + self.matches + self.epigraphs
        self.problem = cp.Problem(cp.Minimize(self.s), self.constraints)
        self.lams = lams

    def solve(self, solver, options):
        """Solve; return the weights t_j and the polynomials Q_j."""
        self.problem.solve(solver=solver, **options)
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"the SDP finished with status {self.problem.status!r}.")
        # Stationarity in y^(j): t_j E_j(alpha_g) + sum_lam nu_lam s_lam(alpha_g) >= 0, so Q_j = -nu <= t_j E_j.
        t = np.array([max(0.0, float(c.dual_value)) for c in self.epigraphs])
        Q = [
            SymmetricPolynomial(dict(zip(self.lams, (-np.asarray(c.dual_value, dtype=float)).tolist())))
            for c in self.matches
        ]
        return t, Q


class _Candidates:
    """The decomposition with the smallest largest violation of the Jonathan-Plenio inequalities so far."""

    def __init__(self, dims, js, E_psi):
        self.dims, self.js, self.E_psi = dims, js, E_psi
        self.decomposition, self.averages, self.violation = None, None, np.inf

    @property
    def proves(self) -> bool:
        return self.violation <= 0

    def add(self, decomposition: Decomposition | None) -> None:
        if decomposition is None or decomposition.rho_error > 1e-8:
            return
        spectra = -np.sort(-decomposition.spectra(self.dims), axis=1)
        averages = np.array([decomposition.probabilities @ (1.0 - spectra[:, :j].sum(axis=1)) for j in self.js])
        violation = float(np.max(averages - self.E_psi))
        if violation < self.violation:
            self.decomposition, self.averages, self.violation = decomposition, averages, violation


def _spectral_decomposition(rho: np.ndarray) -> Decomposition:
    w, V = np.linalg.eigh(rho)
    keep = w > 1e-12
    p, states = w[keep] / w[keep].sum(), V[:, keep]
    error = 0.5 * np.abs(np.linalg.eigvalsh((states * p) @ states.conj().T - rho)).sum()
    return Decomposition(p, states, float(error))


def _extract(R: Relaxation, rank_tol: float, seed: int) -> Decomposition | None:
    try:
        return decompose_tensor_power(full_copies(R), R.k, R._rho_r, R._support, rank_tol, seed=seed)
    except np.linalg.LinAlgError:
        return None


def _reduce_rank(R, sdp, best, iterations, rank_tol, seed, solver, options, delta=1e-2):
    r"""Lower the rank of $\Omega_k$ at (nearly) unchanged $s$ by reweighted trace minimization, extracting each time.

    An interior-point solver returns a solution of maximal rank on the optimal face, which mixes all
    the optimal decompositions. Minimizing $\mathrm{tr}(W_t\,\Omega_k)$ with
    $W_t \propto (\Omega_k^{(t)} + \delta)^{-1}$, subject to $s \le$ cap, pushes it towards a vertex.
    The cap is $s^*/2$ when $s^* < 0$ (any $s < 0$ is enough, and the margin absorbs the extraction
    error), and $s^* + 10^{-6}$ otherwise.
    """
    s_opt = float(sdp.problem.value)
    cap = s_opt / 2 if s_opt < -1e-4 else s_opt + 1e-6
    S = R._S
    W = cp.Parameter((S, S), symmetric=R.is_real, hermitian=not R.is_real)
    omega = 0
    for mu, Y in zip(R.blocks, R.variables):
        f, w = len(R._schur[mu]), R._schur[mu][0].shape[1]
        omega = omega + f * (cp.partial_trace(Y, [S, w], axis=1) if w > 1 else Y)
    objective = cp.trace(W @ omega) if R.is_real else cp.real(cp.trace(W @ omega))
    problem = cp.Problem(cp.Minimize(objective), sdp.constraints + [sdp.s <= cap])
    previous = []
    for _ in range(iterations):
        current = _omega_sym(R)
        eigenvalues = np.linalg.eigvalsh(current)
        previous.append(int(np.count_nonzero(eigenvalues > rank_tol)))
        if len(previous) >= 3 and previous[-1] >= previous[-3]:
            break
        Winv = np.linalg.inv(current + delta * np.eye(S))
        Winv = (Winv + Winv.conj().T) / 2
        Winv = Winv / np.linalg.norm(Winv, 2)
        W.value = Winv.real if R.is_real else Winv
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                problem.solve(solver=solver, **options)
            except cp.SolverError:
                break
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            break
        best.add(_extract(R, rank_tol, seed))
        if best.proves:
            break


def _vidal(j: int, points: np.ndarray) -> np.ndarray:
    """E_j at the rows of ``points``: the sum of all but the j largest entries."""
    return 1.0 - np.sort(points, axis=1)[:, ::-1][:, :j].sum(axis=1)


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
