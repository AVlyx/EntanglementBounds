r"""Solver choice, and a cvxpy interface to the QICS interior-point solver.

The SDPs of the hierarchy have few scalar variables but large positive-semidefinite
cones. Interior-point solvers that work with the Schur complement of the variables
(QICS, MOSEK) handle this shape well; Clarabel factors a KKT system with a dense block
per cone, which becomes slow and fails numerically beyond small levels; SCS is a
first-order method that copes with any size but is only accurate to about $10^{-6}$.

[QICS](https://github.com/kerry-he/qics) is pure Python, so it installs everywhere, and it
is the solver the numbers of the paper were computed with. cvxpy has no built-in
interface for it, so this module adds one: `QICS` is a cvxpy custom solver, usable as
``problem.solve(solver=QICS())`` on any cvxpy problem with linear, second-order-free
conic constraints (equalities, inequalities and PSD constraints).
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import CLARABEL


def default_solver():
    """The solver used when none is given.

    MOSEK if it is installed (and licensed), else `QICS` if the ``qics`` package is
    installed, else Clarabel. Pass ``solver=...`` to `Relaxation.minimize` to override.
    """
    import cvxpy as cp

    installed = cp.installed_solvers()
    if "MOSEK" in installed:
        return "MOSEK"
    try:
        import qics  # noqa: F401
    except ImportError:
        return "CLARABEL" if "CLARABEL" in installed else None
    return QICS()


class QICS(CLARABEL):
    r"""cvxpy interface to QICS (Quantum Information Conic Solver).

    It reuses cvxpy's compilation for Clarabel, whose standard form is
    $\min c^T x$ s.t. $Ax + s = b$, $s \in K$ with $K$ a product of zero, nonnegative and
    PSD cones (PSD cones as scaled upper triangles), and translates it to QICS' form
    $\min c^T x$ s.t. $Ax = b$, $h - Gx \in K$ with PSD cones as full vectorized matrices.
    Dual values are translated back, so ``constraint.dual_value`` works as usual.

    Solver options (``problem.solve(solver=QICS(), max_iter=..., tol_gap=...)``) are passed to
    ``qics.Solver``; ``verbose=True`` prints QICS' iteration log.

    Examples:
        >>> import cvxpy as cp
        >>> X = cp.Variable((2, 2), symmetric=True)
        >>> problem = cp.Problem(cp.Minimize(cp.trace(X)), [X >> 0, X[0, 1] == 1])
        >>> round(problem.solve(solver=QICS()), 6)
        2.0
    """

    def name(self):
        return "QICS"

    def import_solver(self) -> None:
        import qics  # noqa: F401

    def supports_quad_obj(self) -> bool:
        return False

    def solve_via_data(self, data, warm_start: bool, verbose: bool, solver_opts, solver_cache=None):
        import qics

        dims = data["dims"]
        if dims.soc or dims.exp or dims.p3d or dims.pnd:
            raise ValueError("the QICS interface only supports equality, inequality and PSD constraints.")
        c = np.asarray(data["c"], dtype=float).reshape(-1, 1)
        A = sp.csr_matrix(data["A"])
        b = np.asarray(data["b"], dtype=float).reshape(-1)
        n_zero = dims.zero

        # Cone rows: s = b - A x, i.e. h - G x with h = b and G = A, full matrices for PSD cones.
        cones, G_blocks, h_blocks, z_maps = [], [], [], []
        row = n_zero
        if dims.nonneg:
            cones.append(qics.cones.NonNegOrthant(dims.nonneg))
            G_blocks.append(A[row : row + dims.nonneg])
            h_blocks.append(b[row : row + dims.nonneg])
            z_maps.append(None)
            row += dims.nonneg
        for n in dims.psd:
            m = n * (n + 1) // 2
            E = _svec_to_full(n)
            cones.append(qics.cones.PosSemidefinite(n))
            G_blocks.append(E @ A[row : row + m])
            h_blocks.append(E @ b[row : row + m])
            z_maps.append(E)
            row += m

        model = qics.Model(
            c=c,
            A=A[:n_zero] if n_zero else None,
            b=b[:n_zero].reshape(-1, 1) if n_zero else None,
            G=sp.vstack(G_blocks, format="csr") if G_blocks else None,
            h=np.concatenate(h_blocks).reshape(-1, 1) if h_blocks else None,
            cones=cones or None,
        )
        options = {k: v for k, v in solver_opts.items() if k != "use_quad_obj"}
        options.setdefault("verbose", 2 if verbose else 0)
        start = time.time()
        with _fortran_cholesky_solves():
            info = qics.Solver(model, **options).solve()

        x = np.asarray(info["x_opt"]).reshape(-1)
        z = [np.asarray(info["y_opt"]).reshape(-1)] if n_zero else []
        if cones:
            for vec, E in zip(info["z_opt"].vecs, z_maps):
                vec = np.asarray(vec).reshape(-1)
                z.append(vec if E is None else E.T @ vec)  # back to scaled upper triangles
        status = {
            "optimal": "Solved",
            "near_optimal": "AlmostSolved",
            "pinfeas": "PrimalInfeasible",
            "dinfeas": "DualInfeasible",
        }.get(info["sol_status"], "NumericalError")
        return SimpleNamespace(
            x=x,
            z=np.concatenate(z) if z else np.zeros(0),
            s=None,
            status=status,
            obj_val=float(info["p_obj"]),
            solve_time=time.time() - start,
            iterations=info["num_iter"],
        )


@contextmanager
def _fortran_cholesky_solves():
    """Make QICS' Cholesky solves avoid copying the factor on every call.

    QICS factors C-ordered matrices, and scipy's ``cho_solve`` copies a C-ordered factor to
    Fortran order before calling LAPACK, several times per iteration. The factored matrix is
    symmetric, so ``(c.T, not lower)`` is the same factorization in Fortran order, for free.
    """
    try:
        from qics._stepper import kktsolver
    except ImportError:  # pragma: no cover - a QICS version without this module
        yield
        return
    original = kktsolver.cho_solve

    def cho_solve(factor, b):
        c, lower = factor
        if c.flags.c_contiguous and not c.flags.f_contiguous:
            factor = (c.T, not lower)
        return original(factor, b)

    kktsolver.cho_solve = cho_solve
    try:
        yield
    finally:
        kktsolver.cho_solve = original


def _svec_to_full(n: int) -> sp.csr_matrix:
    r"""$E$ with $\mathrm{vec}(X) = E\, \mathrm{svec}(X)$, for cvxpy's scaled upper triangles ``svec`` (by columns).

    Off-diagonal entries of ``svec`` are $\sqrt{2} X_{ij}$. The same $E$ maps the dual: a full
    dual matrix $Z$ gives $\mathrm{svec}(Z) = E^T \mathrm{vec}(Z)$.
    """
    rows, cols, vals = [], [], []
    t = 0
    for j in range(n):
        for i in range(j + 1):
            if i == j:
                rows.append(i * n + j)
                cols.append(t)
                vals.append(1.0)
            else:
                rows += [i * n + j, j * n + i]
                cols += [t, t]
                vals += [1 / math.sqrt(2)] * 2
            t += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(n * n, t))
