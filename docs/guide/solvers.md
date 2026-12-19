# Solvers

The SDPs are built with [cvxpy](https://www.cvxpy.org), so any cvxpy solver that handles
semidefinite cones can be used. Every function that solves takes `solver=` and passes extra
keyword arguments to `cvxpy.Problem.solve`:

```python
import cvxpy as cp
from entanglement_bounds import QICS, polynomial_lower_bound

polynomial_lower_bound(rho, dims, P, k=2)                      # default_solver()
polynomial_lower_bound(rho, dims, P, k=2, solver=cp.MOSEK)     # any installed cvxpy solver
polynomial_lower_bound(rho, dims, P, k=2, solver=QICS(), verbose=True)
```

## The default

`default_solver()` returns, in order of preference:

1. **MOSEK**, if it is installed (it needs a license, free for academics);
2. **QICS**, an interior-point solver in pure Python, which is a dependency of this package;
3. **Clarabel**, as a last resort.

cvxpy has no QICS interface of its own, so this package provides one: `QICS()` is a cvxpy
solver object that can be passed as `solver=` to any cvxpy problem.

## Why not Clarabel or SCS?

The reduced problems have few variables but large PSD blocks, often hundreds of rows. This is
the regime where interior-point solvers that factor the KKT system as one sparse matrix
struggle: Clarabel builds a dense block for every PSD cone, and on the larger levels
(the Tiles UPB state at levels $(2,3)$ and above) it stops with `optimal_inaccurate` or a
numerical error. SCS, which cvxpy picks when nothing else is installed, is a first-order
method and only reaches about $10^{-5}$ accuracy, so its bounds are off in the fifth digit.
QICS (and MOSEK) solve the reduced Schur complement directly, which suits these problems.

## Timings

On a laptop, with QICS, for the Tiles UPB state on $\mathbb{C}^3\otimes\mathbb{C}^3$ (rank 4)
and the linear entropy:

| level $(k, m)$ | bound | time |
|---|---|---|
| $(1, 2)$ | 0.034720 | < 1 s |
| $(1, 3)$ | 0.057376 | < 1 s |
| $(2, 2)$ | 0.065191 | < 1 s |
| $(2, 4)$ | 0.065191 | ~ 10 s |

Full-rank states are the slowest, as the support reduction does not help: the isotropic
states of the [Schmidt number](schmidt-number.md) example take about 45 s at level $(2, 3)$
and two minutes at $(3, 3)$.

!!! note "Solver warnings"
    When the solver does not report an optimal solution, the functions warn and return the
    value anyway, with the solver's status in `result.status`. Lower bounds from an
    inaccurate solve should not be trusted beyond the solver's tolerance.
