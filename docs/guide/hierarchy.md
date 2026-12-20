# The SDP hierarchy

## The relaxation

Fix a polynomial $P$ of degree at most $m$ and a decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$
with reduced states $\rho_{A,i} = \mathrm{tr}_B |\psi_i\rangle\langle\psi_i|$. The operator

$$
\omega_{k,m} = \sum_i p_i\, |\psi_i\rangle\langle\psi_i|^{\otimes k} \otimes \rho_{A,i}^{\otimes (m-k)}
\quad\text{on}\quad (\mathbb{C}^{d_A}\otimes\mathbb{C}^{d_B})^{\otimes k} \otimes (\mathbb{C}^{d_A})^{\otimes (m-k)}
$$

satisfies $\mathrm{tr}\big((O_P \otimes \mathbb{1}_B)\,\omega_{k,m}\big) = \sum_i p_i P(\alpha_i)$:
the average of $P$ over the decomposition is **linear** in $\omega_{k,m}$. The set of all
$\omega_{k,m}$ is not convex-tractable, so `Relaxation` replaces it by a variable
$\Phi_{k,m}$ with the properties every $\omega_{k,m}$ has:

| constraint | |
|---|---|
| $\Phi_{k,m} \succeq 0$ | positivity |
| $\Pi_{\mathrm{sym}}\,\Phi_k\,\Pi_{\mathrm{sym}} = \Phi_k$ | the $k$ full copies are Bose symmetric |
| $\mathrm{tr}_{\text{all but } A_1B_1}\,\Phi_{k,m} = \rho$ | the one-copy marginal is the state |
| $\mathrm{tr}_B\,\Phi_{k,m}$ invariant under permutations of the $m$ copies of $A$ | all $m$ Alice copies look alike |
| $\Phi_{k,m}^{T_S} \succeq 0$ | positive partial transposes for sets $S$ of copies |

and minimizes $\mathrm{tr}\big((O_P \otimes \mathbb{1}_B)\Phi_{k,m}\big)$. Since every
$\omega_{k,m}$ is feasible, the optimum is a lower bound on the convex roof $\widehat P(\rho)$.

* With $m = k$ this is the **full hierarchy** (Eq. 6 of the paper). Its bounds increase with $k$
  and converge to $\widehat P(\rho)$ (Theorem 1, by the de Finetti theorem). The partial
  transposes are not needed for convergence, but they make the low levels much stronger.
* With $m > k$ it is the **simplified relaxation** (Eq. 9): the extra copies only carry
  Alice's marginal, so they are much cheaper, at the price of weaker bounds than level
  $m$ of the full hierarchy.

## Using `Relaxation`

`polynomial_lower_bound` builds a `Relaxation` and solves it once. Build the `Relaxation`
yourself to solve several problems on the same state, to inspect it, or to extend it:

```python
import numpy as np
from entanglement_bounds import Relaxation, SymmetricPolynomial, linear_entropy

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4

relaxation = Relaxation(rho, dims=(2, 2), k=2, m=4)
relaxation
# Relaxation(dims=(2, 2), k=2, m=4, rank=4, rank_A=2, real=True,
#            blocks={(2,): 30, (1, 1): 10}, cuts=[(0, 1), (0, 2), (1, 0), (1, 1)])

result = relaxation.minimize(linear_entropy())
result.value       # 0.24499999...
result.status      # 'optimal'
result.problem     # the cvxpy problem, with solver statistics

relaxation.minimize(SymmetricPolynomial.schur((2, 2))).value   # another polynomial, same SDP
relaxation.maximize(linear_entropy()).value                # an upper bound on the *largest* average
```

`minimize` lower-bounds the convex roof; `maximize` upper-bounds the concave roof
(the largest average of $P$ over decompositions). Neither gives an upper bound on the convex
roof: that needs an explicit decomposition, which this release does not extract.

### Partial transposes

`ppt=True` (the default) imposes $\Phi^{T_S} \succeq 0$ for every set of copies $S$. By the
symmetry of $\Phi$, a cut only depends on the number $i$ of full copies and $j$ of extra copies
in $S$, and $S$ and its complement give the same constraint, so one cut $(i, j)$ per class is
imposed (`relaxation.cuts`). `ppt=False` drops them all, and a list such as
`ppt=[(1, 0)]` imposes only those cuts. Fewer cuts give smaller problems and weaker bounds.

### Adding your own constraints

The relaxation is ordinary cvxpy: `relaxation.constraints` is a list of constraints,
`relaxation.expectation(P)` the affine expression $\mathrm{tr}((O_P\otimes\mathbb{1})\Phi)$ and
`relaxation.schur_moments(n)` the expressions $\sum_i p_i\, s_\lambda(\alpha_i)$ for all
$\lambda \vdash n$. For instance, the smallest average linear entropy over decompositions in
which the average of $\mathrm{tr}\,\rho_{A,i}^3$ is at least $0.6$:

```python
import cvxpy as cp
from entanglement_bounds import QICS, power_sum

problem = cp.Problem(
    cp.Minimize(relaxation.expectation(linear_entropy())),
    relaxation.constraints + [relaxation.expectation(power_sum(3)) >= 0.6],
)
problem.solve(solver=QICS())
```

`spectral_lower_bound` is built this way.

## Symmetry reductions

The variable never lives on the full space. These reductions are exact (they do not change
the optimal value):

* **Support of $\rho$.** Every feasible $\Phi$ is supported on $(\mathrm{supp}\,\rho)^{\otimes k}$
  on the full copies and on $(\mathrm{supp}\,\rho_A)^{\otimes(m-k)}$ on the extra copies.
  With $r = \mathrm{rank}\,\rho$ and $r_A = \mathrm{rank}\,\rho_A$, the full copies are stored in
  the symmetric subspace $\mathrm{Sym}^k(\mathbb{C}^r)$, of dimension $\binom{k+r-1}{k}$.
* **Permutations of the extra copies.** The problem is invariant under permuting them, so
  $\Phi$ can be taken to commute with these permutations. By Schur–Weyl duality,
  $\Phi = \bigoplus_{\mu \vdash m-k} Y_\mu \otimes \mathbb{1}_{f^\mu}$ in the Schur basis of the extra
  copies (computed by `schur_weyl.schur_transform`), and the blocks $Y_\mu$, of side
  $\binom{k+r-1}{k}\dim V^{r_A}_\mu$, are the variables (`relaxation.block_sizes`).
* **Partial transposes** commute with the same permutations on each side of the cut, and split
  into Schur blocks in the same way.
* **Permutation invariance of $\mathrm{tr}_B\Phi$** is imposed only between entries that are not
  already equal by the symmetries above, and linearly dependent equalities are removed.
* **Real states** give real symmetric variables.

`relaxation.size` is the side of the reduced variable, $\binom{k+r-1}{k}\, r_A^{m-k}$, against
$D^k d_A^{m-k}$ without reductions ($D = d_A d_B$). For the Tiles UPB state at level $(2, 4)$:
90 instead of 729.

## Choosing the level

* Start with the full hierarchy at $k = 2$ (or $k$ = degree of $P$), then try $k = 3$.
* The simplified relaxation with $k = 1$ or $2$ and larger $m$ is the way to reach polynomials
  of higher degree, and larger systems.
* The bounds are monotone in $k$ and in $m$, so any level gives a valid bound; stop when they
  stop moving, or when they meet an upper bound from a known decomposition.

The cost grows quickly with $k$, $m$ and the rank of $\rho$; see
[Solvers and performance](solvers.md).
