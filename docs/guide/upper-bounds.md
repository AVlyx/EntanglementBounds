# Upper bounds

Every decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$ gives an upper bound on
a convex roof, $\widehat F(\rho) \le \sum_i p_i F(\alpha_i)$. Combined with the lower bounds of
the SDP hierarchy, it brackets the roof, and when the two meet, the roof is known exactly. The
package finds good decompositions in two ways, both from the paper:

| | |
|---|---|
| [HJW gradient descent](#hjw-gradient-descent) | `roof_upper_bound`: descent over all decompositions of $\rho$, for any function of the spectrum |
| [Extraction from the SDP](#extraction-from-the-sdp) | `extract_decomposition`, `reduce_rank`: the decomposition behind the SDP solution, for $k \ge 3$ |

The two combine: an extracted decomposition can be the starting point of the descent.

## HJW gradient descent

`function` is any symmetric function of the spectrum, or a `SymmetricPolynomial`:

```python
import numpy as np
from entanglement_bounds import entanglement_entropy, roof_upper_bound, spectral_lower_bound

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4      # Werner, p = 0.8

upper = roof_upper_bound(rho, (2, 2), entanglement_entropy)
upper.value                          # 0.59185741   E_F(rho) <= 0.5919 (Wootters: 0.5919, exact)
upper.decomposition.probabilities    # the weights p_i of the decomposition reaching it
upper.decomposition.rho_error        # 7e-16, the trace distance to rho

lower = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4)
lower.value                          # 0.52176698, so 0.5218 <= E_F(rho) <= 0.5919
```

The descent reaches the exact roof on every case with a closed form that the tests check:
the Wootters formulas for two qubits (entanglement of formation, $E_1$, linear entropy), and
the Terhal–Vollbrecht formula for the entanglement of formation of $3 \times 3$ isotropic states.

For the bound entangled Tiles state of [Getting started](../getting-started.md), the SDP
saturates at level $(2, 2)$, and the descent finds a decomposition with the same value, so the
roof of the linear entropy is $0.0651913$:

```python
from entanglement_bounds import linear_entropy, polynomial_lower_bound

polynomial_lower_bound(tiles, (3, 3), linear_entropy(), k=2)   # 0.06519134
roof_upper_bound(tiles, (3, 3), linear_entropy()).value        # 0.06519134
```

### How it works

By the Hughston–Jozsa–Wootters (HJW) theorem, the decompositions of $\rho$ into $M$
unnormalized states $|v_i\rangle$ are the columns of $V = W U$: here
$W = (\sqrt{\lambda_1}\, e_1, \dots, \sqrt{\lambda_r}\, e_r, 0, \dots, 0)$ comes from the
eigendecomposition of $\rho$, and $U$ runs over the unitary group $U(M)$. The average

$$
f(U) = \sum_{i=1}^M t_i\, F\big(\lambda(\rho_{A,i}) / t_i\big),
\qquad \rho_{A,i} = \mathrm{tr}_B |v_i\rangle\langle v_i|,
\quad t_i = \mathrm{tr}\,\rho_{A,i} = p_i,
$$

is minimized by Riemannian gradient descent on $U(M)$, with steps $U \leftarrow e^{-sA}U$ along
the skew-Hermitian gradient $A$ and a backtracking line search. Every iterate is an exact
decomposition, so the value is a valid upper bound however the descent ends. By Carathéodory's
theorem $M = r^2$ states suffice ($r = \mathrm{rank}\,\rho$), which is the default (`terms`).

The problem is not convex, so each descent may end in a local minimum: by default it starts
from `restarts=8` random unitaries and keeps the best, and `start=` adds a given decomposition
as a starting point, whose value the descent never makes worse.

The gradient needs $\nabla F$. The functions of this package carry it as their attribute
`gradient`, and any other function can be given one with `gradient=`. Without it, polynomials
are differentiated by central differences, evaluated for all the states at once, and other
functions by forward differences, which works but is slower. Only the direction of the descent
depends on the gradient: the value is always computed exactly.

## Extraction from the SDP

When the relaxation is tight, the full copies of its solution are
$\Omega_k = \sum_i p_i |\psi_i\rangle\langle\psi_i|^{\otimes k}$, a decomposition of $\rho$
that reaches the bound. For $k \ge 3$ it is unique and can be read off (Sec. VII of the paper):

```python
from entanglement_bounds import Relaxation, extract_decomposition

R = Relaxation(tiles, (3, 3), k=3)
R.minimize(linear_entropy())                       # 0.06519134
start = extract_decomposition(R)                   # 5 states, rho_error 6e-16
start.average(linear_entropy(), (3, 3))            # 0.06519134, an upper bound already
roof_upper_bound(tiles, (3, 3), linear_entropy(), restarts=0, start=start).value
```

`extract_decomposition` writes $\Omega_k$ as a symmetric tensor in a basis of Hermitian
operators, decomposes it by Jennrich's algorithm followed by alternating least squares, and
repairs the result, which decomposes some $\sigma \approx \rho$, into an exact decomposition of
$\rho$ with `repair_decomposition`. `decompose_tensor_power` does the same for an operator that
does not come from a `Relaxation`.

### Rank reduction

When the roof is reached by many decompositions, an interior-point solver returns a mixture of
all of them, of high rank, and the decomposition extracted from it is poor. `reduce_rank` moves
the solution to a low-rank point of the optimal face, by reweighted trace minimization, while
extra constraints keep it optimal. It is a generator: after each step the relaxation holds the
new solution, so a decomposition can be extracted, and the loop stopped, at every step.

```python
rho = np.eye(4) / 4                                # separable: the roof of S_L is 0
R = Relaxation(rho, (2, 2), k=3)
P, S_L = linear_entropy(), lambda a: 1 - np.sum(a**2)
value = R.minimize(P).value                        # 0, but Omega_3 has rank 16
extract_decomposition(R).average(S_L, (2, 2))      # 0.0041, far from the roof

for rank in reduce_rank(R, [R.expectation(P) <= value + 1e-6]):
    print(rank, extract_decomposition(R).average(S_L, (2, 2)))
# 11 1.0e-06
# 6  1.0e-06
# 4  1.0e-06       four product states
```

The constraint `R.expectation(P) <= value + 1e-6` keeps the solution on the optimal face, up to
the slack, which is then also the accuracy of the upper bound. Any other cvxpy constraints work:
`locc_conversion` keeps its joint SDP below a cap in the same way.

In the paper, the descent usually gave the better upper bound, but extraction is what makes the
[LOCC convertibility](locc.md) certificate possible.
