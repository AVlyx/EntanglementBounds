# Upper bounds

Every decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$ gives an upper bound on
a convex roof, $\widehat F(\rho) \le \sum_i p_i F(\alpha_i)$. Combined with the lower bounds of
the SDP hierarchy, it brackets the roof, and when the two meet, the roof is known exactly.
`roof_upper_bound` searches for good decompositions by gradient descent.

## Usage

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

### Bracketing the roof

For the bound entangled Tiles state of [Getting started](../getting-started.md), the SDP
saturates at level $(2, 2)$, and the descent finds a decomposition with the same value, so the
roof of the linear entropy is $0.0651913$:

```python
from entanglement_bounds import linear_entropy, polynomial_lower_bound

polynomial_lower_bound(tiles, (3, 3), linear_entropy(), k=2)   # 0.06519134
roof_upper_bound(tiles, (3, 3), linear_entropy()).value        # 0.06519134
```

### Starting from an extracted decomposition

The problem is not convex, so each descent may end in a local minimum. By default it starts
from `restarts=8` random decompositions and keeps the best. A decomposition extracted from a
solved relaxation with [`extract_decomposition`](../reference/decompositions.md) (for $k \ge 3$)
can be added as a start; the descent never ends above its value:

```python
from entanglement_bounds import Relaxation, extract_decomposition

R = Relaxation(tiles, (3, 3), k=3)
R.minimize(linear_entropy())                       # 0.06519134
start = extract_decomposition(R)                   # 5 states, rho_error 6e-16
start.average(linear_entropy(), (3, 3))            # 0.06519134, already an upper bound
roof_upper_bound(tiles, (3, 3), linear_entropy(), restarts=0, start=start).value
```

In the paper, the descent usually gave the better upper bound, but extraction is what makes the
[LOCC convertibility](locc.md) certificate possible.

## How it works

By the Hughston–Jozsa–Wootters theorem, the decompositions of $\rho$ into $M$ unnormalized
states $|v_i\rangle$ are the columns of $V = W U$: here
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

The gradient needs $\nabla F$. The functions of this package carry it as their attribute
`gradient`, and any other function can be given one with `gradient=`; polynomials are differentiated by central differences, evaluated for all the states
at once; any other function by forward differences, which works but is slower. Only the
direction of the descent depends on the gradient: the value is always computed exactly.
