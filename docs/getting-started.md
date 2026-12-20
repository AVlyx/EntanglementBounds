# Getting started

## Installation

Requires Python ≥ 3.11.

```bash
pip install git+https://github.com/AVlyx/EntanglementBounds
```

This installs [numpy](https://numpy.org), [scipy](https://scipy.org),
[cvxpy](https://www.cvxpy.org), the interior-point solver [QICS](https://github.com/kerry-he/qics)
and [schur-weyl](https://avlyx.github.io/schur-weyl/) (version 1.1.1 or later, whose compiled
core makes the representation theory fast). If you have a MOSEK license, install `mosek` as
well: it is then used automatically (see [Solvers](guide/solvers.md)).

For development, clone the repository and install it in editable mode with the `dev` extra:

```bash
pip install -e ".[dev]"
pytest
```

## Your first bound

States are plain numpy density matrices on $\mathbb{C}^{d_A} \otimes \mathbb{C}^{d_B}$, in the
usual Kronecker ordering (index $a\, d_B + b$ for $|a\rangle|b\rangle$). The spectrum is always
that of Alice's reduced state $\rho_A$.

```python
import numpy as np
from entanglement_bounds import linear_entropy, polynomial_lower_bound

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4

polynomial_lower_bound(rho, dims=(2, 2), polynomial=linear_entropy(), k=2)
# 0.24499999189...
```

`linear_entropy()` is the polynomial $S_L(\alpha) = 1 - \sum_i \alpha_i^2$, and the result is a
lower bound on its convex roof. For two qubits this roof is known, $C^2/2$ with $C$ the
Wootters concurrence ($C = 0.7$ here), and level $k = 2$ already reaches it.

## Levels of the hierarchy

The bound depends on two integers:

* $k$, the number of **full copies** of the states $\psi_i$ of the decomposition that the SDP
  variable keeps track of. The bounds increase with $k$ and converge to the convex roof.
* $m \ge k$, the total number of copies of **Alice's marginals** $\rho_{A,i}$. The extra
  $m - k$ copies are cheaper than full copies, since they do not carry Bob's system. A
  polynomial of degree $n$ needs $m \ge n$.

`m` defaults to `k` (the full hierarchy of the paper). For the bound-entangled state built from
the Tiles unextendible product basis, a $3 \times 3$ state of rank 4:

```python
e = np.eye(3)
upb = [np.kron(e[0], e[0] - e[1]), np.kron(e[2], e[1] - e[2]), np.kron(e[0] - e[1], e[2]),
       np.kron(e[1] - e[2], e[0]), np.kron(e.sum(0), e.sum(0))]
tiles = (np.eye(9) - sum(np.outer(v, v) / (v @ v) for v in upb)) / 4

for k, m in [(1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]:
    print(k, m, polynomial_lower_bound(tiles, (3, 3), linear_entropy(), k, m))
```

```text
1 2 0.0347202...
1 3 0.0573762...
2 2 0.0651913...
2 3 0.0651913...
3 3 0.0651913...
```

The bound saturates at $0.0651913$, which is also reached by an explicit decomposition (an
upper bound), so it is the exact value of the convex roof.

## Non-polynomial measures

For a function that is not a polynomial, such as the entropy, use `spectral_lower_bound`. It
finds the polynomial of degree $m$ below the function that gives the best bound for this state:

```python
from entanglement_bounds import entanglement_entropy, spectral_lower_bound, vidal_monotone

bound = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4)
bound.value        # 0.52176698...  lower bound on the entanglement of formation (in bits)
bound.polynomial   # the polynomial P <= entropy that achieves it

spectral_lower_bound(rho, (2, 2), vidal_monotone(1), k=2).value
# 0.1429286        the exact roof of E_1 = 1 - alpha_max, (1 - sqrt(1 - C^2)) / 2
```

## Where to go next

* [Polynomials of the spectrum](guide/polynomials.md): building $P$ in the Schur basis.
* [The SDP hierarchy](guide/hierarchy.md): what `Relaxation` builds, the options, and how to
  add your own constraints.
* [Non-polynomial measures](guide/nonpolynomial.md): how `spectral_lower_bound` works.
* [Schmidt number](guide/schmidt-number.md): certifying the dimensionality of entanglement.
* [Solvers and performance](guide/solvers.md): which solver to use, and how far it scales.
