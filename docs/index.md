# entanglement-bounds

Lower bounds on entanglement measures of mixed states that **converge to the exact value**,
computed with a semidefinite programming (SDP) hierarchy over the entanglement spectra of
the state's decompositions.

This is the reference implementation of

> A. Van Cleemput, O. Gühne and A. Rico,
> *Entanglement measures and LOCC conversion criteria from Schur–Weyl duality*,
> [arXiv:2610.37785](https://arxiv.org/abs/2610.37785) (2026).

## The problem

A pure state $|\psi\rangle_{AB}$ is characterized, up to local unitaries, by its
**entanglement spectrum** $\alpha = \mathrm{spec}\,\rho_A$, the squared Schmidt coefficients.
Every pure-state entanglement measure is a function $F(\alpha)$, for instance the entropy
$-\sum_i \alpha_i \log \alpha_i$ or the linear entropy $1 - \sum_i \alpha_i^2$.

A mixed state $\rho$ has many decompositions $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$,
and the measure is extended to it by the **convex roof**

$$
\widehat F(\rho) = \min_{\{p_i, \psi_i\}}\ \sum_i p_i\, F(\alpha(\psi_i)),
$$

which is hard to compute even when $\rho$ is known exactly: the minimization over
decompositions is not convex. The entanglement of formation is the convex roof of the
entropy.

## The method

For a symmetric **polynomial** $P$ of the spectrum, written in the basis of Schur polynomials,
$P = \sum_\lambda c_\lambda s_\lambda$, weak Schur sampling turns $P$ into an observable on
copies of $\rho_A$:
$P(\alpha) = \mathrm{tr}(O_P\, \rho_A^{\otimes n})$ with $O_P = \sum_\lambda \frac{c_\lambda}{f^\lambda}\Pi^\lambda$
a combination of isotypic projectors. For a decomposition $\{p_i, \psi_i\}$ with reduced
states $\rho_{A,i}$, the average of a polynomial of degree at most $m$ is then linear in

$$
\omega_{k,m} = \sum_i p_i\, |\psi_i\rangle\langle\psi_i|^{\otimes k} \otimes \rho_{A,i}^{\otimes (m-k)},
$$

with $k$ full copies of each $\psi_i$ and $m - k$ extra copies of Alice's part only:
$\sum_i p_i P(\alpha_i) = \mathrm{tr}\big((O_P \otimes \mathbb{1}_B)\,\omega_{k,m}\big)$. Replacing
$\omega_{k,m}$ by a variable $\Phi_{k,m}$ that keeps the properties every such operator has gives
the SDP

$$
\begin{aligned}
P_{\mathrm{LB}} = \min_{\Phi_{k,m}}\ & \mathrm{tr}\big((O_P \otimes \mathbb{1}_B)\,\Phi_{k,m}\big) \\
\text{s.t.}\ & \Phi_{k,m} \succeq 0, \quad \text{the } k \text{ full copies are Bose symmetric}, \\
& \mathrm{tr}_{\text{all but one full copy}}\,\Phi_{k,m} = \rho, \\
& \mathrm{tr}_B\,\Phi_{k,m} \text{ is invariant under permutations of the } m \text{ copies of } A, \\
& \text{partial transposes of } \Phi_{k,m} \text{ are positive},
\end{aligned}
$$

whose value is a lower bound on $\widehat P(\rho)$, since every $\omega_{k,m}$ is feasible. The
extra copies are cheap, as they only carry Alice's marginal, so polynomials of high degree
$m$ can be bounded with few full copies $k$. The bounds increase with $k$ and $m$. With
$m = k$ this is the full hierarchy, whose bounds converge to $\widehat P(\rho)$ as
$k \to \infty$ (de Finetti); see [The SDP hierarchy](guide/hierarchy.md). **Non-polynomial**
measures are handled by finding, inside the same SDP, the best polynomial below $F$ for the
given state.

## What is in the package

| | |
|---|---|
| [`SymmetricPolynomial`](guide/polynomials.md) | symmetric polynomials of the spectrum in the Schur basis, their observables $O_P$, conversions from power sums and monomials (from schur-weyl) |
| [`Relaxation`](reference/relaxation.md), [`polynomial_lower_bound`](reference/relaxation.md#entanglement_bounds.relaxation.polynomial_lower_bound) | the SDP hierarchy at level $(k, m)$, with all the symmetry reductions of the paper |
| [`spectral_lower_bound`](reference/spectral.md) | bounds for non-polynomial measures: entanglement of formation, Vidal's monotones, Rényi entropies |
| [`largest_excess`](guide/nonpolynomial.md#the-excess-epsilon) | the excess of a polynomial over a function, searched or proven, so that the non-polynomial bounds are proofs |
| [`roof_upper_bound`](guide/upper-bounds.md) | upper bounds on convex roofs, by HJW gradient descent over decompositions |
| [`locc_conversion`](guide/locc.md) | whether a pure state converts into a mixed state by LOCC, with a certificate either way |
| [`extract_decomposition`](guide/upper-bounds.md#extraction-from-the-sdp), [`reduce_rank`](guide/upper-bounds.md#rank-reduction) | decompositions of the state extracted from a solved relaxation, after lowering its rank |
| [`QICS`](reference/solvers.md) | a cvxpy interface to the QICS interior-point solver, the default |

The SDPs are written with [cvxpy](https://www.cvxpy.org), so a `Relaxation` can be combined
with your own constraints and objectives. The representation theory (isotypic projectors, the
Schur transform, characters, Kostka numbers, the `SymmetricPolynomial` class) comes from
[schur-weyl](https://avlyx.github.io/schur-weyl/).

## A first example

```python
import numpy as np
from entanglement_bounds import entanglement_entropy, linear_entropy, polynomial_lower_bound, spectral_lower_bound

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4      # a two-qubit Werner state

polynomial_lower_bound(rho, (2, 2), linear_entropy(), k=2)
# 0.24499999...   the exact roof, C^2 / 2 with C = 0.7

spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4).value
# 0.52176698...   a lower bound on the entanglement of formation (exactly 0.5919)
```

Continue with [Getting started](getting-started.md).

!!! note "Scope"
    This release covers the methods of the paper: the full and the simplified hierarchy, the
    non-polynomial extension with a proven excess $\epsilon$, the upper bounds from
    decompositions (extracted from the SDP or found by gradient descent), and the LOCC
    conversion test with both of its certificates.
