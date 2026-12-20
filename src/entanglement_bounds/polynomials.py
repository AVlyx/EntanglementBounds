r"""Symmetric polynomials of the entanglement spectrum, written in the Schur basis.

Every symmetric polynomial $P$ of the spectrum $\alpha = \mathrm{spec}\,\rho_A$ of
degree at most $m$ can be written as

$$
P(\alpha) = \sum_{\lambda} c_\lambda\, s_\lambda(\alpha),
$$

with $s_\lambda$ the Schur polynomials. This basis is the natural one for the
SDP, because weak Schur sampling turns each $s_\lambda$ into an observable on
$|\lambda|$ copies of $\rho_A$:

$$
\mathrm{tr}\big(\Pi^\lambda \rho_A^{\otimes |\lambda|}\big) = f^\lambda s_\lambda(\alpha),
\qquad
O_P = \sum_\lambda \frac{c_\lambda}{f^\lambda}\, \Pi^\lambda \otimes \mathbb{1}^{\otimes (n - |\lambda|)},
$$

where $\Pi^\lambda$ is the isotypic projector and $f^\lambda$ the dimension of the
Specht module. Terms of lower degree are padded with identities, which is exact
because $\mathrm{tr}\,\rho_A = 1$ (equivalently $s_{(1)}(\alpha) = 1$).

Polynomials are [`schur_weyl.SymmetricPolynomial`](https://avlyx.github.io/schur-weyl/)
objects, re-exported here: they store the coefficients $c_\lambda$, evaluate $P$ at
many spectra at once, build $O_P$, and convert from the monomial, power-sum,
elementary and complete bases. This module adds the polynomials that matter for
entanglement:

```python
from entanglement_bounds import SymmetricPolynomial, linear_entropy

P = SymmetricPolynomial.from_power_sums({(): 1, (2,): -1})   # 1 - tr(rho_A^2)
P == linear_entropy()   # True
P.coefficients          # {(): 1, (2,): -1, (1, 1): 1}
P([0.5, 0.5])           # 0.5
```
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

from schur_weyl import SymmetricPolynomial

Partition = tuple[int, ...]


def as_real_polynomial(polynomial: SymmetricPolynomial | Mapping) -> SymmetricPolynomial:
    """``polynomial`` (or a dict of Schur coefficients) with float coefficients.

    The SDP needs real coefficients (so that $O_P$ is Hermitian), and floats keep the numpy
    work in float64 whatever number type the coefficients were given in.
    """
    P = polynomial if isinstance(polynomial, SymmetricPolynomial) else SymmetricPolynomial(polynomial)
    coefficients = P.coefficients
    if not all(isinstance(c, Real) for c in coefficients.values()):
        raise ValueError("the polynomial must have real coefficients.")
    return SymmetricPolynomial({lam: float(c) for lam, c in coefficients.items()})


# ---------------------------------------------------------------------- named polynomials
def linear_entropy() -> SymmetricPolynomial:
    r"""The linear entropy $S_L = 1 - \mathrm{tr}\,\rho_A^2 = 1 - s_{(2)} + s_{(1,1)}$.

    Its convex roof is an entanglement monotone; for two qubits it equals $C^2/2$,
    with $C$ the Wootters concurrence.

    Examples:
        >>> linear_entropy().coefficients
        {(): 1, (2,): -1, (1, 1): 1}
        >>> linear_entropy()([0.5, 0.5])
        0.5
    """
    return SymmetricPolynomial.from_power_sums({(): 1, (2,): -1})


def power_sum(n: int) -> SymmetricPolynomial:
    r"""The power sum $p_n = \mathrm{tr}\,\rho_A^n = \sum_i \alpha_i^n$.

    Examples:
        >>> round(power_sum(3)([0.5, 0.5]), 6)
        0.25
    """
    return SymmetricPolynomial.from_power_sums({(n,): 1})


def elementary_symmetric(n: int) -> SymmetricPolynomial:
    r"""The elementary symmetric polynomial $e_n = s_{(1^n)}$, the sum of the products of $n$ distinct $\alpha_i$.

    $e_n(\alpha) = 0$ exactly when fewer than $n$ Schmidt coefficients are nonzero, so a
    strictly positive lower bound on its convex roof certifies Schmidt number at least $n$.
    $e_2 = \frac{1}{2}(1 - \mathrm{tr}\,\rho_A^2)$, and $e_{d}(\alpha) = \det \rho_A$ for $d_A = d$.

    Examples:
        >>> elementary_symmetric(2).coefficients
        {(1, 1): 1}
        >>> elementary_symmetric(3)([0.5, 0.5, 0.0])
        0.0
    """
    return SymmetricPolynomial.schur((1,) * n)


def schmidt_witness(r: int, degree: int | None = None) -> SymmetricPolynomial:
    r"""$e_{r+1}$, homogenized to the given degree: a positive bound on its roof certifies Schmidt number $> r$.

    $e_{r+1}(\alpha) > 0$ exactly when more than $r$ Schmidt coefficients are nonzero, so
    if the convex roof is positive, every decomposition of $\rho$ contains a state of
    Schmidt rank above $r$. Homogenizing (multiplying by $(\sum_i \alpha_i)^{n-r-1} = 1$)
    does not change the values on spectra, but lets the bound use all $n$ copies.

    Examples:
        >>> schmidt_witness(1).coefficients
        {(1, 1): 1}
        >>> schmidt_witness(1, degree=3).coefficients     # e_2 * s_1 = s_(2,1) + s_(1,1,1)
        {(2, 1): 1, (1, 1, 1): 1}
    """
    return elementary_symmetric(r + 1).homogenize(degree)
