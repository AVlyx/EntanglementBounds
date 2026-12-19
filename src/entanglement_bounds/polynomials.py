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

`SchurPolynomial` stores the coefficients $c_\lambda$, evaluates $P$, builds
$O_P$ and converts from the monomial and power-sum bases:

```python
from entanglement_bounds import SchurPolynomial

P = SchurPolynomial.from_power_sums({(): 1, (2,): -1})   # 1 - tr(rho_A^2)
P.coefficients          # {(): 1.0, (2,): -1.0, (1, 1): 1.0}
P([0.5, 0.5])           # 0.5
```
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from numbers import Real

import numpy as np
from schur_weyl import (
    addable_corners,
    dim_specht,
    isotypic_proj,
    monomial_in_schur_basis,
    schur_polynomial,
)
from schur_weyl.character import character

Partition = tuple[int, ...]


def _partition(lam: Iterable[int]) -> Partition:
    lam = tuple(int(x) for x in lam if int(x) != 0)
    if any(x < 0 for x in lam) or any(a < b for a, b in zip(lam, lam[1:])):
        raise ValueError(f"{lam} is not a partition (a non-increasing tuple of positive integers).")
    return lam


class SchurPolynomial:
    r"""A symmetric polynomial $P = \sum_\lambda c_\lambda s_\lambda$ of the entanglement spectrum.

    Args:
        coefficients: map from partitions $\lambda$ to coefficients $c_\lambda$.
            Partitions of different sizes may be mixed; the empty partition ``()``
            is the constant term. Zero coefficients are dropped.

    Examples:
        >>> P = SchurPolynomial({(2,): 1, (1, 1): -1})   # p_2 = tr(rho_A^2)
        >>> P.degree
        2
        >>> round(P([0.75, 0.25]), 6)
        0.625
        >>> (1 - P).coefficients
        {(): 1.0, (2,): -1.0, (1, 1): 1.0}
    """

    __slots__ = ("_coefficients",)

    def __init__(self, coefficients: Mapping[Iterable[int], float]):
        coeffs: dict[Partition, float] = {}
        for lam, c in coefficients.items():
            lam = _partition(lam)
            coeffs[lam] = coeffs.get(lam, 0.0) + float(c)
        self._coefficients = {lam: c for lam, c in sorted(coeffs.items(), key=_order) if c != 0}

    # ------------------------------------------------------------------ constructors
    @classmethod
    def schur(cls, lam: Iterable[int]) -> SchurPolynomial:
        r"""The single Schur polynomial $s_\lambda$.

        Examples:
            >>> SchurPolynomial.schur((1, 1))([0.75, 0.25])   # det(rho_A) for a qubit
            0.1875
        """
        return cls({tuple(lam): 1.0})

    @classmethod
    def constant(cls, c: float) -> SchurPolynomial:
        """The constant polynomial ``c``."""
        return cls({(): c})

    @classmethod
    def from_monomials(cls, coefficients: Mapping[Iterable[int], float]) -> SchurPolynomial:
        r"""$P = \sum_\mu a_\mu m_\mu$, with $m_\mu$ the monomial symmetric polynomials.

        Uses the inverse Kostka matrix, $m_\mu = \sum_\nu K^{-1}_{\mu\nu} s_\nu$.

        Examples:
            >>> SchurPolynomial.from_monomials({(1, 1, 1): 1}).coefficients   # e_3 = s_(1,1,1)
            {(1, 1, 1): 1.0}
            >>> SchurPolynomial.from_monomials({(2,): 1}).coefficients        # sum_i alpha_i^2
            {(2,): 1.0, (1, 1): -1.0}
        """
        out: dict[Partition, float] = {}
        for mu, a in coefficients.items():
            mu = _partition(mu)
            if mu == ():
                out[()] = out.get((), 0.0) + float(a)
                continue
            for c, nu in monomial_in_schur_basis(mu):
                out[nu] = out.get(nu, 0.0) + float(a) * c
        return cls(out)

    @classmethod
    def from_power_sums(cls, coefficients: Mapping[Iterable[int], float]) -> SchurPolynomial:
        r"""$P = \sum_\mu a_\mu p_\mu$, with $p_\mu = \prod_i \mathrm{tr}(\rho_A^{\mu_i})$ the power sums.

        Uses the Frobenius formula $p_\mu = \sum_{\lambda \vdash |\mu|} \chi^\lambda(\mu)\, s_\lambda$.

        Examples:
            >>> SchurPolynomial.from_power_sums({(3,): 1}).coefficients   # tr(rho_A^3)
            {(3,): 1.0, (2, 1): -1.0, (1, 1, 1): 1.0}
        """
        from schur_weyl import partitions

        out: dict[Partition, float] = {}
        for mu, a in coefficients.items():
            mu = _partition(mu)
            if mu == ():
                out[()] = out.get((), 0.0) + float(a)
                continue
            for lam in partitions(sum(mu)):
                chi = character(lam, mu)
                if chi:
                    out[lam] = out.get(lam, 0.0) + float(a) * chi
        return cls(out)

    # ------------------------------------------------------------------ properties
    @property
    def coefficients(self) -> dict[Partition, float]:
        r"""The coefficients $c_\lambda$, as a new dict ordered by degree, then by ``partitions``."""
        return dict(self._coefficients)

    @property
    def degree(self) -> int:
        """The largest $|\\lambda|$ with a nonzero coefficient (0 for constants and for zero)."""
        return max((sum(lam) for lam in self._coefficients), default=0)

    @property
    def max_height(self) -> int:
        r"""The largest number of rows $\ell(\lambda)$ with a nonzero coefficient."""
        return max((len(lam) for lam in self._coefficients), default=0)

    # ------------------------------------------------------------------ evaluation
    def __call__(self, spectrum: Sequence[float]) -> float:
        r"""Evaluate $P$ at a spectrum $\alpha$ (any length; it is not normalized).

        Examples:
            >>> SchurPolynomial({(): 1, (2,): -1, (1, 1): 1})([1, 0, 0])   # pure product state
            0.0
        """
        xs = [float(x) for x in spectrum]
        return float(
            sum(c * (1.0 if lam == () else schur_polynomial(lam, xs)) for lam, c in self._coefficients.items())
        )

    def values(self, spectra: np.ndarray) -> np.ndarray:
        r"""Evaluate $P$ at many spectra at once (the rows of ``spectra``), with `schur_values`.

        Examples:
            >>> import numpy as np
            >>> P = SchurPolynomial({(): 1, (2,): -1, (1, 1): 1})
            >>> P.values(np.array([[1, 0], [0.5, 0.5]]))
            array([0. , 0.5])
        """
        spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
        if not self._coefficients:
            return np.zeros(len(spectra))
        lams = list(self._coefficients)
        return schur_values(lams, spectra) @ np.array([self._coefficients[lam] for lam in lams])

    def homogenize(self, degree: int | None = None) -> SchurPolynomial:
        r"""The homogeneous polynomial of the given degree that agrees with $P$ on spectra summing to 1.

        Each term is multiplied by $s_{(1)}^{\,m - |\lambda|} = (\sum_i \alpha_i)^{m - |\lambda|}$,
        expanded with the Pieri rule (add one box at a time).

        Args:
            degree: the target degree $m$, at least ``self.degree``. Defaults to ``self.degree``.

        Examples:
            >>> SchurPolynomial({(): 1, (2,): -1, (1, 1): 1}).homogenize().coefficients
            {(1, 1): 2.0}
        """
        m = self.degree if degree is None else degree
        if m < self.degree:
            raise ValueError(f"cannot homogenize a polynomial of degree {self.degree} to degree {m}.")
        out: dict[Partition, float] = {}
        for lam, c in self._coefficients.items():
            terms = {lam: c}
            for _ in range(m - sum(lam)):
                grown: dict[Partition, float] = {}
                for mu, a in terms.items():
                    for row, _col in addable_corners(mu):
                        nu = list(mu) + [0]
                        nu[row] += 1
                        nu = _partition(nu)
                        grown[nu] = grown.get(nu, 0.0) + a
                terms = grown
            for mu, a in terms.items():
                out[mu] = out.get(mu, 0.0) + a
        return SchurPolynomial(out)

    def observable(self, d: int, copies: int | None = None) -> np.ndarray:
        r"""The observable $O_P$ on $(\mathbb{C}^d)^{\otimes n}$:

        $\mathrm{tr}(O_P\,\sigma^{\otimes n}) = P(\mathrm{spec}\,\sigma)$.

        $O_P = \sum_\lambda \frac{c_\lambda}{f^\lambda} \Pi^\lambda \otimes \mathbb{1}^{\otimes(n - |\lambda|)}$,
        built from the dense isotypic projectors of ``schur_weyl``. It is real
        symmetric, and commutes with permutations of the copies and with $g^{\otimes n}$.

        Args:
            d: the local dimension.
            copies: the number of copies $n \ge$ ``self.degree``. Defaults to ``self.degree``.

        Examples:
            >>> import numpy as np
            >>> O = SchurPolynomial.schur((1, 1)).observable(2)
            >>> rho = np.diag([0.75, 0.25])
            >>> round(float(np.trace(O @ np.kron(rho, rho))), 6)
            0.1875
        """
        n = self.degree if copies is None else copies
        if n < self.degree:
            raise ValueError(f"a polynomial of degree {self.degree} needs at least {self.degree} copies.")
        O = np.zeros((d**n, d**n))
        for lam, c in self._coefficients.items():
            if len(lam) > d:
                continue  # Pi^lam = 0 on (C^d)^{ot |lam|}
            block = np.ones((1, 1)) if lam == () else isotypic_proj(lam, d) / dim_specht(lam)
            O += c * np.kron(block, np.eye(d ** (n - sum(lam))))
        return O

    # ------------------------------------------------------------------ arithmetic
    def _combine(self, other, sign: float) -> SchurPolynomial:
        if isinstance(other, Real):
            other = SchurPolynomial.constant(float(other))
        if not isinstance(other, SchurPolynomial):
            return NotImplemented
        out = dict(self._coefficients)
        for lam, c in other._coefficients.items():
            out[lam] = out.get(lam, 0.0) + sign * c
        return SchurPolynomial(out)

    def __add__(self, other) -> SchurPolynomial:
        return self._combine(other, 1.0)

    __radd__ = __add__

    def __sub__(self, other) -> SchurPolynomial:
        return self._combine(other, -1.0)

    def __rsub__(self, other) -> SchurPolynomial:
        return (-self)._combine(other, 1.0)

    def __mul__(self, scalar) -> SchurPolynomial:
        if not isinstance(scalar, Real):
            return NotImplemented
        return SchurPolynomial({lam: float(scalar) * c for lam, c in self._coefficients.items()})

    __rmul__ = __mul__

    def __truediv__(self, scalar) -> SchurPolynomial:
        if not isinstance(scalar, Real):
            return NotImplemented
        return self * (1.0 / float(scalar))

    def __neg__(self) -> SchurPolynomial:
        return self * -1.0

    def __eq__(self, other) -> bool:
        if not isinstance(other, SchurPolynomial):
            return NotImplemented
        return self._coefficients == other._coefficients

    def __hash__(self) -> int:
        return hash(tuple(self._coefficients.items()))

    def __repr__(self) -> str:
        return f"SchurPolynomial({self._coefficients})"

    def __str__(self) -> str:
        if not self._coefficients:
            return "0"
        terms = []
        for lam, c in self._coefficients.items():
            name = "1" if lam == () else "s" + str(lam).replace(" ", "").replace(",)", ")")
            if lam == ():
                terms.append(f"{c:+g}")
            elif c in (1, -1):
                terms.append(("+" if c > 0 else "-") + name)
            else:
                terms.append(f"{c:+g}*{name}")
        return " ".join(terms).lstrip("+")


def schur_values(partitions: Sequence[Iterable[int]], spectra: np.ndarray) -> np.ndarray:
    r"""The matrix $s_\lambda(x)$ for the given partitions (columns) at the rows $x$ of ``spectra``.

    Vectorized through the monomial expansion $s_\lambda(x) = \sum_\beta K_{\lambda,\, \mathrm{sort}(\beta)}\, x^\beta$,
    summed over the exponent vectors $\beta$ of size $|\lambda|$, with the Kostka numbers from
    ``schur_weyl.kostka_matrix``. Exact up to rounding even where variables coincide, unlike
    the bialternant formula.

    Examples:
        >>> import numpy as np
        >>> schur_values([(2,), (1, 1)], np.array([[0.75, 0.25]]))
        array([[0.8125, 0.1875]])
    """
    from schur_weyl import kostka_matrix

    spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
    n_vars = spectra.shape[1]
    lams = [_partition(lam) for lam in partitions]
    out = np.zeros((len(spectra), len(lams)))
    for degree in sorted({sum(lam) for lam in lams}):
        cols = [t for t, lam in enumerate(lams) if sum(lam) == degree]
        if degree == 0:
            out[:, cols] = 1.0
            continue
        ps, table = kostka_matrix(degree)
        index = {mu: a for a, mu in enumerate(ps)}
        exponents = [b for b in itertools.product(range(degree + 1), repeat=n_vars) if sum(b) == degree]
        powers = np.ones((len(spectra), len(exponents)))
        for t, beta in enumerate(exponents):
            for i, b in enumerate(beta):
                if b:
                    powers[:, t] *= spectra[:, i] ** b
        for t in cols:
            row = table[index[lams[t]]]
            weights = np.array([row[index[_partition(sorted(beta, reverse=True))]] for beta in exponents], dtype=float)
            out[:, t] = powers @ weights
    return out


def _order(item):
    lam = item[0]
    return (sum(lam), tuple(-x for x in lam))


# ---------------------------------------------------------------------- named polynomials
def linear_entropy() -> SchurPolynomial:
    r"""The linear entropy $S_L = 1 - \mathrm{tr}\,\rho_A^2 = 1 - s_{(2)} + s_{(1,1)}$.

    Its convex roof is an entanglement monotone; for two qubits it equals $C^2/2$,
    with $C$ the Wootters concurrence.

    Examples:
        >>> linear_entropy().coefficients
        {(): 1.0, (2,): -1.0, (1, 1): 1.0}
        >>> linear_entropy()([0.5, 0.5])
        0.5
    """
    return SchurPolynomial.from_power_sums({(): 1, (2,): -1})


def power_sum(n: int) -> SchurPolynomial:
    r"""The power sum $p_n = \mathrm{tr}\,\rho_A^n = \sum_i \alpha_i^n$.

    Examples:
        >>> round(power_sum(3)([0.5, 0.5]), 6)
        0.25
    """
    return SchurPolynomial.from_power_sums({(n,): 1})


def elementary_symmetric(n: int) -> SchurPolynomial:
    r"""The elementary symmetric polynomial $e_n = s_{(1^n)}$, the sum of the products of $n$ distinct $\alpha_i$.

    $e_n(\alpha) = 0$ exactly when fewer than $n$ Schmidt coefficients are nonzero, so a
    strictly positive lower bound on its convex roof certifies Schmidt number at least $n$.
    $e_2 = \frac{1}{2}(1 - \mathrm{tr}\,\rho_A^2)$, and $e_{d}(\alpha) = \det \rho_A$ for $d_A = d$.

    Examples:
        >>> elementary_symmetric(2).coefficients
        {(1, 1): 1.0}
        >>> elementary_symmetric(3)([0.5, 0.5, 0.0])
        0.0
    """
    return SchurPolynomial.schur((1,) * n)


def schmidt_witness(r: int, degree: int | None = None) -> SchurPolynomial:
    r"""$e_{r+1}$, homogenized to the given degree: a positive bound on its roof certifies Schmidt number $> r$.

    $e_{r+1}(\alpha) > 0$ exactly when more than $r$ Schmidt coefficients are nonzero, so
    if the convex roof is positive, every decomposition of $\rho$ contains a state of
    Schmidt rank above $r$. Homogenizing (multiplying by $(\sum_i \alpha_i)^{n-r-1} = 1$)
    does not change the values on spectra, but lets the bound use all $n$ copies.

    Examples:
        >>> schmidt_witness(1).coefficients
        {(1, 1): 1.0}
        >>> schmidt_witness(1, degree=3).coefficients     # e_2 * s_1 = s_(2,1) + s_(1,1,1)
        {(2, 1): 1.0, (1, 1, 1): 1.0}
    """
    return elementary_symmetric(r + 1).homogenize(degree)
