# Polynomials of the spectrum

The SDP bounds convex roofs of **symmetric polynomials** of the entanglement spectrum
$\alpha = (\alpha_1, \dots, \alpha_{d_A})$. They are represented by `SchurPolynomial`, which
stores the coefficients in the basis of Schur polynomials.

## Why the Schur basis

The Schur polynomials $s_\lambda$, for partitions $\lambda \vdash n$, form a basis of the
homogeneous symmetric polynomials of degree $n$. They are what weak Schur sampling measures:
for the isotypic projector $\Pi^\lambda$ on $(\mathbb{C}^{d})^{\otimes n}$ and the dimension
$f^\lambda$ of the irreducible representation of $S_n$,

$$
\mathrm{tr}\big(\Pi^\lambda \sigma^{\otimes n}\big) = f^\lambda\, s_\lambda(\mathrm{spec}\,\sigma).
$$

So the polynomial $P = \sum_\lambda c_\lambda s_\lambda$ is the expectation of the observable

$$
O_P = \sum_\lambda \frac{c_\lambda}{f^\lambda}\, \Pi^\lambda,
$$

which commutes with permutations of the copies and with every $g^{\otimes n}$. This is the
operator the SDP uses. Since $\sum_i \alpha_i = 1$, a polynomial of lower degree can always be
lifted to degree $n$ by multiplying with $s_{(1)} = \sum_i \alpha_i$, and $O_P \otimes \mathbb{1}$ does
exactly that.

A useful consequence: $s_\lambda(\alpha) = 0$ whenever $\alpha$ has fewer than $\ell(\lambda)$
nonzero entries ($\ell$ = number of rows). Schur polynomials with many rows detect the
Schmidt rank (see [Schmidt number](schmidt-number.md)).

## Building polynomials

Give the coefficients as a dict from partitions to numbers. The empty partition `()` is the
constant term.

```python
from entanglement_bounds import SchurPolynomial

P = SchurPolynomial({(): 1, (2,): -1, (1, 1): 1})
P.coefficients    # {(): 1.0, (2,): -1.0, (1, 1): 1.0}
P.degree          # 2
P([0.5, 0.5])     # 0.5
```

You rarely know the Schur coefficients by heart. Two constructors convert from the usual bases:

```python
# power sums p_mu = prod_i tr(rho_A^{mu_i}), through the characters of S_n
SchurPolynomial.from_power_sums({(): 1, (2,): -1})      # 1 - tr(rho_A^2)
SchurPolynomial.from_power_sums({(3,): 1}).coefficients
# {(3,): 1.0, (2, 1): -1.0, (1, 1, 1): 1.0}

# monomial symmetric polynomials m_mu, through the inverse Kostka matrix
SchurPolynomial.from_monomials({(1, 1, 1): 1}).coefficients   # e_3 = alpha_1 alpha_2 alpha_3 + ...
# {(1, 1, 1): 1.0}
```

Polynomials support `+`, `-`, multiplication and division by numbers, so measures can be
written as formulas:

```python
from entanglement_bounds import power_sum

tsallis_3 = (1 - power_sum(3)) / 2        # (1 - tr rho_A^3) / 2
print(tsallis_3)
# 0.5 -0.5*s(3) +0.5*s(2,1) -0.5*s(1,1,1)
```

Named polynomials:

| function | polynomial |
|---|---|
| `linear_entropy()` | $1 - \sum_i \alpha_i^2$ |
| `power_sum(n)` | $\sum_i \alpha_i^n = \mathrm{tr}\,\rho_A^n$ |
| `elementary_symmetric(n)` | $e_n = s_{(1^n)}$, the sum of products of $n$ distinct $\alpha_i$ |
| `schmidt_witness(r, degree)` | $e_{r+1}$ homogenized to `degree`; positive iff Schmidt rank $> r$ |

## Evaluating and building observables

```python
import numpy as np

P = SchurPolynomial.from_power_sums({(): 1, (2,): -1})
P([0.7, 0.3])                                   # one spectrum: 0.42
P.values(np.array([[0.7, 0.3], [0.5, 0.5]]))    # many at once: array([0.42, 0.5 ])

O = P.observable(d=2)                           # O_P on (C^2)^{ot 2}, a 4 x 4 matrix
rho_A = np.diag([0.7, 0.3])
np.trace(O @ np.kron(rho_A, rho_A))             # 0.42

P.homogenize(3).coefficients                    # the same values on spectra, degree 3
# {(2, 1): 2.0, (1, 1, 1): 2.0}
```

`P(spectrum)` evaluates each $s_\lambda$ with `schur_weyl.schur_polynomial` (Jacobi–Trudi);
`P.values(spectra)` is vectorized through the Kostka numbers,
$s_\lambda(x) = \sum_\beta K_{\lambda, \mathrm{sort}(\beta)}\, x^\beta$, and is what the
non-polynomial bounds use internally.
