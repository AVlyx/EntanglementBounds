"""Polynomials of the spectrum (schur_weyl.SymmetricPolynomial) and their observables. These also cross-check
schur_weyl: characters, Kostka numbers, isotypic projectors and Schur polynomials must all agree with each other."""

import itertools
from fractions import Fraction

import numpy as np
import pytest
from schur_weyl import apply_isotypic_proj, dim_specht, partitions, power_sum, schur_polynomial, schur_polynomials
from schur_weyl.sw_measure import schur_weyl_measure

from entanglement_bounds import SymmetricPolynomial, elementary_symmetric, linear_entropy, schmidt_witness
from entanglement_bounds.polynomials import as_real_polynomial

rng = np.random.default_rng(0)


def random_density(d):
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = X @ X.conj().T
    return rho / np.trace(rho).real


def tensor_power(rho, n):
    out = np.ones((1, 1))
    for _ in range(n):
        out = np.kron(out, rho)
    return out


@pytest.mark.parametrize("d, n", [(2, 2), (2, 3), (3, 3), (2, 4), (3, 4)])
def test_weak_schur_sampling(d, n):
    """tr(Pi^lam rho^{ot n}) = f^lam s_lam(spec rho): the observable of s_lam has expectation s_lam."""
    rho = random_density(d)
    spec = np.linalg.eigvalsh(rho)
    measure = schur_weyl_measure(list(spec), k=n)
    for lam in partitions(n):
        O = SymmetricPolynomial.schur(lam).observable(d)
        value = np.trace(O @ tensor_power(rho, n)).real
        assert value == pytest.approx(schur_polynomial(lam, list(spec)), abs=1e-12)
        assert dim_specht(lam) * value == pytest.approx(measure.get(lam, 0.0), abs=1e-10)


def test_observable_with_lower_degree_terms_and_padding():
    rho = random_density(3)
    spec = np.linalg.eigvalsh(rho)
    P = SymmetricPolynomial({(): 0.5, (1,): -2.0, (2, 1): 3.0, (1, 1): 1.5})
    for n in (3, 4):
        assert np.trace(P.observable(3, copies=n) @ tensor_power(rho, n)).real == pytest.approx(P(spec), abs=1e-12)


def test_observable_matches_apply_isotypic_proj():
    """The dense isotypic projectors and the tensor routine apply_isotypic_proj give the same operator."""
    d, n = 3, 3
    psi = rng.normal(size=(d,) * n + (4,))
    for lam in partitions(n, max_height=d):
        dense = SymmetricPolynomial.schur(lam).observable(d) * dim_specht(lam)
        applied = apply_isotypic_proj(psi, lam, axes=tuple(range(n)))
        assert np.allclose(dense @ psi.reshape(d**n, -1), applied.reshape(d**n, -1))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_power_sums_and_monomials_agree_with_schur_weyl(n):
    x = list(rng.dirichlet(np.ones(4)))
    for mu in partitions(n):
        assert SymmetricPolynomial.from_power_sums({mu: 1})(x) == pytest.approx(power_sum(mu, x), abs=1e-12)


def test_from_monomials():
    x = [0.5, 0.3, 0.2]
    assert SymmetricPolynomial.from_monomials({(2,): 1})(x) == pytest.approx(sum(t**2 for t in x))
    e2 = sum(a * b for a, b in itertools.combinations(x, 2))
    assert SymmetricPolynomial.from_monomials({(1, 1): 1})(x) == pytest.approx(e2)
    assert SymmetricPolynomial.from_monomials({(): 2})(x) == 2


@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_homogenize_preserves_values_on_the_simplex(degree):
    P = SymmetricPolynomial({(): 1.0, (1,): -0.5, (2,): 2.0, (1, 1): -1.0})
    H = P.homogenize(degree)
    assert H.degree == degree and all(sum(lam) == degree for lam in H.coefficients)
    for _ in range(5):
        x = rng.dirichlet(np.ones(3))
        assert H(x) == pytest.approx(P(x), abs=1e-12)


def test_batched_schur_polynomials_match_single_evaluation():
    X = rng.dirichlet(np.ones(3), size=20)
    X[0] = [1 / 3] * 3  # coinciding variables
    lams = [lam for n in range(0, 6) for lam in partitions(n)]
    expected = np.array([[schur_polynomial(lam, list(x)) for lam in lams] for x in X])
    assert np.allclose(schur_polynomials(lams, X), expected, atol=1e-14)


def test_as_real_polynomial():
    P = as_real_polynomial({(2,): Fraction(1, 3), (): 1})
    assert P.coefficients == {(): 1.0, (2,): 1 / 3}
    assert all(type(c) is float for c in P.coefficients.values())
    with pytest.raises(ValueError, match="real coefficients"):
        as_real_polynomial(SymmetricPolynomial({(1,): 1j}))


def test_named_polynomials():
    x = [0.6, 0.3, 0.1]
    assert linear_entropy()(x) == pytest.approx(1 - sum(t**2 for t in x))
    assert elementary_symmetric(3)(x) == pytest.approx(0.6 * 0.3 * 0.1)
    assert elementary_symmetric(2)(x) == pytest.approx(0.5 * linear_entropy()(x))
    assert schmidt_witness(2, degree=4)(x) == pytest.approx(0.6 * 0.3 * 0.1)
    assert schmidt_witness(1, degree=3)([0.7, 0.3, 0.0]) == pytest.approx(0.21)
    assert schmidt_witness(2, degree=4)([0.7, 0.3, 0.0]) == 0


def test_arithmetic():
    P = SymmetricPolynomial({(2,): 1.0})
    Q = SymmetricPolynomial({(1, 1): 2.0})
    assert (P + Q).coefficients == {(2,): 1.0, (1, 1): 2.0}
    assert (P - P).coefficients == {}
    assert (2 * P - 1).coefficients == {(): -1.0, (2,): 2.0}
    assert (1 - P) == -(P - 1)
    assert (Q / 2) == SymmetricPolynomial.schur((1, 1))
    x = [0.6, 0.4]
    assert (P * Q)(x) == pytest.approx(P(x) * Q(x))  # Littlewood-Richardson


def test_invalid_partition():
    with pytest.raises(ValueError, match="not a partition"):
        SymmetricPolynomial({(1, 2): 1.0})
    with pytest.raises(ValueError, match="degree 3"):
        SymmetricPolynomial.schur((3,)).homogenize(2)
