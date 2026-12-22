"""The largest excess of a polynomial over a function: search, certificate, and their use in the bounds."""

import math

import numpy as np
import pytest
from reference import werner
from schur_weyl import partitions

from entanglement_bounds import (
    SymmetricPolynomial,
    entanglement_entropy,
    largest_excess,
    linear_entropy,
    spectral_lower_bound,
    vidal_monotone,
)


def sorted_grid(d, N):
    """All sorted spectra with N * alpha integral."""
    rows = [list(lam) + [0] * (d - len(lam)) for lam in partitions(N, max_height=d)]
    return np.array(rows, dtype=float) / N


def grid_maximum(P, F, d, N):
    X = sorted_grid(d, N)
    return float(np.max(P.values(X) - np.array([F(x) for x in X])))


def bumpy_polynomial(d, degree, seed):
    """2.6 S_L plus noise: below the entropy near product states, above it near the maximally mixed state."""
    rng = np.random.default_rng(seed)
    noise = {lam: 0.3 * rng.normal() for n in range(2, degree + 1) for lam in partitions(n, max_height=d)}
    base = linear_entropy().coefficients
    return SymmetricPolynomial({lam: 2.6 * base.get(lam, 0) + noise.get(lam, 0) for lam in set(base) | set(noise)})


def test_interior_maximum():
    """4.4 a1 a2 - h(a1) is largest at (1/2, 1/2), where it is 0.1."""
    P = SymmetricPolynomial.from_monomials({(1, 1): 4.4})
    result = largest_excess(P, entanglement_entropy, 2, certify=True)
    assert result.value == pytest.approx(0.1, abs=1e-12)
    np.testing.assert_allclose(result.spectrum, [0.5, 0.5], atol=1e-8)
    assert result.value <= result.bound <= result.value + 1e-6
    assert result.converged


def test_polynomial_below_the_function():
    """The linear entropy is below the entropy in bits, with equality only on product states."""
    result = largest_excess(linear_entropy(), entanglement_entropy, 3, certify=True)
    assert abs(result.value) < 1e-12
    assert result.value <= result.bound <= 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_certificate_bounds_a_fine_grid(seed):
    P = bumpy_polynomial(3, 4, seed)
    result = largest_excess(P, entanglement_entropy, 3, certify=True)
    on_grid = grid_maximum(P, entanglement_entropy, 3, 400)
    assert on_grid <= result.bound
    assert on_grid <= result.value + 1e-6  # the search found the maximum
    assert result.bound <= result.value + 1e-6


def test_maximum_at_a_generic_spectrum():
    """-(p2 - 0.46)^2 - (p3 - 0.244)^2 vanishes only at (0.6, 0.3, 0.1), the spectrum with these power sums."""
    P = SymmetricPolynomial.from_power_sums(
        {(2, 2): -1, (2,): 0.92, (3, 3): -1, (3,): 0.488, (): -(0.46**2 + 0.244**2)}
    )
    result = largest_excess(P, lambda a: 0.0, 3, certify=True)
    np.testing.assert_allclose(result.spectrum, [0.6, 0.3, 0.1], atol=1e-6)
    assert abs(result.value) < 1e-12
    assert result.value <= result.bound <= 1e-6
    assert result.cells > 100  # the certificate had to zoom in on the maximum


@pytest.mark.parametrize("gradient", [None, lambda a: np.zeros_like(a)])
def test_generic_maximum_with_and_without_gradient(gradient):
    """The derivative-free and the gradient refinements both find the maximum at (0.6, 0.3, 0.1)."""
    P = SymmetricPolynomial.from_power_sums(
        {(2, 2): -1, (2,): 0.92, (3, 3): -1, (3,): 0.488, (): -(0.46**2 + 0.244**2)}
    )
    result = largest_excess(P, lambda a: 0.0, 3, gradient=gradient)
    np.testing.assert_allclose(result.spectrum, [0.6, 0.3, 0.1], atol=1e-6)
    assert abs(result.value) < 1e-11


@pytest.mark.parametrize("d", [3, 5, 6])
def test_gradient_search_matches_the_derivative_free_one(d):
    """The entropy carries its gradient; a plain wrapper of it does not, and gets Nelder-Mead."""
    P = bumpy_polynomial(d, 4, d)
    with_gradient = largest_excess(P, entanglement_entropy, d)
    without = largest_excess(P, lambda a: entanglement_entropy(a), d)
    assert with_gradient.value >= without.value - 1e-9
    assert with_gradient.value == pytest.approx(without.value, abs=1e-7)
    spectrum = with_gradient.spectrum
    assert np.all(np.diff(spectrum) <= 0) and spectrum.min() >= 0 and spectrum.sum() == pytest.approx(1.0)
    explicit = largest_excess(P, lambda a: entanglement_entropy(a), d, gradient=entanglement_entropy.gradient)
    assert explicit.value == pytest.approx(with_gradient.value, abs=1e-12)


def test_vidal_monotone_in_four_dimensions():
    rng = np.random.default_rng(5)
    P = SymmetricPolynomial({lam: rng.normal() for n in range(4) for lam in partitions(n, max_height=4)})
    E2 = vidal_monotone(2)
    result = largest_excess(P, E2, 4, certify=True)
    assert grid_maximum(P, E2, 4, 60) <= result.bound <= result.value + 1e-6


def test_one_dimension():
    """A rank-one marginal has the single spectrum (1)."""
    result = largest_excess(SymmetricPolynomial({(): 0.3}), entanglement_entropy, 1, certify=True)
    assert result.value == pytest.approx(0.3) and result.bound == pytest.approx(0.3)


def test_cell_budget_gives_a_looser_valid_bound():
    P = bumpy_polynomial(3, 4, 0)
    full = largest_excess(P, entanglement_entropy, 3, certify=True)
    with pytest.warns(RuntimeWarning, match="certificate stopped"):
        cut = largest_excess(P, entanglement_entropy, 3, certify=True, max_cells=1)
    assert full.cells > 1 and not cut.converged
    assert cut.bound >= full.bound - 1e-12


def test_search_without_certificate():
    P = SymmetricPolynomial.from_monomials({(1, 1): 4.4})
    result = largest_excess(P, entanglement_entropy, 2)
    assert result.bound is None
    assert result.value == pytest.approx(0.1, abs=1e-12)


def test_invalid_dimension():
    with pytest.raises(ValueError, match="d must be"):
        largest_excess(linear_entropy(), entanglement_entropy, 0)


def test_certified_entanglement_of_formation():
    """Certifying costs at most atol = 1e-6 on the bound of the paper at level (2, 4)."""
    rho = werner(0.8)
    searched = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4)
    certified = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4, certify=True)
    assert certified.certified and not searched.certified
    assert certified.excess >= searched.excess
    assert searched.value - 1e-6 <= certified.value <= searched.value
    x = (1 + math.sqrt(1 - 0.7**2)) / 2  # Wootters, C = 0.7
    assert certified.value <= entanglement_entropy([x, 1 - x])
