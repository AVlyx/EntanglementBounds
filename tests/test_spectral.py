"""Lower bounds on convex roofs of non-polynomial functions, against closed forms and the values in the paper."""

import math

import numpy as np
import pytest
from reference import concurrence, tiles_upb, werner

from entanglement_bounds import (
    Relaxation,
    entanglement_entropy,
    linear_entropy,
    renyi_entropy,
    spectral_lower_bound,
    vidal_monotone,
)


def wootters(rho):
    C = concurrence(rho)
    x = (1 + math.sqrt(1 - C**2)) / 2
    return entanglement_entropy([x, 1 - x])


@pytest.mark.parametrize("p", [0.5, 0.8])
def test_two_qubit_vidal_monotone_is_exact_at_degree_two(p):
    """For two qubits the roof of E_1 is (1 - sqrt(1 - C^2)) / 2, reached at k = m = 2."""
    rho = werner(p)
    exact = (1 - math.sqrt(1 - concurrence(rho) ** 2)) / 2
    assert spectral_lower_bound(rho, (2, 2), vidal_monotone(1), k=2).value == pytest.approx(exact, abs=1e-6)


def test_entanglement_of_formation_is_below_wootters_and_improves_with_m():
    rho = werner(0.8)
    low = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2).value
    high = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4).value
    assert low == pytest.approx(0.49, abs=1e-6)  # the paper, level (2, 2)
    assert high == pytest.approx(0.521767, abs=1e-5)  # the paper, level (2, 4)
    assert low <= high <= wootters(rho) + 1e-8


def test_polynomial_function_gives_the_polynomial_bound():
    """For F = S_L, a polynomial of degree 2, the best P <= F is F itself."""
    rho = werner(0.8)
    S_L = lambda a: 1 - float(np.sum(np.asarray(a) ** 2))  # noqa: E731
    bound = spectral_lower_bound(rho, (2, 2), S_L, k=2)
    assert bound.value == pytest.approx(0.245, abs=1e-6)
    assert bound.polynomial(np.array([0.3, 0.7])) == pytest.approx(S_L([0.3, 0.7]), abs=1e-5)


PAPER = {
    ("E1", (1, 2)): 0.017592243,
    ("E1", (2, 2)): 0.033434048,
    ("EF", (1, 2)): 0.069440511,
    ("EF", (2, 2)): 0.13038267,
}


@pytest.mark.parametrize("key", list(PAPER))
def test_tiles_upb_values_from_the_paper(key):
    name, (k, m) = key
    F = vidal_monotone(1) if name == "E1" else entanglement_entropy
    assert spectral_lower_bound(tiles_upb(), (3, 3), F, k, m).value == pytest.approx(PAPER[key], abs=5e-7)


def test_result_fields_and_reuse_of_a_relaxation():
    rho = werner(0.7)
    relaxation = Relaxation(rho, (2, 2), 1, 2)
    bound = spectral_lower_bound(rho, (2, 2), renyi_entropy(0.5), 1, relaxation=relaxation)
    assert bound.value == pytest.approx(bound.sdp_value - bound.excess)
    assert bound.excess >= 0 and bound.rounds >= 1
    assert bound.polynomial.degree == 2
    # The polynomial lies below F (up to the excess) on the points used.
    F = renyi_entropy(0.5)
    values = np.array([F(x) for x in bound.points])
    assert np.all(bound.polynomial.values(bound.points) <= values + bound.excess + 1e-7)
    # ... and its SDP bound is the bound on F, before subtracting the excess.
    assert relaxation.minimize(bound.polynomial).value == pytest.approx(bound.sdp_value, abs=1e-6)
    assert relaxation.minimize(linear_entropy()).value > 0


def test_degree_must_fit():
    with pytest.raises(ValueError, match="degree 3"):
        spectral_lower_bound(werner(0.5), (2, 2), entanglement_entropy, k=2, degree=3)
