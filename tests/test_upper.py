"""Upper bounds on convex roofs by descent over decompositions, against closed forms and the SDP lower bounds."""

import math

import numpy as np
import pytest
from reference import concurrence, random_state, werner

from entanglement_bounds import (
    Relaxation,
    entanglement_entropy,
    extract_decomposition,
    linear_entropy,
    polynomial_lower_bound,
    renyi_entropy,
    roof_upper_bound,
    vidal_monotone,
)


def binary(x):
    return entanglement_entropy([x, 1 - x])


@pytest.mark.parametrize("p", [0.5, 0.8])
def test_two_qubit_roofs_are_reached(p):
    """Wootters' formulas: E_F = h((1 + sqrt(1 - C^2)) / 2), E_1 = (1 - sqrt(1 - C^2)) / 2, S_L = C^2 / 2."""
    rho = werner(p)
    C = concurrence(rho)
    x = (1 + math.sqrt(1 - C**2)) / 2
    cases = [(entanglement_entropy, binary(x)), (vidal_monotone(1), 1 - x), (linear_entropy(), C**2 / 2)]
    for function, exact in cases:
        bound = roof_upper_bound(rho, (2, 2), function, restarts=2)
        assert bound.value == pytest.approx(exact, abs=1e-9)
        assert bound.value >= exact - 1e-12


def test_isotropic_entanglement_of_formation():
    """Terhal and Vollbrecht: for a 3 x 3 isotropic state of fidelity F <= 8/9, E_F = R(F)."""
    phi = np.eye(3).reshape(-1) / np.sqrt(3)
    rho = 0.7 * np.outer(phi, phi) + 0.3 * np.eye(9) / 9
    F = 0.7 + 0.3 / 9
    gamma = (math.sqrt(F) + math.sqrt(2 * (1 - F))) ** 2 / 3
    exact = binary(gamma) + (1 - gamma)
    assert roof_upper_bound(rho, (3, 3), entanglement_entropy, restarts=2).value == pytest.approx(exact, abs=1e-8)


def test_brackets_the_roof_with_the_sdp():
    rho = random_state(6, 3, np.random.default_rng(3))
    lower = polynomial_lower_bound(rho, (2, 3), linear_entropy(), k=2)
    upper = roof_upper_bound(rho, (2, 3), linear_entropy(), restarts=3)
    assert lower <= upper.value + 1e-7
    assert upper.value - lower < 1e-3  # level 2 is nearly tight here


def test_the_decomposition_is_exact_and_gives_the_value():
    rho = random_state(6, 3, np.random.default_rng(4))
    bound = roof_upper_bound(rho, (2, 3), entanglement_entropy, restarts=2)
    d = bound.decomposition
    assert d.rho_error < 1e-10
    assert d.probabilities.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(np.linalg.norm(d.states, axis=0), 1.0)
    assert d.average(entanglement_entropy, (2, 3)) == pytest.approx(bound.value, abs=1e-12)


def test_start_from_an_extracted_decomposition():
    """The descent from a given decomposition never ends above its value."""
    rho = random_state(4, 2, np.random.default_rng(1), real=True)
    R = Relaxation(rho, (2, 2), k=3)
    R.minimize(linear_entropy())
    start = extract_decomposition(R)
    bound = roof_upper_bound(rho, (2, 2), linear_entropy(), restarts=0, start=start)
    assert bound.values[0] == bound.value <= start.average(linear_entropy(), (2, 2)) + 1e-12


def test_pure_and_separable_states():
    psi = np.array([math.sqrt(0.7), 0, 0, math.sqrt(0.3)])
    pure = roof_upper_bound(np.outer(psi, psi), (2, 2), entanglement_entropy, restarts=1)
    assert pure.value == pytest.approx(binary(0.7), abs=1e-12)
    separable = roof_upper_bound(np.diag([0.5, 0, 0, 0.5]), (2, 2), entanglement_entropy, restarts=2)
    assert separable.value < 1e-10


def test_functions_without_gradient_are_differentiated_numerically():
    rho = werner(0.8)
    exact = roof_upper_bound(rho, (2, 2), entanglement_entropy, restarts=2).value
    plain = roof_upper_bound(rho, (2, 2), lambda a: entanglement_entropy(a), restarts=2).value
    assert plain == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("function", [entanglement_entropy, vidal_monotone(1), renyi_entropy(2), renyi_entropy(0.5)])
def test_gradients_of_the_spectral_functions(function):
    a, h = np.array([0.5, 0.3, 0.2]), 1e-6
    numeric = [(function(a + h * e) - function(a - h * e)) / (2 * h) for e in np.eye(3)]
    np.testing.assert_allclose(function.gradient(a), numeric, atol=1e-6)


def test_invalid_arguments():
    rho = werner(0.8)
    with pytest.raises(ValueError, match="below the rank"):
        roof_upper_bound(rho, (2, 2), entanglement_entropy, terms=3)
    with pytest.raises(ValueError, match="at least one start"):
        roof_upper_bound(rho, (2, 2), entanglement_entropy, restarts=0)
