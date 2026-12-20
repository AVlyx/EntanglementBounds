"""The LOCC non-convertibility test, against Nielsen's theorem, the two-qubit roof of E_1 and decompositions."""

import math

import numpy as np
import pytest
from reference import concurrence, werner

from entanglement_bounds import locc_nonconvertibility

PSI = [0.6, 0.3, 0.1]  # E_1 = 0.4, E_2 = 0.1, the initial state of Fig. 4 of the paper


def schmidt_state(coefficients, d):
    psi = np.zeros(d * d)
    for i, a in enumerate(coefficients):
        psi[i * d + i] = math.sqrt(a)
    return psi


def figure4_target(p, theta):
    """p |Phi_3><Phi_3| + (1 - p) |chi><chi|, chi = cos(theta)|00> + sin(theta)|11>."""
    phi = schmidt_state([1 / 3] * 3, 3)
    chi = np.zeros(9)
    chi[0], chi[4] = math.cos(theta), math.sin(theta)
    return p * np.outer(phi, phi) + (1 - p) * np.outer(chi, chi)


@pytest.mark.parametrize("E1", [0.05, 0.1, 0.13])
def test_two_qubits_value_is_roof_minus_monotone(E1):
    """For two qubits psi -> rho iff E_1(psi) >= roof of E_1, which level (2, 2) computes exactly."""
    rho = werner(0.8)
    roof = (1 - math.sqrt(1 - concurrence(rho) ** 2)) / 2
    result = locc_nonconvertibility([1 - E1, E1], rho, (2, 2), k=2)
    assert result.value == pytest.approx(roof - E1, abs=1e-6)
    assert result.impossible
    assert result.weights == pytest.approx([1.0], abs=1e-6)


def test_two_qubits_convertible_is_not_excluded():
    result = locc_nonconvertibility([0.8, 0.2], werner(0.8), (2, 2), k=2)
    assert not result.impossible
    assert result.value < 0


def test_state_vector_and_spectrum_agree():
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    V, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    psi = np.kron(U, V) @ schmidt_state([0.9, 0.1], 2)
    rho = werner(0.8)
    a = locc_nonconvertibility(psi, rho, (2, 2), k=1, m=2).value
    b = locc_nonconvertibility([0.1, 0.9], rho, (2, 2), k=1, m=2).value
    assert a == pytest.approx(b, abs=1e-7)


@pytest.mark.parametrize(
    "theta, possible",
    [(math.pi / 4, False), (0.3, True)],  # E_1(chi) = sin^2(theta) against E_1(psi) = 0.4, E_2(chi) = 0
)
def test_pure_targets_follow_nielsen(theta, possible):
    result = locc_nonconvertibility(PSI, figure4_target(0.0, theta), (3, 3), k=1, m=2)
    assert result.impossible is not possible
    assert result.value <= math.sin(theta) ** 2 - 0.4 + 1e-7  # a lower bound on the largest violation


def test_maximally_entangled_target_is_excluded():
    result = locc_nonconvertibility(PSI, figure4_target(1.0, 0.0), (3, 3), k=1, m=2)
    assert result.impossible
    assert 0.26 < result.value <= 2 / 3 - 0.4 + 1e-7


def test_mixed_target_with_explicit_decomposition_is_not_excluded():
    """{0.2: Phi_3, 0.8: chi} has average E = (0.317, 0.067) <= (0.4, 0.1), so psi -> rho is possible."""
    result = locc_nonconvertibility(PSI, figure4_target(0.2, 0.5), (3, 3), k=2)
    assert not result.impossible


def test_maximally_entangled_source_converts_to_anything():
    result = locc_nonconvertibility([1 / 3] * 3, figure4_target(0.8, math.pi / 4), (3, 3), k=1, m=2)
    assert not result.impossible


def test_mixed_target_is_excluded():
    result = locc_nonconvertibility(PSI, figure4_target(0.8, math.pi / 4), (3, 3), k=2)
    assert result.impossible
    assert result.value == pytest.approx(0.0263, abs=1e-3)
    assert sum(result.weights) == pytest.approx(1.0, abs=1e-6)


def test_coefficient_bound_is_inactive_for_mixed_targets():
    rho = figure4_target(0.5, math.pi / 4)
    bounded = locc_nonconvertibility(PSI, rho, (3, 3), k=1, m=2).value
    exact = locc_nonconvertibility(PSI, rho, (3, 3), k=1, m=2, coefficient_bound=None).value
    assert bounded == pytest.approx(exact, abs=1e-6)


@pytest.mark.parametrize("psi", [[0.5, 0.6], [0.2, 0.2, 0.2, 0.2, 0.2], np.ones(4)])
def test_invalid_initial_states(psi):
    with pytest.raises(ValueError):
        locc_nonconvertibility(psi, werner(0.8), (2, 2), k=1)
