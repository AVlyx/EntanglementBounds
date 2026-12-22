"""The LOCC conversion test, against Nielsen's theorem, the two-qubit roof of E_1 and explicit decompositions."""

import math

import numpy as np
import pytest
from reference import concurrence, werner

from entanglement_bounds import locc_conversion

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


def vidal_averages(decomposition, dims):
    """sum_i p_i E_j(psi_i) for j = 1, ..., d_A - 1, from scratch."""
    dA, dB = dims
    out = np.zeros(dA - 1)
    for p, state in zip(decomposition.probabilities, decomposition.states.T):
        alpha = np.linalg.svd(state.reshape(dA, dB), compute_uv=False) ** 2
        out += p * (1 - np.cumsum(alpha)[: dA - 1])
    return out


def assert_certifies_conversion(result, psi_spectrum, rho, dims):
    """The decomposition reproduces rho and satisfies the Jonathan-Plenio inequalities."""
    d = result.decomposition
    assert result.verdict == "possible" and result.possible and not result.impossible
    assert np.allclose((d.states * d.probabilities) @ d.states.conj().T, rho, atol=1e-10)
    assert np.allclose(np.linalg.norm(d.states, axis=0), 1)
    E_psi = 1 - np.cumsum(sorted(psi_spectrum, reverse=True))[: dims[0] - 1]
    assert np.all(vidal_averages(d, dims) <= E_psi)


# ----------------------------------------------------------------------------- impossible


@pytest.mark.parametrize("E1", [0.05, 0.1, 0.13])
def test_two_qubits_value_is_roof_minus_monotone(E1):
    """For two qubits psi -> rho iff E_1(psi) >= roof of E_1, which level (2, 2) computes exactly."""
    rho = werner(0.8)
    roof = (1 - math.sqrt(1 - concurrence(rho) ** 2)) / 2
    result = locc_conversion([1 - E1, E1], rho, (2, 2), k=2)
    assert result.value == pytest.approx(roof - E1, abs=1e-6)
    assert result.verdict == "impossible" and result.impossible
    assert result.weights == pytest.approx([1.0], abs=1e-6)
    assert result.decomposition is None


def test_state_vector_and_spectrum_agree():
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    V, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    psi = np.kron(U, V) @ schmidt_state([0.9, 0.1], 2)
    rho = werner(0.8)
    a = locc_conversion(psi, rho, (2, 2), k=1, m=2).value
    b = locc_conversion([0.1, 0.9], rho, (2, 2), k=1, m=2).value
    assert a == pytest.approx(b, abs=1e-7)


def test_pure_target_beyond_nielsen_is_excluded():
    """E_1(chi) = sin^2(pi/4) = 0.5 > E_1(psi) = 0.4."""
    result = locc_conversion(PSI, figure4_target(0.0, math.pi / 4), (3, 3), k=1, m=2)
    assert result.impossible
    assert result.value <= 0.5 - 0.4 + 1e-7  # a lower bound on the largest violation


def test_maximally_entangled_target_is_excluded():
    result = locc_conversion(PSI, figure4_target(1.0, 0.0), (3, 3), k=1, m=2)
    assert result.impossible
    assert 0.26 < result.value <= 2 / 3 - 0.4 + 1e-7


@pytest.mark.parametrize("certify", [False, True])
def test_mixed_target_is_excluded(certify):
    result = locc_conversion(PSI, figure4_target(0.8, math.pi / 4), (3, 3), k=2, certify=certify)
    assert result.impossible and result.certified == certify
    assert result.value == pytest.approx(0.0263, abs=1e-3)
    assert sum(result.weights) == pytest.approx(1.0, abs=1e-6)


def test_coefficient_bound_is_inactive_for_mixed_targets():
    rho = figure4_target(0.5, math.pi / 4)
    bounded = locc_conversion(PSI, rho, (3, 3), k=1, m=2, extract=False).value
    exact = locc_conversion(PSI, rho, (3, 3), k=1, m=2, coefficient_bound=None, extract=False).value
    assert bounded == pytest.approx(exact, abs=1e-6)


# ----------------------------------------------------------------------------- possible


def test_pure_target_within_nielsen_is_possible():
    """E(chi) = (sin^2 0.3, 0) <= (0.4, 0.1): the target itself is the decomposition."""
    rho = figure4_target(0.0, 0.3)
    assert_certifies_conversion(locc_conversion(PSI, rho, (3, 3), k=1, m=2), PSI, rho, (3, 3))


def test_maximally_entangled_source_converts_to_anything():
    rho = figure4_target(0.8, math.pi / 4)
    assert_certifies_conversion(locc_conversion([1 / 3] * 3, rho, (3, 3), k=1, m=2), [1 / 3] * 3, rho, (3, 3))


def test_two_qubits_possible_from_extraction():
    """E_1(psi) = 0.2 >= roof 0.1429; the spectral decomposition (Bell states) has E_1 = 0.5 on average."""
    rho = werner(0.8)
    result = locc_conversion([0.8, 0.2], rho, (2, 2), k=3)
    assert_certifies_conversion(result, [0.8, 0.2], rho, (2, 2))
    roof = (1 - math.sqrt(1 - concurrence(rho) ** 2)) / 2
    assert roof - 1e-9 <= result.averages[0] <= 0.2  # any decomposition with E_1 <= 0.2 is enough


@pytest.mark.parametrize("phases", [False, True])
def test_mixed_target_possible_from_extraction(phases):
    """The spectral decomposition of rho(0.5, 0.2) violates E_2 <= 0.1, the extracted one does not.

    With local phases the relaxation is complex, and the verdict must not change.
    """
    rho = figure4_target(0.5, 0.2)
    if phases:
        U = np.kron(np.diag(np.exp(1j * np.array([0, 0.7, 1.9]))), np.diag(np.exp(1j * np.array([0.3, -1.1, 0.4]))))
        rho = U @ rho @ U.conj().T
    spectral = np.linalg.eigh(rho)[1][:, -2:]
    weights = np.linalg.eigvalsh(rho)[-2:]

    class Spectral:
        probabilities, states = weights, spectral

    assert np.any(vidal_averages(Spectral, (3, 3)) > [0.4, 0.1])
    assert_certifies_conversion(locc_conversion(PSI, rho, (3, 3), k=3), PSI, rho, (3, 3))


def test_without_extraction_the_test_is_inconclusive():
    result = locc_conversion(PSI, figure4_target(0.5, 0.2), (3, 3), k=3, extract=False)
    assert result.verdict == "inconclusive" and result.decomposition is None


@pytest.mark.parametrize("psi", [[0.5, 0.6], [0.2, 0.2, 0.2, 0.2, 0.2], np.ones(4)])
def test_invalid_initial_states(psi):
    with pytest.raises(ValueError):
        locc_conversion(psi, werner(0.8), (2, 2), k=1)
