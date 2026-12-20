"""Extraction of decompositions from tensor powers and from solved relaxations."""

from functools import reduce

import numpy as np
import pytest

from entanglement_bounds import Relaxation, extract_decomposition, linear_entropy
from entanglement_bounds.decompositions import decompose_tensor_power, hermitian_basis


def random_decomposition(r, n, rng):
    C = rng.normal(size=(r, n)) + 1j * rng.normal(size=(r, n))
    return rng.dirichlet(np.ones(n)), C / np.linalg.norm(C, axis=0)


def tensor_power(p, C, k):
    return sum(w * reduce(np.kron, [np.outer(c, c.conj())] * k) for w, c in zip(p, C.T))


@pytest.mark.parametrize("r", [1, 2, 3])
def test_hermitian_basis_is_orthonormal(r):
    G = hermitian_basis(r)
    assert G.shape == (r * r, r, r)
    assert np.allclose(G, np.conj(np.transpose(G, (0, 2, 1))))
    assert np.allclose(np.einsum("aij,bji->ab", G, G), np.eye(r * r))


@pytest.mark.parametrize("r, n, k", [(2, 3, 3), (3, 6, 3), (3, 9, 3), (2, 4, 4)])
def test_noiseless_tensor_powers_are_recovered(r, n, k):
    """Up to r^2 linearly independent terms come back exactly (Kruskal, Jennrich)."""
    p, C = random_decomposition(r, n, np.random.default_rng(r * n * k))
    rho = (C * p) @ C.conj().T
    d = decompose_tensor_power(tensor_power(p, C, k), k, rho)
    assert d.rho_error < 1e-10 and d.fit_error < 1e-8
    match = np.argmax(np.abs(C.conj().T @ d.states) ** 2, axis=1)
    assert np.allclose(np.abs(np.sum(C.conj() * d.states[:, match], axis=0)) ** 2, 1, atol=1e-8)
    assert np.allclose(d.probabilities[match], p, atol=1e-8)


def test_noisy_fit_is_repaired_into_an_exact_decomposition():
    rng = np.random.default_rng(5)
    p, C = random_decomposition(3, 5, rng)
    rho = (C * p) @ C.conj().T
    omega = tensor_power(p, C, 3)
    noise = rng.normal(size=omega.shape) * 1e-8
    d = decompose_tensor_power(omega + (noise + noise.T) / 2, 3, rho)
    assert 0 < d.fit_error < 1e-4
    assert d.rho_error < 1e-12  # the repair is exact whatever the fit
    assert np.allclose((d.states * d.probabilities) @ d.states.conj().T, rho, atol=1e-12)


def test_more_terms_than_identifiable_still_gives_a_valid_decomposition():
    """6 terms on C^2 cannot be identified (Sym^3(C^2) has dimension 4), but the repair still yields one of rho."""
    p, C = random_decomposition(2, 6, np.random.default_rng(0))
    rho = (C * p) @ C.conj().T
    d = decompose_tensor_power(tensor_power(p, C, 3), 3, rho)
    assert d.fit_error > 1e-6
    assert d.rho_error < 1e-12


def test_extraction_from_a_relaxation_maps_back_to_the_full_space():
    """A rank-deficient separable state: the decomposition lives in C^2 (x) C^2, not on the support."""
    rho = np.zeros((4, 4))
    rho[0, 0] = rho[3, 3] = 0.5
    R = Relaxation(rho, (2, 2), k=3)
    assert R.minimize(linear_entropy()).value == pytest.approx(0, abs=1e-7)
    d = extract_decomposition(R)
    assert d.states.shape[0] == 4
    assert np.allclose((d.states * d.probabilities) @ d.states.conj().T, rho, atol=1e-8)
    assert d.average(lambda a: 1 - np.sum(a**2), (2, 2)) == pytest.approx(0, abs=1e-6)


def test_extraction_needs_three_copies_and_a_solution():
    rho = np.eye(4) / 4
    with pytest.raises(ValueError, match="k >= 3"):
        extract_decomposition(Relaxation(rho, (2, 2), k=2))
    with pytest.raises(ValueError, match="not been solved"):
        extract_decomposition(Relaxation(rho, (2, 2), k=3))
