"""The symmetry-reduced SDP against the unreduced one, against closed forms, and against the values in the paper."""

import numpy as np
import pytest
from reference import brute_force_bound, concurrence, random_state, tiles_upb, werner

from entanglement_bounds import (
    Relaxation,
    SymmetricPolynomial,
    elementary_symmetric,
    linear_entropy,
    polynomial_lower_bound,
)

TOL = 1e-6


# ---------------------------------------------------------------------- against the unreduced SDP
CASES = [
    # (dims, rank, real, k, m)
    ((2, 2), 4, True, 1, 2),
    ((2, 2), 3, True, 1, 3),
    ((2, 2), 3, False, 1, 3),
    ((2, 2), 2, False, 2, 3),
    ((2, 2), 4, False, 2, 2),
    pytest.param((2, 2), 2, True, 3, 3, marks=pytest.mark.slow),  # the unreduced SDP takes minutes
    ((2, 3), 3, False, 1, 2),
    ((3, 2), 2, True, 2, 2),
]


@pytest.mark.parametrize("dims, rank, real, k, m", CASES)
def test_matches_unreduced_sdp(dims, rank, real, k, m):
    rng = np.random.default_rng(hash((dims, rank, real, k, m)) % 2**32)
    rho = random_state(dims[0] * dims[1], rank, rng, real=real)
    P = SymmetricPolynomial({(): 0.3, (2,): -1.0, (1, 1): 2.0}) if m >= 2 else linear_entropy()
    reduced = Relaxation(rho, dims, k, m).minimize(P).value
    full = brute_force_bound(rho, dims, P, k, m)
    assert reduced == pytest.approx(full, abs=TOL)


def test_degree_three_polynomial_matches_unreduced_sdp():
    rng = np.random.default_rng(7)
    rho = random_state(4, 3, rng)
    P = SymmetricPolynomial({(3,): 1.0, (2, 1): -0.5, (1, 1, 1): 0.0, (1, 1): 1.0})
    assert Relaxation(rho, (2, 2), 1, 3).minimize(P).value == pytest.approx(
        brute_force_bound(rho, (2, 2), P, 1, 3), abs=TOL
    )


def test_rank_deficient_marginal():
    """A state on C^3 (x) C^3 that lives on C^2 (x) C^2: the bounds are those of the 2 x 2 state."""
    small = werner(0.7)
    iso = np.kron(np.eye(3)[:, :2], np.eye(3)[:, :2])
    big = iso @ small @ iso.T
    for k, m in [(1, 2), (1, 3), (2, 3)]:
        a = Relaxation(big, (3, 3), k, m)
        assert (a.rank, a.rank_A) == (4, 2)
        assert a.minimize(linear_entropy()).value == pytest.approx(
            Relaxation(small, (2, 2), k, m).minimize(linear_entropy()).value, abs=TOL
        )


# ---------------------------------------------------------------------- closed forms
@pytest.mark.parametrize("p", [0.4, 0.8, 1.0])
def test_two_qubit_linear_entropy_is_exact_at_level_two(p):
    """For two qubits the convex roof of S_L is C^2 / 2 (the tangle is C^2), reached at k = 2."""
    rho = werner(p)
    expected = concurrence(rho) ** 2 / 2
    assert polynomial_lower_bound(rho, (2, 2), linear_entropy(), k=2) == pytest.approx(expected, abs=TOL)


def test_exact_coefficients_are_accepted():
    """Integer and Fraction coefficients (kept as given by SymmetricPolynomial) give the same bound as floats."""
    from fractions import Fraction

    rho = werner(0.8)
    exact = SymmetricPolynomial({(): 1, (2,): -1, (1, 1): Fraction(1)})
    assert polynomial_lower_bound(rho, (2, 2), exact, k=2) == pytest.approx(0.245, abs=TOL)
    assert polynomial_lower_bound(rho, (2, 2), {(): 1, (2,): -1, (1, 1): 1}, k=2) == pytest.approx(0.245, abs=TOL)


def test_product_state_has_zero_roof():
    a, b = np.array([0.6, 0.8]), np.array([1, 1j]) / np.sqrt(2)
    psi = np.kron(a, b)
    rho = 0.5 * np.outer(psi, psi.conj()) + 0.5 * np.kron(np.diag([1, 0]), np.diag([0, 1]))
    assert polynomial_lower_bound(rho, (2, 2), linear_entropy(), k=2) == pytest.approx(0, abs=TOL)


def test_pure_state_bound_equals_value():
    """A pure state has a single decomposition: every level returns P(spec rho_A)."""
    rng = np.random.default_rng(3)
    psi = rng.normal(size=6) + 1j * rng.normal(size=6)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    spectrum = np.linalg.svd(psi.reshape(2, 3), compute_uv=False) ** 2
    P = SymmetricPolynomial({(2,): 1.0, (1, 1): 3.0, (): -0.2})
    assert Relaxation(rho, (2, 3), 1, 2).rank == 1
    for k, m in [(1, 2), (2, 2), (1, 3)]:
        assert Relaxation(rho, (2, 3), k, m).minimize(P).value == pytest.approx(P(spectrum), abs=TOL)


def test_maximize_is_at_least_minimize():
    rho = werner(0.5)
    relaxation = Relaxation(rho, (2, 2), 1, 2)
    low = relaxation.minimize(linear_entropy()).value
    high = relaxation.maximize(linear_entropy()).value
    assert high >= low - TOL
    assert high <= 1 + TOL  # 1 - tr(F X) <= 1 for PPT X


def test_schmidt_number_detection():
    """e_2 = s_(1,1) vanishes on product states: positive on entangled states, zero on separable ones."""
    assert polynomial_lower_bound(werner(0.6), (2, 2), elementary_symmetric(2), k=2) > 1e-3
    assert polynomial_lower_bound(werner(0.2), (2, 2), elementary_symmetric(2), k=2) == pytest.approx(0, abs=TOL)


# ---------------------------------------------------------------------- values in the paper
# Linear entropy of the Tiles UPB state (Fig. 1 and the data behind it), at the levels (k, m).
PAPER_TILES = {(1, 2): 0.034720233, (1, 3): 0.057376176, (2, 2): 0.065191328, (2, 3): 0.065191333, (3, 3): 0.065191338}


@pytest.mark.parametrize("level", list(PAPER_TILES))
def test_tiles_upb_values_from_the_paper(level):
    k, m = level
    assert polynomial_lower_bound(tiles_upb(), (3, 3), linear_entropy(), k, m) == pytest.approx(
        PAPER_TILES[level], abs=1e-7
    )


PAPER_WERNER = {(1, 2): 0.14292857, (1, 3): 0.17523935, (2, 2): 0.245, (2, 3): 0.245, (3, 3): 0.245}


@pytest.mark.parametrize("level", list(PAPER_WERNER))
def test_werner_values_from_the_paper(level):
    k, m = level
    assert polynomial_lower_bound(werner(0.8), (2, 2), linear_entropy(), k, m) == pytest.approx(
        PAPER_WERNER[level], abs=1e-6
    )


# ---------------------------------------------------------------------- structure and options
def test_reduced_sizes_match_the_paper_table():
    """Table I: the reduced side lengths C(k + r - 1, k) r_A^(m - k)."""
    assert Relaxation(werner(0.8), (2, 2), 2, 3).size == 20
    assert Relaxation(werner(0.8), (2, 2), 2, 4).size == 40
    assert Relaxation(tiles_upb(), (3, 3), 2, 3).size == 30
    assert Relaxation(tiles_upb(), (3, 3), 3, 3).size == 20
    assert Relaxation(tiles_upb(), (3, 3), 2, 4).size == 90
    blocks = Relaxation(tiles_upb(), (3, 3), 2, 4).block_sizes
    assert blocks == {(2,): 60, (1, 1): 30}


def test_cut_representatives():
    assert Relaxation(werner(0.8), (2, 2), 2, 4).cuts == [(0, 1), (0, 2), (1, 0), (1, 1)]
    assert Relaxation(werner(0.8), (2, 2), 3, 3).cuts == [(1, 0)]
    assert Relaxation(werner(0.8), (2, 2), 2, 4, ppt=[(2, 1), (1, 2)]).cuts == [(0, 1), (1, 0)]
    assert Relaxation(werner(0.8), (2, 2), 2, 4, ppt=False).cuts == []


def test_fewer_ppt_constraints_give_weaker_bounds():
    rho = tiles_upb()
    full = polynomial_lower_bound(rho, (3, 3), linear_entropy(), 2)
    none = polynomial_lower_bound(rho, (3, 3), linear_entropy(), 2, ppt=False)
    assert none <= full + TOL


def test_input_validation():
    with pytest.raises(ValueError, match="shape"):
        Relaxation(np.eye(3) / 3, (2, 2), 1)
    with pytest.raises(ValueError, match="trace"):
        Relaxation(np.eye(4), (2, 2), 1)
    with pytest.raises(ValueError, match="Hermitian"):
        Relaxation(np.triu(np.ones((4, 4))) / 4, (2, 2), 1)
    with pytest.raises(ValueError, match="m = 1"):
        Relaxation(werner(0.5), (2, 2), 2, 1)
    with pytest.raises(ValueError, match="degree 3"):
        Relaxation(werner(0.5), (2, 2), 2).expectation(SymmetricPolynomial.schur((3,)))
    with pytest.raises(ValueError, match="proper cut"):
        Relaxation(werner(0.5), (2, 2), 2, 3, ppt=[(0, 0)])
