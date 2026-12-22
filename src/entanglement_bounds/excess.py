r"""The largest excess $\epsilon = \max_\alpha \big(P(\alpha) - F(\alpha)\big)$ of a polynomial over a function.

The non-polynomial bounds impose $P \le F$ only on finitely many spectra, so the polynomial
returned by the SDP may exceed $F$ between them. Since $P - \epsilon \le F$ everywhere, the
bound $\widehat P(\rho) - \epsilon$ is a valid lower bound on $\widehat F(\rho)$, and $\epsilon$
needs to be computed only once, for the returned polynomial. `largest_excess` computes it in
two ways.

**Search.** Random spectra, on every face of the simplex, followed by a local search from the
best of them. This finds where $P - F$ is largest and gives $\epsilon \ge$ ``value``, but no
guarantee that nothing larger was missed. When the gradient of $F$ is known (the attribute
``gradient`` of the functions of this package, or the argument ``gradient``), the local search is
a gradient method (SLSQP) over the sorted spectra of the face, which is about ten times faster
than the derivative-free Nelder–Mead used otherwise, and more reliable for long spectra. On the
sorted spectra Vidal's monotones are linear, so their kinks do not get in the way.

**Certificate.** For a function $F$ that is concave on the simplex of spectra (the entropy, the
Rényi entropies with $q \le 1$, Vidal's monotones), a branch and bound proves
$\epsilon \le$ ``bound``. Both functions are symmetric, so it works on the sorted spectra
$\alpha_1 \ge \dots \ge \alpha_d \ge 0$, a simplex with vertices
$v_j = (1/j, \dots, 1/j, 0, \dots, 0)$. On a sub-simplex with vertices $w_0, \dots, w_{d-1}$ and
barycentric coordinates $b$,

* $P$ is a polynomial of degree $n$ in $b$, written in the Bernstein basis
  $P = \sum_{|\beta| = n} B_\beta \binom{n}{\beta} b^\beta$, so $P \le \max_\beta B_\beta$;
* $F \ge \sum_i b_i F(w_i)$, since $F$ is concave, and this linear function has Bernstein
  coefficients $\sum_i \beta_i F(w_i) / n$.

Hence $\max (P - F) \le \max_\beta \big(B_\beta - \sum_i \beta_i F(w_i)/n\big)$ on the sub-simplex.
The sub-simplex with the largest bound is split at the midpoint of its longest edge (the
Bernstein coefficients of the halves follow exactly from de Casteljau's algorithm), until every
bound is within ``atol`` of the largest value of $P - F$ found. Both errors shrink with the size
of the sub-simplices, so the bound converges to $\epsilon$.

The certificate holds up to floating-point rounding, for which an estimate is added.
"""

from __future__ import annotations

import heapq
import itertools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize
from schur_weyl import SymmetricPolynomial

from .polynomials import as_real_polynomial


@dataclass(frozen=True)
class Excess:
    r"""The outcome of `largest_excess`."""

    value: float
    r"""The largest $P(\alpha) - F(\alpha)$ found, so $\epsilon \ge$ ``value``."""
    spectrum: np.ndarray
    r"""The sorted spectrum $\alpha$ where ``value`` is reached."""
    bound: float | None = None
    r"""A certified upper bound, $\epsilon \le$ ``bound`` (``None`` unless ``certify=True``)."""
    cells: int = 0
    """The number of sub-simplices examined by the certificate."""
    converged: bool = True
    """Whether the certificate reached ``bound - value <= atol`` within ``max_cells``."""
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False)
    r"""The best spectra of the search, one per row, followed by $P - F$ there (the last column)."""


def largest_excess(
    polynomial: SymmetricPolynomial | dict,
    function: Callable[[np.ndarray], float],
    d: int,
    *,
    certify: bool = False,
    atol: float = 1e-6,
    max_cells: int = 200_000,
    samples: int = 20000,
    seed: int = 0,
    gradient: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Excess:
    r"""The largest excess $\epsilon = \max_\alpha \big(P(\alpha) - F(\alpha)\big)$ over spectra of length $d$.

    Args:
        polynomial: the symmetric polynomial $P$, for instance the ``polynomial`` of a `SpectralBound`.
        function: $F$, a symmetric function of a spectrum (a 1-d array of length $d$,
            non-negative, summing to 1), such as `entanglement_entropy` or `vidal_monotone(j)`.
        d: the number of entries of the spectra, $r_A = \mathrm{rank}\,\rho_A$ (or $d_A$).
        certify: also prove an upper bound on $\epsilon$ (see the module description). This
            needs $F$ to be **concave** on the simplex; it is not checked.
        atol: the certificate stops when its bound is within ``atol`` of the value found.
        max_cells: the largest number of sub-simplices the certificate examines. When it is
            reached the bound is still valid, only looser (``converged`` is then ``False``).
        samples: the number of random spectra in the search.
        seed: seed of the search.
        gradient: $\nabla F$, as a function of the spectrum returning an array of length $d$, for
            the local search; defaults to the attribute ``gradient`` of ``function``, which the
            functions of this package have. Without it, the local search is derivative-free.

    Returns:
        An `Excess`: ``value`` and ``spectrum`` from the search, and ``bound`` if certified.

    Examples:
        $4.4\,\alpha_1\alpha_2$ exceeds the binary entropy most at $\alpha = (1/2, 1/2)$, by $0.1$:

        >>> from entanglement_bounds import SymmetricPolynomial, entanglement_entropy
        >>> P = SymmetricPolynomial.from_monomials({(1, 1): 4.4})
        >>> result = largest_excess(P, entanglement_entropy, 2, certify=True)
        >>> round(result.value, 9), result.spectrum
        (0.1, array([0.5, 0.5]))
        >>> 0.1 <= result.bound <= 0.1 + 1e-6
        True
    """
    P = as_real_polynomial(polynomial)
    d = int(d)
    if d < 1:
        raise ValueError("d must be at least 1.")
    F = vectorized(function)
    gradient = gradient if gradient is not None else getattr(function, "gradient", None)
    rng = np.random.default_rng(seed)
    found = search(P, F, d, rng, samples, np.zeros((0, d)), gradient=gradient)
    best = int(np.argmax(found[:, -1]))
    value, spectrum = float(found[best, -1]), found[best, :-1]
    if not certify:
        return Excess(value, spectrum, points=found)
    bound, cells, converged, value, spectrum = certified_excess(P, F, d, value, spectrum, atol, max_cells)
    if not converged:
        warnings.warn(
            f"the certificate stopped after {cells} cells with a gap of {bound - value:.2e} > atol.",
            RuntimeWarning,
            stacklevel=2,
        )
    return Excess(value, spectrum, bound, cells, converged, found)


def vectorized(function: Callable[[np.ndarray], float]) -> Callable[[np.ndarray], np.ndarray]:
    """F evaluated at the rows of an array."""

    def F(points: np.ndarray) -> np.ndarray:
        return np.array([float(function(x)) for x in np.atleast_2d(points)])

    return F


# ---------------------------------------------------------------------- search
def search(P, F, d, rng, samples, known, keep=None, gradient=None) -> np.ndarray:
    r"""Spectra where $P - F$ is largest, refined by local search, as rows ``[alpha..., P(alpha) - F(alpha)]``.

    Candidates are random spectra (uniform, and on every face of the simplex, since excesses of
    non-smooth $F$ like the entropy sit near the boundary) together with the ``known`` points.
    ``gradient`` is $\nabla F$ at one spectrum, or ``None`` for a derivative-free local search.
    The best ``keep`` candidates are refined: 30 with a gradient, 10 without. Gradient steps are
    cheap: in 8 dimensions, 30 of them take a third of the time of 10 derivative-free refinements,
    and they find the maximum in cases where 10 starts sometimes miss it.
    """
    if keep is None:
        keep = 30 if gradient is not None else 10
    candidates = [known]
    for support in range(1, d + 1):
        x = np.zeros((samples // d + 1, d))
        x[:, :support] = rng.dirichlet(np.ones(support), size=len(x))
        candidates.append(x)
    X = -np.sort(-np.vstack(candidates), axis=1)
    excess = P.values(X) - F(X)
    best = np.argsort(excess)[::-1][:keep]
    out = []
    for t in best:
        x, value = _refine(P, F, X[t], excess[t], gradient)
        out.append(np.concatenate([x, [value]]))
    out = np.array(out)
    # Drop near-duplicates.
    _, unique = np.unique(np.round(out[:, :-1], 9), axis=0, return_index=True)
    return out[np.sort(unique)]


def _refine(P, F, x0, value0, gradient=None):
    """Local maximization of P - F from the sorted x0, over the face of the simplex that contains x0."""
    s = int(np.count_nonzero(x0 > 0))
    if s <= 1:
        return x0, value0
    d = len(x0)

    def embed(z):
        x = np.zeros(d)
        x[:s] = z
        return x

    def objective(z):
        x = embed(z)
        return -(P.values(x[None])[0] - F(x[None])[0])

    if gradient is not None:
        x, value = _refine_gradient(P, gradient, objective, embed, x0[:s])
    else:
        x, value = _refine_simplex(objective, embed, x0[:s])
    if value > value0:
        return x, value
    return x0, value0


def _refine_gradient(P, gradient, objective, embed, z0, h=1e-6):
    r"""SLSQP over the sorted face $z_1 \ge \dots \ge z_s \ge 0$, $\sum_i z_i = 1$, with exact $\nabla F$.

    $\nabla P$ comes from central differences, which are exact up to $O(h^2)$ for a polynomial.
    """
    s = len(z0)
    shifts = h * np.eye(s)

    def jacobian(z):
        x = embed(z)
        up = np.repeat(x[None, :], s, axis=0)
        down = up.copy()
        up[:, :s] += shifts
        down[:, :s] -= shifts
        dP = (P.values(up) - P.values(down)) / (2 * h)
        dF = np.asarray(gradient(x), dtype=float)[:s]
        return -(dP - dF)

    order = np.eye(s)[:-1] - np.eye(s, k=1)[:-1]  # z_i - z_{i+1} >= 0
    constraints = [
        {"type": "eq", "fun": lambda z: z.sum() - 1.0, "jac": lambda z: np.ones_like(z)},
        {"type": "ineq", "fun": lambda z: order @ z, "jac": lambda z: order},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SLSQP may step outside the domain of F for a moment
        try:
            res = scipy.optimize.minimize(
                objective, z0, jac=jacobian, method="SLSQP", bounds=[(0.0, 1.0)] * s,
                constraints=constraints, options={"ftol": 1e-15, "maxiter": 200},
            )  # fmt: skip
        except (ValueError, np.linalg.LinAlgError):
            return embed(z0), -np.inf
    z = np.clip(res.x, 0.0, None)
    z = -np.sort(-z / z.sum())
    value = -objective(z)
    return (embed(z), float(value)) if np.isfinite(value) else (embed(z0), -np.inf)


def _refine_simplex(objective, embed, z0):
    """Nelder-Mead over the face, parametrized by |z| / sum |z| and sorted."""

    def to_face(z):
        w = np.abs(z)
        return -np.sort(-w / w.sum())

    res = scipy.optimize.minimize(
        lambda z: objective(to_face(z)),
        z0,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 400},
    )
    z = to_face(res.x)
    return embed(z), float(-objective(z))


# ---------------------------------------------------------------------- certificate
def certified_excess(P, F, d, value, spectrum, atol, max_cells):
    r"""Branch and bound over the sorted simplex; returns (bound, cells, converged, value, spectrum).

    Each cell is a simplex with vertices $W$ (one per row), $F$ at the vertices, and the Bernstein
    coefficients of $P$ on it. ``value`` and ``spectrum`` are improved by the vertices met.
    """
    roots = np.tril(np.ones((d, d))) / np.arange(1, d + 1)[:, None]  # v_j = (1/j, ..., 1/j, 0, ...)
    if d == 1:
        excess = float(P.values(roots)[0] - F(roots)[0])
        return excess, 1, True, excess, roots[0]
    basis = _Bernstein(d, max(P.degree, 1))
    coefficients = basis.coefficients(P, roots)
    rounding = basis.rounding * (1.0 + float(np.abs(coefficients).max()))

    F_roots = F(roots)
    corners = coefficients[basis.corners] - F_roots
    if corners.max() > value:
        value, spectrum = float(corners.max()), roots[int(np.argmax(corners))]

    counter = itertools.count()
    heap = [(-basis.bound(coefficients, F_roots), next(counter), roots, F_roots, coefficients)]
    cells = 1
    while True:
        top = -heap[0][0] + rounding
        if top <= value + atol or cells >= max_cells:
            break
        _, _, W, F_W, B = heapq.heappop(heap)
        lengths = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
        i, j = np.unravel_index(int(np.argmax(lengths)), lengths.shape)
        midpoint = (W[i] + W[j]) / 2
        F_mid = float(F(midpoint[None, :])[0])
        for keep, replace in ((i, j), (j, i)):  # the half that keeps vertex `keep`
            W_child = W.copy()
            W_child[replace] = midpoint
            F_child = F_W.copy()
            F_child[replace] = F_mid
            B_child = basis.subdivide(B, keep, replace)
            heapq.heappush(heap, (-basis.bound(B_child, F_child), next(counter), W_child, F_child, B_child))
            cells += 1
        excess = float(B_child[basis.corners[replace]] - F_mid)  # the corner at the midpoint is P(midpoint)
        if excess > value:
            value, spectrum = excess, midpoint
    bound = max(value, -heap[0][0] + rounding)
    return bound, cells, bound <= value + atol, value, -np.sort(-spectrum)


class _Bernstein:
    r"""Bernstein bases of degree $n$ on simplices with $d$ vertices."""

    def __init__(self, d: int, n: int):
        self.d, self.n = d, n
        self.indices = np.array([b for b in itertools.product(range(n + 1), repeat=d) if sum(b) == n])
        self.position = {tuple(b): t for t, b in enumerate(self.indices)}
        self.corners = np.array([self.position[tuple(n * row)] for row in np.eye(d, dtype=int)])
        self.chord = self.indices / n  # Bernstein coefficients of b_i
        multinomial = math.factorial(n) / np.prod([[math.factorial(x) for x in b] for b in self.indices], axis=1)
        X = self.indices / n
        M = multinomial[None, :] * np.prod(X[:, None, :] ** self.indices[None, :, :], axis=2)
        self.interpolation = np.linalg.inv(M)
        # P is evaluated to about 1e-14 (relative); interpolation amplifies it by at most ||M^-1||.
        self.rounding = 1e-14 * float(np.abs(self.interpolation).sum(axis=1).max())
        self._subdivisions: dict[tuple[int, int], np.ndarray] = {}

    def coefficients(self, P: SymmetricPolynomial, W: np.ndarray) -> np.ndarray:
        """The Bernstein coefficients of P on the simplex with vertices W, by interpolation."""
        return self.interpolation @ P.values(self.chord @ W)

    def bound(self, B: np.ndarray, F_W: np.ndarray) -> float:
        """Upper bound on P - F over the simplex, with F at least its chord."""
        return float(np.max(B - self.chord @ F_W))

    def subdivide(self, B: np.ndarray, i: int, j: int) -> np.ndarray:
        r"""Coefficients on the half where vertex $j$ moves to the midpoint of edge $(i, j)$.

        By de Casteljau, $B'_\beta = \sum_{t \le \beta_j} \binom{\beta_j}{t} 2^{-\beta_j} B_{\beta + t e_i - t e_j}$:
        convex combinations, so the subdivision is exact up to rounding.
        """
        S = self._subdivisions.get((i, j))
        if S is None:
            S = np.zeros((len(self.indices), len(self.indices)))
            for row, beta in enumerate(self.indices):
                bj = beta[j]
                for t in range(bj + 1):
                    source = beta.copy()
                    source[i] += t
                    source[j] -= t
                    S[row, self.position[tuple(source)]] = math.comb(bj, t) / 2**bj
            self._subdivisions[(i, j)] = S
        return S @ B
