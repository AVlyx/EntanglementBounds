r"""Decompositions of $\rho$ extracted from a solved relaxation (Sec. VII and Appendix H of the paper).

When the relaxation is tight, the full copies of its optimal variable are
$\Omega_k = \sum_i p_i\, |\psi_i\rangle\langle\psi_i|^{\otimes k}$, and for $k \ge 3$ this
decomposition is unique when the $|\psi_i\rangle\langle\psi_i|$ are linearly independent
(Kruskal). `extract_decomposition` recovers it:

1. $\Omega_k$ is written in an orthonormal basis $\{G_\mu\}$ of Hermitian operators on
   $\mathrm{supp}\,\rho$, giving a real symmetric tensor
   $T_{\mu_1 \dots \mu_k} = \mathrm{tr}((G_{\mu_1} \otimes \dots \otimes G_{\mu_k})\Omega_k)
   \approx \sum_i p_i\, x_i^{\otimes k}$,
   where $x_i$ are the coordinates of $|\psi_i\rangle\langle\psi_i|$;
2. a symmetric CP decomposition of $T$ is found by Jennrich's algorithm (exact without noise)
   and refined by alternating least squares; each $x_i$ is turned back into the top
   eigenvector $|c_i\rangle$ of $\sum_\mu x_{i\mu} G_\mu$;
3. the result decomposes $\sigma = \sum_i p_i |c_i\rangle\langle c_i|$, close to $\rho$. It is
   repaired into an exact decomposition of $\rho$ with
   $|\varphi_i\rangle = \rho^{1/2}\sigma^{-1/2}\sqrt{p_i}\,|c_i\rangle$, which satisfies
   $\sum_i |\varphi_i\rangle\langle\varphi_i| = \rho$ whenever $\sigma$ is invertible on $\mathrm{supp}\,\rho$.

The repaired decomposition is a genuine decomposition of $\rho$ (up to rounding, reported as
``rho_error``), whatever the quality of the fit, so every average over it is an upper bound on
the corresponding convex roof.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

import numpy as np

from .relaxation import Relaxation


@dataclass(frozen=True)
class Decomposition:
    r"""A decomposition $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$."""

    probabilities: np.ndarray
    """The weights $p_i > 0$, summing to 1."""
    states: np.ndarray
    r"""The unit vectors $|\psi_i\rangle$ on $\mathbb{C}^{d_A} \otimes \mathbb{C}^{d_B}$, one per column."""
    rho_error: float
    r"""The trace distance between $\sum_i p_i |\psi_i\rangle\langle\psi_i|$ and $\rho$."""
    fit_error: float = 0.0
    r"""The relative error of the CP fit of $\Omega_k$, before the repair (0 if not extracted from a relaxation)."""

    def spectra(self, dims: tuple[int, int]) -> np.ndarray:
        r"""The entanglement spectra of the states, sorted decreasingly, one row of length $d_A$ per state."""
        dA, dB = dims
        out = np.zeros((self.states.shape[1], dA))
        for i, psi in enumerate(self.states.T):
            s = np.linalg.svd(psi.reshape(dA, dB), compute_uv=False) ** 2
            out[i, : len(s)] = s[:dA]
        return out

    def average(self, function, dims: tuple[int, int]) -> float:
        r"""$\sum_i p_i F(\alpha_i)$ for a function $F$ of the entanglement spectrum."""
        return float(sum(p * function(a) for p, a in zip(self.probabilities, self.spectra(dims))))


def extract_decomposition(
    relaxation: Relaxation, *, rank_tol: float = 1e-6, restarts: int = 5, seed: int = 0
) -> Decomposition | None:
    r"""Extract a decomposition of $\rho$ from the current value of a solved `Relaxation`.

    Args:
        relaxation: a `Relaxation` with $k \ge 3$ whose variables hold a solution (after
            `Relaxation.minimize` or any cvxpy solve that includes its constraints).
        rank_tol: eigenvalues of $\Omega_k$ below ``rank_tol`` (it has unit trace) are treated as
            zero; the number of terms is the rank of $\Omega_k$.
        restarts: the number of random starts of Jennrich's algorithm; the best fit is kept.
        seed: seed of the random starts.

    Returns:
        The repaired `Decomposition`, or ``None`` when $\Omega_k$ has more than $r^2$ terms
        ($r = \mathrm{rank}\,\rho$), beyond the reach of the method.

    Examples:
        >>> import numpy as np
        >>> from entanglement_bounds import Relaxation, linear_entropy
        >>> rho = np.diag([0.5, 0, 0, 0.5])                   # (|00><00| + |11><11|) / 2
        >>> R = Relaxation(rho, (2, 2), k=3)
        >>> R.minimize(linear_entropy()).value < 1e-8
        True
        >>> decomposition = extract_decomposition(R)
        >>> np.round(decomposition.probabilities, 6), decomposition.rho_error < 1e-8
        (array([0.5, 0.5]), True)
    """
    if relaxation.k < 3:
        raise ValueError(f"extracting a decomposition needs k >= 3, but k = {relaxation.k}.")
    if any(Y.value is None for Y in relaxation.variables):
        raise ValueError("the relaxation has not been solved.")
    return decompose_tensor_power(
        full_copies(relaxation), relaxation.k, relaxation._rho_r, relaxation._support, rank_tol, restarts, seed
    )


def full_copies(relaxation: Relaxation) -> np.ndarray:
    r"""$\Omega_k$ on $(\mathbb{C}^r)^{\otimes k}$ at the current value of the relaxation (extra copies traced out)."""
    omega = _omega_sym(relaxation)
    Vk = relaxation._Vk  # S x r^k, its rows an orthonormal basis of Sym^k(C^r)
    return np.asarray(Vk.T @ (Vk.T @ omega.T).T)  # Vk^T omega Vk


def _omega_sym(R: Relaxation) -> np.ndarray:
    r"""$\Omega_k$ in the basis of $\mathrm{Sym}^k(\mathbb{C}^r)$: $\sum_\mu f^\mu\, \mathrm{tr}_2 Y_\mu$."""
    S = R._S
    omega = np.zeros((S, S), dtype=complex)
    for mu, Y in zip(R.blocks, R.variables):
        f, w = len(R._schur[mu]), R._schur[mu][0].shape[1]
        omega += f * np.trace(np.asarray(Y.value).reshape(S, w, S, w), axis1=1, axis2=3)
    omega = (omega + omega.conj().T) / 2
    return omega.real if R.is_real else omega


def decompose_tensor_power(
    omega: np.ndarray,
    k: int,
    rho_r: np.ndarray,
    support: np.ndarray | None = None,
    rank_tol: float = 1e-6,
    restarts: int = 5,
    seed: int = 0,
) -> Decomposition | None:
    r"""Decompose $\Omega_k \approx \sum_i p_i (|c_i\rangle\langle c_i|)^{\otimes k}$, then repair it.

    Args:
        omega: $\Omega_k$, an $r^k \times r^k$ positive matrix of unit trace.
        k: the number of copies, at least 3.
        rho_r: $\rho$ on its support, $r \times r$.
        support: the $D \times r$ isometry onto $\mathrm{supp}\,\rho$ (``None`` for the identity).
        rank_tol, restarts, seed: as in `extract_decomposition`.
    """
    r = rho_r.shape[0]
    rng = np.random.default_rng(seed)
    eigenvalues = np.linalg.eigvalsh(omega)
    n_terms = int(np.count_nonzero(eigenvalues > rank_tol * max(1.0, eigenvalues.max())))
    if n_terms > r * r or n_terms == 0:
        return None
    if r == 1:
        weights, C, fit_error = np.ones(1), np.ones((1, 1), dtype=complex), 0.0
    else:
        G = hermitian_basis(r)
        T = _coordinates(omega, G, k)
        X, w, fit_error = _symmetric_cp(T, n_terms, rng, restarts)
        weights, C = _to_states(X, w, G, k)
    return _repair(weights, C, rho_r, support, fit_error)


def hermitian_basis(r: int) -> np.ndarray:
    r"""An orthonormal basis of the $r \times r$ Hermitian matrices (Hilbert–Schmidt), as an ``(r*r, r, r)`` array."""
    out = []
    for i in range(r):
        E = np.zeros((r, r), dtype=complex)
        E[i, i] = 1
        out.append(E)
    for i in range(r):
        for j in range(i + 1, r):
            E = np.zeros((r, r), dtype=complex)
            E[i, j] = E[j, i] = 1 / np.sqrt(2)
            out.append(E)
            E = np.zeros((r, r), dtype=complex)
            E[i, j], E[j, i] = -1j / np.sqrt(2), 1j / np.sqrt(2)
            out.append(E)
    return np.array(out)


def _coordinates(omega: np.ndarray, G: np.ndarray, k: int) -> np.ndarray:
    r"""$T_{\mu_1 \dots \mu_k} = \mathrm{tr}((G_{\mu_1} \otimes \dots \otimes G_{\mu_k})\,\Omega)$, a real tensor."""
    r = G.shape[1]
    X = np.asarray(omega).reshape([r] * (2 * k))  # axes a_1..a_k, b_1..b_k
    for left in range(k, 0, -1):
        # Contract the leading pair (a_t, b_t) with G[mu, b, a], appending mu as the last axis.
        X = np.tensordot(X, G, axes=([0, left], [2, 1]))
    return X.real


def _jennrich(T: np.ndarray, n_terms: int, rng: np.random.Generator) -> np.ndarray:
    r"""Starting factors $X$ ($n \times$ ``n_terms``) for $T = \sum_i w_i x_i^{\otimes k}$, exact without noise."""
    n = T.shape[0]
    Q = np.linalg.svd(T.reshape(n, -1), full_matrices=False)[0][:, :n_terms]
    a, b = rng.normal(size=n), rng.normal(size=n)
    Ta, Tb = T, T
    for _ in range(T.ndim - 2):
        Ta, Tb = Ta @ a, Tb @ b
    Ta, Tb = Q.T @ Ta @ Q, Q.T @ Tb @ Q
    # T_a = Y D_a Y^T and T_b = Y D_b Y^T in the range Q, so the columns of Y = Q^T X are the
    # eigenvectors of T_a T_b^{-1}. Noise can turn two real eigenvalues into a complex pair, whose
    # eigenvectors w, conj(w) are replaced by Re w, Im w (the same plane).
    vals, Z = np.linalg.eig(Ta @ np.linalg.pinv(Tb))
    return Q @ np.where(vals.imag >= 0, Z.real, Z.imag)


def _symmetric_cp(T: np.ndarray, n_terms: int, rng: np.random.Generator, restarts: int, iterations: int = 300):
    """Unit factors X, weights w and relative error of T ~ sum_i w_i X[:, i]^{ot k}, best of ``restarts``."""
    k = T.ndim
    norm_T = np.linalg.norm(T)
    best = None
    for _ in range(restarts):
        X = _jennrich(T, n_terms, rng)
        X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)
        error = np.inf
        for _ in range(iterations):
            w, error_new = _weights(T, X, norm_T)
            # Symmetric ALS step: the least-squares update of one factor with the others fixed at X.
            M = np.stack([_contract(T, x, k - 1) for x in X.T], axis=1)  # (n, n_terms)
            gram = (X.T @ X) ** (k - 1)
            Xn = np.linalg.lstsq(gram, M.T, rcond=None)[0].T
            Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=0), 1e-300)
            # Keep the orientation of the columns (the sign is carried by the weights).
            Xn = Xn * np.sign(np.sum(Xn * X, axis=0) + 1e-300)
            if error_new > error - 1e-14:
                break
            X, error = Xn, error_new
        w, _ = _weights(T, X, norm_T)
        error = _residual(T, X, w) / norm_T
        if best is None or error < best[2]:
            best = (X, w, error)
    return best


def _residual(T: np.ndarray, X: np.ndarray, w: np.ndarray) -> float:
    """||T - sum_i w_i x_i^{ot k}||, computed directly (the expanded form loses half the digits)."""
    R = T.copy()
    for weight, x in zip(w, X.T):
        R -= weight * reduce(np.multiply.outer, [x] * T.ndim)
    return float(np.linalg.norm(R))


def _contract(T: np.ndarray, x: np.ndarray, times: int) -> np.ndarray:
    for _ in range(times):
        T = T @ x
    return T


def _weights(T: np.ndarray, X: np.ndarray, norm_T: float) -> tuple[np.ndarray, float]:
    """Least-squares weights for fixed factors, and the relative error of the fit."""
    k = T.ndim
    b = np.array([float(_contract(T, x, k)) for x in X.T])
    gram = (X.T @ X) ** k
    w = np.linalg.lstsq(gram, b, rcond=None)[0]
    residual2 = norm_T**2 - 2 * w @ b + w @ gram @ w
    return w, float(np.sqrt(max(residual2, 0.0)) / norm_T)


def _to_states(X: np.ndarray, w: np.ndarray, G: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Weights $p_i$ and unit vectors $c_i$ (columns) from the factors in the Hermitian basis."""
    p, C = [], []
    for weight, x in zip(w, X.T):
        U = np.tensordot(x, G, axes=1)
        trace = np.trace(U).real
        if abs(trace) < 1e-12:
            continue
        vals, vecs = np.linalg.eigh(U / trace)
        p.append(weight * trace**k)
        C.append(vecs[:, -1])
    p = np.clip(np.array(p), 0.0, None)
    return p, (np.array(C).T if C else np.zeros((G.shape[1], 0)))


def _repair(p, C, rho_r, support, fit_error) -> Decomposition | None:
    r"""$|\varphi_i\rangle = \rho^{1/2}\sigma^{-1/2}\sqrt{p_i}|c_i\rangle$, an exact decomposition of $\rho$."""
    keep = p > 1e-12
    p, C = p[keep], C[:, keep]
    if len(p) == 0:
        return None
    sigma = (C * p) @ C.conj().T
    s_vals, s_vecs = np.linalg.eigh((sigma + sigma.conj().T) / 2)
    if s_vals.min() <= 1e-10 * s_vals.max():
        return None  # sigma is singular on supp(rho): rho^{1/2} sigma^{-1/2} cannot reproduce rho
    r_vals, r_vecs = np.linalg.eigh(rho_r)
    sqrt_rho = (r_vecs * np.sqrt(np.clip(r_vals, 0, None))) @ r_vecs.conj().T
    inv_sqrt_sigma = (s_vecs / np.sqrt(s_vals)) @ s_vecs.conj().T
    Phi = sqrt_rho @ inv_sqrt_sigma @ (C * np.sqrt(p))
    q = np.sum(np.abs(Phi) ** 2, axis=0)
    keep = q > 1e-14
    Phi, q = Phi[:, keep], q[keep]
    states = Phi / np.sqrt(q)
    error = 0.5 * np.abs(np.linalg.eigvalsh((states * q) @ states.conj().T - rho_r)).sum()
    if support is not None:
        states = support @ states
    return Decomposition(q / q.sum(), states, float(error), float(fit_error))
