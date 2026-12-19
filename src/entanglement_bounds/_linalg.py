r"""Linear algebra behind the symmetry reductions.

Conventions used throughout the package:

* Tensor products are row-major: the basis vector $|i_1 \dots i_n\rangle$ of a register
  list with dimensions ``dims`` has flat index $\sum_t i_t \prod_{u > t} \mathrm{dims}_u$.
* Operators are vectorized row-major: entry $(a, b)$ of an $n \times n$ matrix sits at
  ``a * n + b``, as ``X.reshape(-1)`` does, and as cvxpy's ``vec(X, order="C")`` does.
* A *map* is a scipy sparse matrix acting on such vectorized operators. For instance
  $Y \mapsto J Y J^\dagger$ is ``kron(J, J.conj())``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
import scipy.linalg
import scipy.sparse as sp

ZERO_TOL = 1e-12
"""Entries of the assembled maps below this magnitude are dropped (real and imaginary parts separately)."""


def prune(M: sp.spmatrix) -> sp.csr_matrix:
    """``M`` as CSR with the real and imaginary parts below `ZERO_TOL` set to zero and removed."""
    M = sp.csr_matrix(M)
    data = M.data
    if np.iscomplexobj(data):
        data = np.where(np.abs(data.real) < ZERO_TOL, 0, data.real) + 1j * np.where(
            np.abs(data.imag) < ZERO_TOL, 0, data.imag
        )
        if not np.any(data.imag):
            data = data.real
    else:
        data = np.where(np.abs(data) < ZERO_TOL, 0, data)
    M = sp.csr_matrix((data, M.indices, M.indptr), shape=M.shape)
    M.eliminate_zeros()
    return M


def digits(n: int, base: int) -> np.ndarray:
    """Array of shape ``(base**n, n)`` whose row ``i`` holds the base-``base`` digits of ``i``."""
    if n == 0:
        return np.zeros((1, 0), dtype=np.int64)
    return np.indices((base,) * n).reshape(n, -1).T.astype(np.int64)


def encode(rows: np.ndarray, base: int) -> np.ndarray:
    """Flat row-major index of each row of ``rows`` (first column most significant)."""
    codes = np.zeros(rows.shape[0], dtype=np.int64)
    for t in range(rows.shape[1]):
        codes = codes * base + rows[:, t]
    return codes


def symmetric_isometry(k: int, d: int) -> sp.csr_matrix:
    r"""The isometry $V_k: (\mathbb{C}^d)^{\otimes k} \to \mathrm{Sym}^k(\mathbb{C}^d)$.

    The basis of the symmetric subspace is labelled by the sorted tuples
    $i_1 \le \dots \le i_k$ in lexicographic order (occupation basis), and
    $V_k^\dagger |\nu\rangle$ is the normalized sum of the basis vectors in the
    orbit of $\nu$. $V_k$ is real, $V_k V_k^T = 1$ and $V_k^T V_k$ is the projector
    onto the symmetric subspace.

    Returns:
        A sparse matrix of shape ``(comb(k + d - 1, k), d**k)``.
    """
    n_full = d**k
    if k == 0:
        return sp.csr_matrix(np.ones((1, 1)))
    tuples = np.array(list(itertools.combinations_with_replacement(range(d), k)), dtype=np.int64)
    full = digits(k, d)
    index = np.searchsorted(encode(tuples, d), encode(np.sort(full, axis=1), d))
    orbit = np.bincount(index, minlength=len(tuples))
    values = 1.0 / np.sqrt(orbit[index])
    return sp.csr_matrix((values, (index, np.arange(n_full))), shape=(len(tuples), n_full))


def split_isometry(k: int, d: int, l: int) -> sp.csr_matrix:
    r"""The isometry $W_l = (V_l \otimes V_{k-l}) V_k^\dagger$.

    It maps $\mathrm{Sym}^k$ into $\mathrm{Sym}^l \otimes \mathrm{Sym}^{k-l}$.
    """
    W = sp.kron(symmetric_isometry(l, d), symmetric_isometry(k - l, d), format="csr")
    return prune(W @ symmetric_isometry(k, d).T)


def hermitian_part_rows(n: int, real: bool) -> tuple[np.ndarray, np.ndarray]:
    """Row indices into ``vec(X)`` (``X`` Hermitian ``n x n``) whose real, resp. imaginary,
    parts determine ``X``: the upper triangle, and its strict part if ``X`` is complex."""
    i, j = np.triu_indices(n)
    rows = i * n + j
    if real:
        return rows, rows[:0]
    return rows, rows[i < j]


def hermitian_basis(n: int, real: bool) -> sp.csr_matrix:
    r"""A real parametrization of the Hermitian (or real symmetric) $n \times n$ matrices.

    Returns ``M`` with ``vec(X) = M @ x`` for real vectors ``x``: one column per diagonal
    entry, and per pair $i < j$ one column for the real part and, unless ``real``, one for
    the imaginary part of $X_{ij}$.
    """
    i, j = np.triu_indices(n)
    diag = i == j
    rows = [i * n + j, (j * n + i)[~diag]]
    cols = [np.arange(len(i)), np.flatnonzero(~diag)]
    vals = [np.ones(len(i)), np.ones(np.count_nonzero(~diag))]
    n_params = len(i)
    if not real:
        off = np.flatnonzero(~diag)
        im_cols = n_params + np.arange(len(off))
        rows += [i[off] * n + j[off], j[off] * n + i[off]]
        cols += [im_cols, im_cols]
        vals += [np.full(len(off), 1j), np.full(len(off), -1j)]
        n_params += len(off)
    data = np.concatenate(vals).astype(float if real else complex)
    return sp.csr_matrix((data, (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n_params))


def trace_second_map(S: int, w: int) -> sp.csr_matrix:
    r"""The partial trace $Y \mapsto \mathrm{tr}_2 Y$ on $\mathbb{C}^S \otimes \mathbb{C}^w$, as a map."""
    s, t, u = np.meshgrid(np.arange(S), np.arange(S), np.arange(w), indexing="ij")
    rows = (s * S + t).reshape(-1)
    cols = ((s * w + u) * (S * w) + (t * w + u)).reshape(-1)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(S * S, (S * w) ** 2))


def independent_rows(first: sp.spmatrix, rest: sp.spmatrix, tol: float = 1e-9) -> np.ndarray:
    """Mask of a maximal subset of the rows of ``rest`` that are linearly independent of each other
    and of the rows of ``first`` (which must be linearly independent themselves).

    Uses a pivoted QR of the Gram matrix of ``rest`` after projecting out the span of ``first``,
    with the rows of ``rest`` normalized; rows whose residual norm squared falls below ``tol``
    times the largest are dropped.
    """
    rest = sp.csr_matrix(rest)
    keep = np.zeros(rest.shape[0], dtype=bool)
    norms = np.sqrt(np.asarray(rest.multiply(rest).sum(axis=1)).reshape(-1))
    nonzero = np.flatnonzero(norms > 1e-12)
    if len(nonzero) == 0:
        return keep
    R = sp.diags(1 / norms[nonzero]) @ rest[nonzero]
    F = sp.csr_matrix(first)
    gram = (R @ R.T).toarray()
    if F.shape[0]:
        RF = (R @ F.T).toarray()
        gram -= RF @ np.linalg.solve((F @ F.T).toarray(), RF.T)
    _, Rq, piv = scipy.linalg.qr(gram, mode="economic", pivoting=True)
    diag = np.abs(np.diag(Rq))
    rank = int(np.sum(diag > tol * max(diag[0], 1.0)))
    keep[nonzero[np.sort(piv[:rank])]] = True
    return keep


def partial_trace_map(J: np.ndarray | sp.spmatrix, dims: Sequence[int], keep: Sequence[int]) -> sp.csr_matrix:
    r"""The map $Y \mapsto \mathrm{tr}_{\overline{\mathrm{keep}}}(J Y J^\dagger)$.

    Args:
        J: an operator from $\mathbb{C}^S$ into the registers ``dims``, of shape ``(prod(dims), S)``.
        dims: the register dimensions of the range of ``J``.
        keep: the registers that are not traced out, in increasing order.

    Returns:
        A sparse matrix of shape ``(K**2, S**2)``, with ``K`` the dimension of the kept registers.
    """
    dims = list(dims)
    keep = list(keep)
    traced = [t for t in range(len(dims)) if t not in keep]
    n_keep = math.prod(dims[t] for t in keep)
    n_traced = math.prod(dims[t] for t in traced)
    S = J.shape[1]
    # Reorder the rows of J so that row kept * n_traced + traced is basis vector (kept, traced).
    order = np.arange(math.prod(dims)).reshape(dims).transpose(keep + traced).reshape(-1)

    if sp.issparse(J) and J.nnz < 0.2 * J.shape[0] * J.shape[1]:
        J = sp.csr_matrix(J)[order]
        out = sp.csr_matrix((n_keep * n_keep, S * S), dtype=J.dtype)
        for beta in range(n_traced):
            Jb = J[beta::n_traced]
            out = out + sp.kron(Jb, Jb.conj(), format="csr")
    else:
        J = J.toarray() if sp.issparse(J) else np.asarray(J)
        J = J[order].reshape(n_keep, n_traced, S)
        out = np.einsum("abs,cbt->acst", J, J.conj(), optimize=True).reshape(n_keep * n_keep, S * S)
    return prune(out)


def partial_transpose_rows(dims: Sequence[int], transposed: Sequence[int]) -> np.ndarray:
    r"""Permutation ``perm`` with ``vec(X^{T_S}) = vec(X)[perm]``, $S$ = ``transposed`` registers."""
    q = len(dims)
    idx = np.arange(math.prod(dims) ** 2).reshape(list(dims) * 2)
    for t in transposed:
        idx = np.swapaxes(idx, t, q + t)
    return idx.reshape(-1)


def bipartite_kron(
    L1: sp.spmatrix, L2: sp.spmatrix, out_dims: tuple[int, int], in_dims: tuple[int, int]
) -> sp.csr_matrix:
    r"""The map $L_1 \otimes L_2$ on operators of a bipartite system, in the vectorization of the whole.

    ``L1`` maps operators on $\mathbb{C}^{c}$ to operators on $\mathbb{C}^{a}$ and ``L2``
    those on $\mathbb{C}^{d}$ to $\mathbb{C}^{b}$, with ``(a, b) = out_dims`` and
    ``(c, d) = in_dims``. The result maps ``vec`` of an operator on
    $\mathbb{C}^c \otimes \mathbb{C}^d$ to ``vec`` of an operator on $\mathbb{C}^a \otimes \mathbb{C}^b$.
    """
    a, b = out_dims
    c, d = in_dims
    K = sp.kron(L1, L2, format="coo")
    return prune(
        sp.csr_matrix(
            (K.data, (_interleave(K.row, a, b), _interleave(K.col, c, d))), shape=((a * b) ** 2, (c * d) ** 2)
        )
    )


def _interleave(index: np.ndarray, a: int, b: int) -> np.ndarray:
    """Index in layout (a1, a2, b1, b2) -> index in layout ((a1, b1), (a2, b2))."""
    pa, pb = np.divmod(index.astype(np.int64), b * b)
    a1, a2 = np.divmod(pa, a)
    b1, b2 = np.divmod(pb, b)
    return (a1 * b + b1) * (a * b) + (a2 * b + b2)


def rowwise_kron(R1: sp.csr_matrix, R2: sp.csr_matrix, out_cols: tuple[int, int]) -> sp.csr_matrix:
    r"""Row ``t`` of the result is ``kron(R1[t], R2[t])``, reindexed as in :func:`bipartite_kron`.

    ``R1`` has rows of length $S^2$ (vectorized operators on $\mathbb{C}^S$) and ``R2``
    rows of length $w^2$, with ``(S, w) = out_cols``; the result has rows of length $(Sw)^2$.
    """
    S, w = out_cols
    R1, R2 = R1.tocsr(), R2.tocsr()
    n1, n2 = np.diff(R1.indptr), np.diff(R2.indptr)
    per_row = n1 * n2
    total = int(per_row.sum())
    row = np.repeat(np.arange(R1.shape[0]), per_row)
    # Position inside the row's block of n1 * n2 products.
    within = np.arange(total) - np.repeat(np.cumsum(per_row) - per_row, per_row)
    i1, i2 = np.divmod(within, np.repeat(n2, per_row).clip(min=1))
    p1 = np.repeat(R1.indptr[:-1], per_row) + i1
    p2 = np.repeat(R2.indptr[:-1], per_row) + i2
    cols = _interleave(R1.indices[p1].astype(np.int64) * (w * w) + R2.indices[p2], S, w)
    out = sp.csr_matrix((R1.data[p1] * R2.data[p2], (row, cols)), shape=(R1.shape[0], (S * w) ** 2))
    return prune(out)


def schur_blocks(d: int, n: int) -> dict[tuple[int, ...], np.ndarray]:
    r"""The Schur transform of $(\mathbb{C}^d)^{\otimes n}$ from ``schur_weyl``, with tiny entries zeroed.

    Returns:
        For each $\mu \vdash n$ with at most ``d`` rows, an array of shape
        ``(dim_specht(mu), d**n, dim_weyl(mu, d))`` holding the isometries $V_{\mu, T}$.
    """
    from schur_weyl import schur_transform

    out = {}
    for mu, V in schur_transform(d, n).items():
        V = np.where(np.abs(V) < ZERO_TOL, 0.0, V)
        out[tuple(mu)] = V
    return out
