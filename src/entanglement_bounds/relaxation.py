r"""The SDP hierarchy of lower bounds on convex roofs of spectral polynomials.

For a pure-state function $P(\mathrm{spec}\,\rho_A)$, its convex roof is

$$
\widehat P(\rho) = \min_{\{p_i, \psi_i\}} \sum_i p_i\, P(\mathrm{spec}\,\mathrm{tr}_B |\psi_i\rangle\langle\psi_i|),
$$

minimized over all decompositions $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$.
For any decomposition, the operator

$$
\omega_{k,m} = \sum_i p_i\, |\psi_i\rangle\langle\psi_i|^{\otimes k} \otimes \rho_{A,i}^{\otimes (m-k)}
$$

on $(\mathbb{C}^{d_A}\otimes\mathbb{C}^{d_B})^{\otimes k} \otimes (\mathbb{C}^{d_A})^{\otimes(m-k)}$
satisfies $\mathrm{tr}\big((O_P\otimes \mathbb{1}_B)\,\omega_{k,m}\big) = \sum_i p_i P(\alpha_i)$
for every polynomial of degree at most $m$. `Relaxation` replaces $\omega_{k,m}$ by a
variable $\Phi_{k,m}$ that only keeps the following properties:

1. $\Phi_{k,m} \succeq 0$;
2. its first $k$ copies are Bose symmetric, $\Pi_{\mathrm{sym}}^{AB,k}\,\Phi_k\,\Pi_{\mathrm{sym}}^{AB,k} = \Phi_k$;
3. its one-copy marginal is $\rho$, $\mathrm{tr}_{\text{all but } A_1B_1}\Phi_{k,m} = \rho$;
4. $\mathrm{tr}_{B}\,\Phi_{k,m}$ is invariant under permutations of the $m$ copies of $A$;
5. $\Phi_{k,m}^{T_S} \succeq 0$ for partial transposes $T_S$ on sets $S$ of copies.

Minimizing $\mathrm{tr}((O_P\otimes\mathbb{1}_B)\Phi_{k,m})$ then lower bounds $\widehat P(\rho)$.
For $m = k$ this is the full hierarchy of the paper (Eq. 6), which converges to
$\widehat P(\rho)$ as $k \to \infty$; for $m > k$ it is the simplified relaxation
(Eq. 9), whose variable carries only Alice's part of the extra copies.

# Symmetry reductions

None of them changes the optimal value:

* **Support of $\rho$.** Every feasible $\Phi$ lives on $(\mathrm{supp}\,\rho)^{\otimes k}$
  and, on the extra copies, on $(\mathrm{supp}\,\rho_A)^{\otimes (m-k)}$. With
  $r = \mathrm{rank}\,\rho$ and $r_A = \mathrm{rank}\,\rho_A$, the full copies are stored on
  $\mathrm{Sym}^k(\mathbb{C}^r)$, of dimension $\binom{k+r-1}{k}$ instead of $D^k$.
* **Permutations of the extra copies.** The problem is invariant under permuting the
  $m-k$ extra copies, so $\Phi$ may be taken to commute with them. By Schur–Weyl duality
  it then has the block form
  $\Phi = \bigoplus_{\mu \vdash m-k} Y_\mu \otimes \mathbb{1}_{f^\mu}$ in the Schur basis of
  the extra copies, and the variables are the blocks $Y_\mu$, of size
  $\binom{k+r-1}{k}\, \dim V_\mu^{r_A}$ (the Schur transform comes from `schur_weyl`).
* **Partial transposes.** By the same symmetry, $\Phi^{T_S}$ only depends on how many
  full copies ($i$) and how many extra copies ($j$) $S$ contains, and $S$ and its
  complement give the same constraint. Each $\Phi^{T_S}$ commutes with permutations of the
  transposed and of the untransposed extra copies and splits into Schur blocks too.
* **Real states.** If $\rho$ is real, all variables are real symmetric.

The objective, $\mathrm{tr}((O_P \otimes \mathbb{1}_B)\Phi)$, is computed by applying the
isotypic projectors of `schur_weyl` to the embedding of each block, without ever forming
$O_P$ on the full space.

# Example

```python
import numpy as np
from entanglement_bounds import Relaxation, linear_entropy

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4      # a two-qubit Werner state

relaxation = Relaxation(rho, dims=(2, 2), k=2)
relaxation.minimize(linear_entropy()).value                  # 0.245 = C^2 / 2, exact here
```
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
from schur_weyl import apply_isotypic_proj, dim_specht

from ._linalg import (
    ZERO_TOL,
    bipartite_kron,
    hermitian_basis,
    hermitian_part_rows,
    independent_rows,
    partial_trace_map,
    partial_transpose_rows,
    prune,
    rowwise_kron,
    schur_blocks,
    split_isometry,
    symmetric_isometry,
    trace_second_map,
)
from .polynomials import Partition, SchurPolynomial
from .solvers import default_solver

Cut = tuple[int, int]


@dataclass(frozen=True)
class BoundResult:
    """The outcome of one solve of a `Relaxation`."""

    value: float
    """The optimal value: a lower bound on the convex roof for `Relaxation.minimize`, an
    upper bound on the largest average for `Relaxation.maximize` (up to solver accuracy)."""
    status: str
    """The cvxpy status, ``"optimal"`` on success."""
    problem: cp.Problem = field(repr=False)
    """The solved cvxpy problem, for solver statistics and dual values."""


class Relaxation:
    r"""The relaxation $\Phi_{k,m}$ of the decompositions of a bipartite state.

    Building a `Relaxation` assembles the variables and constraints once; it can then be
    solved for several polynomials with `minimize`, or embedded in a larger cvxpy problem
    through `constraints` and `expectation` (see `spectral_lower_bound` for an example).

    Args:
        rho: the density matrix on $\mathbb{C}^{d_A}\otimes\mathbb{C}^{d_B}$, as a
            $D \times D$ array, $D = d_A d_B$. It must be Hermitian, positive
            semidefinite and of unit trace (up to ``tol``).
        dims: $(d_A, d_B)$. The polynomials are functions of the spectrum of $\rho_A$.
        k: the number of full copies of $\psi_i$ (``k >= 1``).
        m: the total number of copies of $\rho_{A,i}$, counting the $k$ inside the full
            copies, so there are $m - k$ extra copies of Alice's marginal. Defaults to
            ``k``, the full hierarchy. Polynomials of degree up to $m$ can be bounded.
        ppt: which partial-transpose constraints to impose: ``True`` (all of them, the
            default), ``False`` (none; the hierarchy still converges in $k$), or a
            collection of cuts ``(i, j)``, each transposing $i$ full copies and $j$
            extra copies.
        tol: eigenvalues of $\rho$ and $\rho_A$ below ``tol`` are treated as zero when
            restricting to their supports; the input checks use the same tolerance.

    Attributes:
        dims: $(d_A, d_B)$.
        k: the number of full copies.
        m: the number of copies of Alice's marginal.
        rank: $r = \mathrm{rank}\,\rho$, the dimension each full copy is stored in.
        rank_A: $r_A = \mathrm{rank}\,\rho_A$, the dimension each extra copy is stored in.
        is_real: whether the variables are real (when $\rho$ is real).
        cuts: the partial-transpose cuts $(i, j)$ imposed, one per equivalence class.
        blocks: the partitions $\mu \vdash m - k$ labelling the variable blocks $Y_\mu$.
        variables: the cvxpy variables $Y_\mu$, one per block.
        constraints: all the cvxpy constraints of the relaxation.
    """

    def __init__(
        self,
        rho: np.ndarray,
        dims: tuple[int, int],
        k: int,
        m: int | None = None,
        *,
        ppt: bool | Iterable[Cut] = True,
        tol: float = 1e-9,
    ):
        dA, dB = (int(x) for x in dims)
        m = k if m is None else int(m)
        if k < 1:
            raise ValueError("k must be at least 1.")
        if m < k:
            raise ValueError(f"m = {m} must be at least k = {k}.")
        rho = _check_state(rho, dA * dB, tol)
        self.dims, self.k, self.m = (dA, dB), int(k), m
        self.is_real = not np.iscomplexobj(rho)
        e = m - k
        self._e = e

        # Supports of rho (the full copies) and of rho_A (Alice's registers).
        U, rho_r = _support(rho, tol)
        r = rho_r.shape[0]
        rho_on_support = rho if U is None else U @ rho_r @ U.conj().T
        UA, _ = _support(_trace_B(rho_on_support, dA, dB), tol)
        rA = dA if UA is None else UA.shape[1]
        self.rank, self.rank_A = r, rA
        # G: C^r -> C^rA (x) C^dB, the coordinates of the support of rho inside supp(rho_A) (x) C^dB.
        G = U
        if UA is not None:
            G = np.kron(UA.conj().T, np.eye(dB)) @ (np.eye(dA * dB) if U is None else U)
        self._rho_r = rho_r

        # The full copies: Sym^k(C^r), embedded by J = G^{ot k} V_k^T into (C^rA (x) C^dB)^{ot k}.
        Vk = symmetric_isometry(k, r)
        S = Vk.shape[0]
        self._S = S
        self._J = Vk.T.tocsr() if G is None else _tensor_power_embed(G, Vk, k)
        self._marginal_map = partial_trace_map(Vk.T, [r] * k, [0])  # Y -> tr_{2..k}(V^T Y V) on C^r
        self._alice_map = partial_trace_map(self._J, [rA, dB] * k, list(range(0, 2 * k, 2)))  # -> tr_B

        # The extra copies: Schur blocks of (C^rA)^{ot e}.
        self._schur = schur_blocks(rA, e)
        self.blocks: list[Partition] = list(self._schur)
        self._embeddings = {
            mu: _kron_sum(V)
            for mu, V in self._schur.items()  # Z -> sum_T V_T Z V_T^T, as a map
        }
        self.variables: list[cp.Variable] = []
        for mu, V in self._schur.items():
            n = S * V.shape[2]
            # A 1 x 1 Hermitian block is real (and cvxpy warns on 1 x 1 Hermitian variables).
            hermitian = not self.is_real and n > 1
            Y = cp.Variable((n, n), hermitian=hermitian, symmetric=not hermitian, name=f"Y{list(mu)}")
            self.variables.append(Y)
        self._vec = [cp.vec(Y, order="C") for Y in self.variables]

        self.cuts = _select_cuts(ppt, k, e)
        self.constraints: list[cp.Constraint] = [Y >> 0 for Y in self.variables]
        self.constraints += self._equality_constraints()
        for i, j in self.cuts:
            self.constraints += self._ppt_constraints(i, j)
        self._expectations: dict[tuple[SchurPolynomial, int], cp.Expression] = {}

    # ------------------------------------------------------------------ public API
    @property
    def block_sizes(self) -> dict[Partition, int]:
        r"""The side length of each variable block $Y_\mu$."""
        return {mu: Y.shape[0] for mu, Y in zip(self.blocks, self.variables)}

    @property
    def size(self) -> int:
        r"""The side length of the reduced variable, $\binom{k+r-1}{k}\, r_A^{\,m-k}$."""
        return self._S * self.rank_A**self._e

    def expectation(self, polynomial: SchurPolynomial | dict) -> cp.Expression:
        r"""The affine expression $\mathrm{tr}\big((O_P \otimes \mathbb{1}_B)\,\Phi_{k,m}\big)$.

        For every decomposition $\{p_i, \psi_i\}$ of $\rho$, its value at
        $\Phi = \omega_{k,m}$ is $\sum_i p_i P(\alpha_i)$.

        Args:
            polynomial: a `SchurPolynomial` of degree at most $m$, or a dict of its coefficients.
        """
        P = polynomial if isinstance(polynomial, SchurPolynomial) else SchurPolynomial(polynomial)
        if P.degree > self.m:
            raise ValueError(f"a polynomial of degree {P.degree} needs m >= {P.degree}, but m = {self.m}.")
        key = (P, self.m)
        if key not in self._expectations:
            terms = []
            for mu, Y in zip(self.blocks, self.variables):
                C = self._observable_block(mu, P)
                if np.any(C):
                    terms.append(cp.sum(cp.multiply(C.T, Y)))  # tr(C Y)
            expr = cp.sum(terms) if terms else cp.Constant(0.0)
            self._expectations[key] = cp.real(expr) if not self.is_real else expr
        return self._expectations[key]

    def schur_moments(self, degree: int | None = None) -> dict[Partition, cp.Expression]:
        r"""The Schur moments $\mu_\lambda = \mathrm{tr}((\Pi^\lambda/f^\lambda \otimes 1)\Phi)$, $\lambda \vdash n$.

        At $\Phi = \omega_{k,m}$, $\mu_\lambda = \sum_i p_i\, s_\lambda(\alpha_i)$. Only partitions with at
        most $r_A$ rows are returned, the other moments vanish.

        Args:
            degree: $n \le m$, defaults to $m$.
        """
        from schur_weyl import partitions

        n = self.m if degree is None else degree
        return {lam: self.expectation(SchurPolynomial.schur(lam)) for lam in partitions(n, max_height=self.rank_A)}

    def minimize(
        self, polynomial: SchurPolynomial | dict, solver: str | Any | None = None, **solver_options: Any
    ) -> BoundResult:
        r"""Lower bound on the convex roof $\widehat P(\rho)$.

        Args:
            polynomial: the polynomial $P$, of degree at most $m$.
            solver: a cvxpy solver name (for instance ``"MOSEK"``, ``"CLARABEL"`` or ``"SCS"``) or
                instance (for instance `QICS()`); `default_solver()` when omitted.
            **solver_options: passed to ``cvxpy.Problem.solve``.
        """
        return self._solve(cp.Minimize(self.expectation(polynomial)), solver, solver_options)

    def maximize(
        self, polynomial: SchurPolynomial | dict, solver: str | Any | None = None, **solver_options: Any
    ) -> BoundResult:
        r"""Upper bound on the largest average $\max_{\{p_i,\psi_i\}} \sum_i p_i P(\alpha_i)$ (the concave roof)."""
        return self._solve(cp.Maximize(self.expectation(polynomial)), solver, solver_options)

    def __repr__(self) -> str:
        return (
            f"Relaxation(dims={self.dims}, k={self.k}, m={self.m}, rank={self.rank}, rank_A={self.rank_A}, "
            f"real={self.is_real}, blocks={self.block_sizes}, cuts={self.cuts})"
        )

    # ------------------------------------------------------------------ constraints
    def _equality_constraints(self) -> list[cp.Constraint]:
        r"""The marginal constraint and the permutation invariance of $\mathrm{tr}_B\Phi$.

        Both are linear in the blocks, given as sparse rows acting on $\mathrm{vec}(Y_\mu)$.
        The permutation rows are linearly dependent in general (on each other and on the
        marginal rows), which hurts interior-point solvers, so a maximal independent subset
        is kept, found in a real parametrization of the Hermitian blocks.
        """
        re_m, im_m = hermitian_part_rows(self.rank, self.is_real)
        marginal = self._marginal_rows()
        permutation = self._permutation_rows()
        bases = [hermitian_basis(Y.shape[0], self.is_real) for Y in self.variables]

        def real_rows(rows: list[sp.csr_matrix], re: np.ndarray, im: np.ndarray) -> sp.csr_matrix:
            A = sp.hstack([R @ M for R, M in zip(rows, bases)], format="csr")
            return sp.vstack([A[re].real, A[im].imag], format="csr")

        target = self._rho_r.reshape(-1)
        out = self._rows_equal(marginal, re_m, im_m, target[re_m].real, target[im_m].imag)
        if permutation is not None:
            n = permutation[0].shape[0]
            all_rows, no_rows = np.arange(n), np.arange(0)
            im_p = no_rows if self.is_real else all_rows
            keep = independent_rows(real_rows(marginal, re_m, im_m), real_rows(permutation, all_rows, im_p))
            re_keep, im_keep = all_rows[keep[:n]], im_p[keep[n:]]
            out += self._rows_equal(permutation, re_keep, im_keep, np.zeros(len(re_keep)), np.zeros(len(im_keep)))
        return out

    def _rows_equal(self, rows, re, im, b_re, b_im) -> list[cp.Constraint]:
        """Constraints Re(R x)[re] == b_re and Im(R x)[im] == b_im, with R x = sum_mu R_mu vec(Y_mu)."""
        out = []
        for sel, b, part in ((re, b_re, cp.real), (im, b_im, cp.imag)):
            if len(sel) == 0:
                continue
            terms = [R[sel] @ v for R, v in zip(rows, self._vec) if R[sel].nnz]
            expr = cp.sum(terms)
            out.append((expr if self.is_real else part(expr)) == b)
        return out

    def _marginal_rows(self) -> list[sp.csr_matrix]:
        r"""Per block, the map from $\mathrm{vec}(Y_\mu)$ to its part of the one-copy marginal of $\Phi$.

        Tracing out the extra copies leaves $\sum_\mu f^\mu\, \mathrm{tr}_{V_\mu} Y_\mu$ on
        $\mathrm{Sym}^k(\mathbb{C}^r)$, and then the first-copy marginal is taken.
        """
        out = []
        for mu in self.blocks:
            f, _, w = self._schur[mu].shape
            out.append(prune(f * (self._marginal_map @ trace_second_map(self._S, w))))
        return out

    def _permutation_rows(self) -> list[sp.csr_matrix] | None:
        r"""Rows expressing that $\mathrm{tr}_B \Phi$ is invariant under all permutations of the $m$ Alice copies.

        It is already invariant under permutations of the full copies (Bose symmetry) and of
        the extra copies (block form), so the entries of $X = \mathrm{tr}_B\Phi$ are constant on
        orbits of $S_k \times S_{m-k}$. Inside each orbit of $S_m$, one entry per
        $S_k \times S_{m-k}$ orbit is equated to the first one. An entry $X_{pq}$ is labelled
        by the codes $c_t = p_t r_A + q_t$ of its copies. Of an orbit and its conjugate (the
        entries of $X^\dagger$), only one is kept.
        """
        k, e, rA = self.k, self._e, self.rank_A
        if e == 0:
            return None
        codes = range(rA * rA)
        reps = np.array(
            [
                a + b
                for a in itertools.combinations_with_replacement(codes, k)
                for b in itertools.combinations_with_replacement(codes, e)
            ],
            dtype=np.int64,
        )
        coarse = np.sort(reps, axis=1)
        conj = np.sort((reps % rA) * rA + reps // rA, axis=1)
        _, coarse_id = np.unique(coarse, axis=0, return_inverse=True)
        coarse_id = coarse_id.reshape(-1)
        keep_orbit = [tuple(o) <= tuple(c) for o, c in zip(coarse, conj)]

        order = np.argsort(coarse_id, kind="stable")
        anchors, others = [], []
        for _, group in itertools.groupby(order, key=lambda t: coarse_id[t]):
            group = list(group)
            if keep_orbit[group[0]]:
                anchors += [group[0]] * (len(group) - 1)
                others += group[1:]
        if not others:
            return None
        plus, minus = self._alice_entries(reps[others]), self._alice_entries(reps[anchors])
        return [prune(a - b) for a, b in zip(plus, minus)]

    def _alice_entries(self, entry_codes: np.ndarray) -> list[sp.csr_matrix]:
        r"""Per block, the rows giving the entries $X_{pq}$ of $X = \mathrm{tr}_B\Phi$ from $\mathrm{vec}(Y_\mu)$.

        ``entry_codes`` has one row per entry and one code $p_t r_A + q_t$ per copy, the $k$
        full copies first.
        """
        k, rA = self.k, self.rank_A
        p, q = entry_codes // rA, entry_codes % rA
        pa, qa = _encode(p[:, :k], rA), _encode(q[:, :k], rA)
        pe, qe = _encode(p[:, k:], rA), _encode(q[:, k:], rA)
        Ka, E = rA**k, rA**self._e
        T = self._alice_map[pa * Ka + qa]
        out = []
        for mu in self.blocks:
            w = self._schur[mu].shape[2]
            B = self._embeddings[mu][pe * E + qe]
            out.append(rowwise_kron(T, B, (self._S, w)))
        return out

    def _ppt_constraints(self, i: int, j: int) -> list[cp.Constraint]:
        r"""$\Phi^{T_S} \succeq 0$ for $S$ = the first $i$ full copies and the first $j$ extra copies.

        The full copies are mapped by $W_i$ into $\mathrm{Sym}^i \otimes \mathrm{Sym}^{k-i}$ and the
        first factor is transposed (both are real, so this is the partial transpose on those
        copies). The transposed operator commutes with $S_j \times S_{m-k-j}$ on the extra
        copies, so it is positive iff its compressions to one tableau of each pair of
        Schur blocks $(\mu_1 \vdash j, \mu_2 \vdash m-k-j)$ are.
        """
        k, e, r, rA, S = self.k, self._e, self.rank, self.rank_A, self._S
        if i == 0:
            sym_map, s_out = sp.eye(S * S, format="csr"), S
        else:
            W = split_isometry(k, r, i)
            Si = math.comb(i + r - 1, i)
            s_out = W.shape[0]
            sym_map = sp.kron(W, W, format="csr")[partial_transpose_rows([Si, s_out // Si], [0])]
        transpose_extras = partial_transpose_rows([rA**j, rA ** (e - j)], [0] if j else [])
        out = []
        for V1 in schur_blocks(rA, j).values():
            for V2 in schur_blocks(rA, e - j).values():
                C = sp.csr_matrix(np.kron(V1[0], V2[0]))
                w_out = C.shape[1]
                compress = sp.kron(C.T, C.T, format="csr")
                terms = []
                for mu, v in zip(self.blocks, self._vec):
                    extra_map = prune(compress @ self._embeddings[mu][transpose_extras])
                    if extra_map.nnz == 0:
                        continue
                    w_in = self._schur[mu].shape[2]
                    L = bipartite_kron(sym_map, extra_map, (s_out, w_out), (S, w_in))
                    terms.append(L @ v)
                if not terms:
                    continue
                n = s_out * w_out
                Z = cp.reshape(cp.sum(terms), (n, n), order="C")
                out.append(Z >> 0)
        return out

    # ------------------------------------------------------------------ objective
    def _observable_block(self, mu: Partition, P: SchurPolynomial) -> np.ndarray:
        r"""$C_\mu$ with $\mathrm{tr}((O_P \otimes \mathbb{1})\Phi) = \sum_\mu \mathrm{tr}(C_\mu Y_\mu)$.

        $C_\mu = \sum_T K_T^\dagger (O_P \otimes \mathbb{1}) K_T$ with $K_T = J \otimes V_{\mu,T}$ the
        embedding of the block into the full space, and $O_P$ applied to the first
        $\deg P$ Alice registers with `schur_weyl.apply_isotypic_proj`.
        """
        k, e, rA, dB, S = self.k, self._e, self.rank_A, self.dims[1], self._S
        J = self._J.toarray() if sp.issparse(self._J) else self._J
        alice_axes = list(range(0, 2 * k, 2)) + list(range(2 * k, 2 * k + e))
        V = self._schur[mu]
        w = V.shape[2]
        C = np.zeros((S * w, S * w), dtype=J.dtype)
        for VT in V:
            K = np.einsum("as,bu->absu", J, VT).reshape([rA, dB] * k + [rA] * e + [S * w])
            OK = np.zeros_like(K)
            for lam, c in P.coefficients.items():
                if len(lam) > rA:
                    continue
                if lam == ():
                    OK += c * K
                else:
                    axes = tuple(alice_axes[: sum(lam)])
                    OK += (c / dim_specht(lam)) * apply_isotypic_proj(K, lam, axes=axes)
            Kf = K.reshape(-1, S * w)
            C += Kf.conj().T @ OK.reshape(-1, S * w)
        C = (C + C.conj().T) / 2
        C[np.abs(C) < ZERO_TOL] = 0
        return C.real if self.is_real else C

    def _solve(self, objective, solver, options) -> BoundResult:
        problem = cp.Problem(objective, self.constraints)
        problem.solve(solver=solver or default_solver(), **options)
        if problem.status != cp.OPTIMAL:
            warnings.warn(f"the solver finished with status {problem.status!r}.", RuntimeWarning, stacklevel=3)
        value = float(problem.value) if problem.value is not None else float("nan")
        return BoundResult(value, str(problem.status), problem)


def polynomial_lower_bound(
    rho: np.ndarray,
    dims: tuple[int, int],
    polynomial: SchurPolynomial | dict,
    k: int,
    m: int | None = None,
    *,
    ppt: bool | Iterable[Cut] = True,
    solver: str | Any | None = None,
    **solver_options: Any,
) -> float:
    r"""Lower bound on the convex roof $\widehat P(\rho)$ at level $(k, m)$ of the hierarchy.

    A shortcut for ``Relaxation(rho, dims, k, m, ppt=ppt).minimize(polynomial).value``.

    Args:
        rho: the bipartite density matrix.
        dims: $(d_A, d_B)$.
        polynomial: the polynomial $P$, a `SchurPolynomial` of degree at most ``max(k, m)``.
        k: the number of full copies.
        m: the number of copies of Alice's marginal; defaults to ``max(k, polynomial.degree)``.
        ppt: the partial-transpose constraints, as in `Relaxation`.
        solver: a cvxpy solver name.
        **solver_options: passed to ``cvxpy.Problem.solve``.

    Examples:
        >>> import numpy as np
        >>> from entanglement_bounds import linear_entropy
        >>> bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        >>> rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4
        >>> round(polynomial_lower_bound(rho, (2, 2), linear_entropy(), k=2), 4)
        0.245
    """
    P = polynomial if isinstance(polynomial, SchurPolynomial) else SchurPolynomial(polynomial)
    m = max(k, P.degree) if m is None else m
    return Relaxation(rho, dims, k, m, ppt=ppt).minimize(P, solver=solver, **solver_options).value


# ---------------------------------------------------------------------- helpers
def _check_state(rho, D: int, tol: float) -> np.ndarray:
    rho = np.asarray(rho)
    if rho.shape != (D, D):
        raise ValueError(f"rho has shape {rho.shape}, expected {(D, D)} for these dims.")
    if not np.allclose(rho, rho.conj().T, atol=max(tol, 1e-12)):
        raise ValueError("rho is not Hermitian.")
    rho = (rho + rho.conj().T) / 2
    if abs(np.trace(rho).real - 1) > max(tol, 1e-8):
        raise ValueError(f"rho has trace {np.trace(rho).real:.6g}, not 1.")
    if np.linalg.eigvalsh(rho).min() < -max(tol, 1e-8):
        raise ValueError("rho is not positive semidefinite.")
    if np.iscomplexobj(rho) and np.max(np.abs(rho.imag)) < 1e-14:
        rho = rho.real
    return rho


def _support(rho: np.ndarray, tol: float) -> tuple[np.ndarray | None, np.ndarray]:
    """(U, U^dag rho U) with U an isometry onto the eigenvalues > tol, or (None, rho) if rho is full rank."""
    w, U = np.linalg.eigh(rho)
    keep = w > tol
    if keep.all():
        return None, rho
    U = U[:, keep]
    rho_r = U.conj().T @ rho @ U
    return U, (rho_r + rho_r.conj().T) / 2


def _trace_B(rho: np.ndarray, dA: int, dB: int) -> np.ndarray:
    return np.einsum("abcb->ac", rho.reshape(dA, dB, dA, dB))


def _tensor_power_embed(G: np.ndarray, Vk: sp.csr_matrix, k: int) -> np.ndarray:
    r"""$G^{\otimes k} V_k^T$ as a dense matrix, applying $G$ one copy at a time."""
    X = Vk.T.toarray().reshape([G.shape[1]] * k + [Vk.shape[0]])
    for t in range(k):
        X = np.moveaxis(np.tensordot(G, X, axes=([1], [t])), 0, t)
    return X.reshape(G.shape[0] ** k, Vk.shape[0])


def _kron_sum(V: np.ndarray) -> sp.csr_matrix:
    r"""The map $Z \mapsto \sum_T V_T Z V_T^T$ for a stack of real isometries $V_T$."""
    out = sum(sp.kron(sp.csr_matrix(VT), sp.csr_matrix(VT), format="csr") for VT in V)
    out = sp.csr_matrix(out)
    out.data[np.abs(out.data) < ZERO_TOL] = 0
    out.eliminate_zeros()
    return out


def _encode(rows: np.ndarray, base: int) -> np.ndarray:
    codes = np.zeros(rows.shape[0], dtype=np.int64)
    for t in range(rows.shape[1]):
        codes = codes * base + rows[:, t]
    return codes


def _select_cuts(ppt, k: int, e: int) -> list[Cut]:
    """One representative (the smaller of a cut and its complement) per class of the requested cuts."""
    every = sorted({min((i, j), (k - i, e - j)) for i in range(k + 1) for j in range(e + 1)} - {(0, 0)})
    if ppt is True:
        return every
    if ppt is False or ppt is None:
        return []
    chosen = set()
    for i, j in ppt:
        if not (0 <= i <= k and 0 <= j <= e) or (i, j) in ((0, 0), (k, e)):
            raise ValueError(f"({i}, {j}) is not a proper cut of {k} full and {e} extra copies.")
        chosen.add(min((i, j), (k - i, e - j)))
    return sorted(chosen)
