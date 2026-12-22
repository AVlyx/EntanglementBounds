# Non-polynomial measures

Most entanglement measures are not polynomials of the spectrum: the entanglement of formation
is the roof of the entropy, and Vidal's monotones $E_j(\alpha) = 1 - \sum_{i \le j}\alpha_i^\downarrow$
are piecewise linear. `spectral_lower_bound` bounds the roof of any such function $F$.

## Usage

`F` is any Python function of the spectrum (a 1-d numpy array of length $d_A$, summing to 1)
that is symmetric in its entries:

```python
import numpy as np
from entanglement_bounds import entanglement_entropy, renyi_entropy, spectral_lower_bound, vidal_monotone

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4

bound = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4)
bound.value        # 0.52176698...   E_F(rho) >= 0.5218 bits (Wootters: 0.5919)
bound.excess       # 9e-10           max(P - F) found on the simplex, already subtracted
bound.polynomial   # 4.9063*s31 + 1.2811*s22 + ...   the optimal P <= F
bound.rounds       # 2               SDPs solved

spectral_lower_bound(rho, (2, 2), vidal_monotone(1), k=2).value      # 0.1429286
spectral_lower_bound(rho, (2, 2), renyi_entropy(0.5), k=2).value
spectral_lower_bound(rho, (2, 2), lambda a: np.sqrt(a[0] * a[1]), k=2).value   # any symmetric F
```

The polynomial has degree `degree`, which defaults to $m$. For two qubits and $E_1$ (the
smaller Schmidt coefficient), level $(2, 2)$ is already exact, while the entanglement of
formation keeps improving with $m$, since a polynomial of low degree cannot follow the entropy
closely near the pure product states:

| level $(k, m)$ | $(1,2)$ | $(2,2)$ | $(2,4)$ | exact |
|---|---|---|---|---|
| $E_F$, Werner $p = 0.8$ | 0.2859 | 0.4900 | 0.5218 | 0.5919 |
| $E_1$, Werner $p = 0.8$ | 0.0775 | 0.1429 | 0.1429 | 0.1429 |

## How it works

Every polynomial $P \le F$ (on the whole simplex) gives $\widehat F \ge \widehat P$, and the
SDP bounds $\widehat P$. The best polynomial for the state solves

$$
F_{\mathrm{LB}} = \max_{P \le F}\ \min_{\Phi}\ \mathrm{tr}\big((O_P\otimes\mathbb{1})\Phi\big).
$$

With $P = \sum_{\lambda \vdash n} c_\lambda s_\lambda$ and $P \le F$ imposed at finitely many
spectra $\alpha_g$, the inner problem over $c$ is a linear program. Exchanging min and max
(Sion's theorem) and taking its dual gives a single SDP:

$$
\min_{\Phi,\ y \ge 0}\ \sum_g y_g F(\alpha_g)
\quad\text{s.t.}\quad
\sum_g y_g\, s_\lambda(\alpha_g) = \mathrm{tr}\big((\Pi^\lambda/f^\lambda\otimes\mathbb{1})\Phi\big)
\quad \forall \lambda \vdash n,
$$

which looks for a probability distribution on the spectra $\alpha_g$ with the same Schur
moments as $\Phi$. The optimal coefficients $c_\lambda$ are the dual variables of the moment
constraints.

`spectral_lower_bound` chooses the points by **cutting planes**:

1. start from a lattice of spectra (`resolution`, at most ~300 points by default);
2. solve, and read off the polynomial $P$;
3. search the simplex for the spectra where $P - F$ is largest: random points on every face
   (excesses of functions like the entropy sit near the boundary), refined by local search;
4. add the points where $P - F >$ `tol` and go back to 2, until there are none.

Finally, an independent, larger search estimates $\epsilon = \max_\alpha (P - F)$, and the
returned value is the SDP value minus $\epsilon$, since $P - \epsilon \le F$ everywhere. By
default this last step is a numerical search, not a proof. With `certify=True` it is replaced by
a proven bound on $\epsilon$, described below.

## The excess $\epsilon$

`largest_excess` computes $\epsilon = \max_\alpha \big(P(\alpha) - F(\alpha)\big)$ for any
polynomial and function, for instance to check the polynomial returned by a bound:

```python
from entanglement_bounds import largest_excess

result = largest_excess(bound.polynomial, entanglement_entropy, 2, certify=True)
result.value      # 9.2e-10   the largest P - F found, so epsilon >= 9.2e-10
result.spectrum   # [1, 0]    where it is reached
result.bound      # 8.8e-07   proven: epsilon <= 8.8e-07
result.cells      # 37        sub-simplices examined
```

The last argument is the length of the spectra, $r_A = \mathrm{rank}\,\rho_A$ (here 2).

The **search** (`value`) evaluates $P - F$ at random spectra on every face of the simplex
and refines the best ones locally. It finds the maximum in practice, but cannot exclude a
larger value elsewhere.

The local refinement works on the sorted spectra of a face, which loses nothing since $P$ and
$F$ are symmetric. When $\nabla F$ is known, it is a gradient method (SLSQP), which refines
30 starts; otherwise it is the derivative-free Nelder–Mead, with 10 starts. The functions of
this package carry their gradient as the attribute `gradient`. For your own function, pass
`gradient=` to `largest_excess` or `spectral_lower_bound`, or set the attribute. On the sorted
spectra Vidal's monotones are linear, so their kinks do no harm. With gradients the search is
3 to 6 times faster. It is also more reliable for long spectra: in 8 dimensions, 10
derivative-free starts sometimes stop at a lower local maximum.

The **certificate** (`bound`, with `certify=True`) is a proof, for functions $F$ that are
**concave** on the simplex: the entropy, the Rényi entropies with $q \le 1$ and Vidal's
monotones. Both functions are symmetric, so it works on the sorted spectra, a simplex with
vertices $v_j = (1/j, \dots, 1/j, 0, \dots, 0)$. On any sub-simplex with vertices $w_i$:

- $P$ is at most the largest of its Bernstein coefficients on the sub-simplex;
- $F$ is at least the linear interpolation $\sum_i b_i F(w_i)$ of its values at the
  vertices, because it is concave.

Together these bound $P - F$ on the sub-simplex. The sub-simplex with the largest bound is split
in two at the midpoint of its longest edge (the Bernstein coefficients of the halves follow
exactly from de Casteljau's algorithm), until every bound is within `atol` (default $10^{-6}$) of
the largest value found. Both estimates become exact as the sub-simplices shrink, so the bound
converges to $\epsilon$. If `max_cells` is reached first, the bound is still valid, only looser.

`spectral_lower_bound(..., certify=True)` subtracts this proven bound instead of the searched
value, which costs at most `atol`:

```python
certified = spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4, certify=True)
certified.value       # 0.52176610   proven, versus 0.52176698 from the search
certified.certified   # True
```

The same option of `locc_conversion` proves the excesses $\epsilon_j$ of the impossibility
certificate. Vidal's monotones are linear on the sorted spectra, so this costs very little.
Up to the accuracy of the SDP solver, the bounds are then proven.

!!! tip "Reusing the relaxation"
    The SDP constraints only depend on the state and the level, so pass the same
    `relaxation=Relaxation(rho, dims, k, m)` when bounding several functions of one state.
