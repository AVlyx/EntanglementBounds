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
bound.excess       # 7e-10           max(P - F) found on the simplex, already subtracted
bound.polynomial   # 4.90648*s(3,1) +1.28055*s(2,2) + ...   the optimal P <= F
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
returned value is the SDP value minus $\epsilon$, since $P - \epsilon \le F$ everywhere. This
last step is a numerical search, not a proof: `bound.excess` and `bound.polynomial` are
returned so the claim $P - \epsilon \le F$ can be checked independently.

!!! tip "Reusing the relaxation"
    The SDP constraints only depend on the state and the level, so pass the same
    `relaxation=Relaxation(rho, dims, k, m)` when bounding several functions of one state.
