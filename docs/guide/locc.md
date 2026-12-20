# LOCC conversion

Can a pure state $\psi$ be turned into a mixed state $\rho$ with local operations and classical
communication? `locc_nonconvertibility` answers *no* with a certificate whenever it can,
using the SDP of Section IX of the paper.

## The criterion

For pure targets, Nielsen's theorem settles the question: $\psi \to \phi$ iff
$E_j(\psi) \ge E_j(\phi)$ for all $j$, with Vidal's monotones

$$
E_j(\alpha) = 1 - \sum_{i=1}^{j} \alpha_i^\downarrow, \qquad j = 1, \dots, d_A - 1,
$$

the sum of all but the $j$ largest Schmidt coefficients. For a mixed target, Jonathan and
Plenio showed that $\psi \to \rho$ iff **one** decomposition $\rho = \sum_i p_i|\psi_i\rangle\langle\psi_i|$
satisfies

$$
\sum_i p_i\, E_j(\psi_i) \le E_j(\psi) \qquad \text{for all } j.
$$

The roofs $\widehat E_j(\rho)$ from `spectral_lower_bound` give necessary conditions one $j$ at
a time, but the best decomposition for $E_1$ need not be the best for $E_2$. The test therefore
looks for a single relaxed decomposition that violates all the inequalities as little as possible.

## Usage

The initial state is given either as a state vector or by its entanglement spectrum:

```python
import numpy as np
from entanglement_bounds import locc_nonconvertibility

phi = np.zeros(9); phi[[0, 4, 8]] = 1 / np.sqrt(3)              # maximally entangled
chi = np.zeros(9); chi[0] = chi[4] = 1 / np.sqrt(2)             # cos(pi/4)|00> + sin(pi/4)|11>
rho = 0.8 * np.outer(phi, phi) + 0.2 * np.outer(chi, chi)

result = locc_nonconvertibility([0.6, 0.3, 0.1], rho, (3, 3), k=2, m=4)
result.impossible   # True            psi -> rho by LOCC is excluded
result.value        # 0.0437          s - excess > 0 is the certificate
result.monotones    # [0.4, 0.1]      E_j(psi)
result.weights      # [0.614, 0.386]  t_j: both inequalities are needed
result.polynomials  # (P_1, P_2)      P_j <= E_j, from the dual
```

`impossible` is `True` when the conversion is excluded. When it is `False`, the test is
**inconclusive**: it does not show that the conversion is possible. Raising $k$ or $m$ can only
increase $s_{k,m}$, and so `value` up to the small grid correction:

| target $\rho(p, \pi/4)$, $\psi = (0.6, 0.3, 0.1)$ | $(1,2)$ | $(2,2)$ | $(2,4)$ | $(3,4)$ |
|---|---|---|---|---|
| $p = 0.8$ | $-0.054$ | $+0.026$ | $+0.044$ | $+0.045$ |
| $p = 0.6$ | $-0.089$ | $-0.046$ | $-0.010$ | $-0.007$ |

Here $\rho(p, \theta) = p\,|\Phi_3\rangle\langle\Phi_3| + (1-p)\,|\chi_\theta\rangle\langle\chi_\theta|$ is
the family of Fig. 4 of the paper. For $p = 0.6$, the test stays inconclusive at these levels.

For two qubits only $E_1$ matters, so $\psi \to \rho$ iff $E_1(\psi) \ge \widehat E_1(\rho)$. Here
`value` is the gap $\widehat E_1(\rho) - E_1(\psi)$, which level $(2, 2)$ computes exactly:

```python
bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
werner = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4       # roof of E_1: 0.14293

locc_nonconvertibility([0.9, 0.1], werner, (2, 2), k=2).value     # 0.04293 = 0.14293 - 0.1
locc_nonconvertibility([0.8, 0.2], werner, (2, 2), k=2).impossible  # False: 0.2 >= 0.14293
```

## How it works

With the Schur moments $\mu_\lambda(\Phi) = \mathrm{tr}((\Pi^\lambda/f^\lambda \otimes \mathbb{1})\Phi)$
of the relaxation, Eq. (55) of the paper reads

$$
\begin{aligned}
s_{k,m} = \min_{\Phi,\ y^{(j)} \ge 0,\ s}\ & s \\
\text{s.t.}\ & \textstyle\sum_g y^{(j)}_g\, s_\lambda(\alpha_g) = \mu_\lambda(\Phi) && \forall \lambda \vdash n,\ \forall j, \\
& \textstyle\sum_g y^{(j)}_g\, E_j(\alpha_g) - E_j(\psi) \le s && \forall j,
\end{aligned}
$$

where $\Phi$ ranges over the relaxation at level $(k, m)$. For a fixed $\Phi$, the minimum over
each $y^{(j)}$ is the linear program of [non-polynomial bounds](nonpolynomial.md) for $E_j$, so
$s_{k,m}$ is the largest violation of the Jonathan–Plenio inequalities, minimized over the
relaxed decompositions. From the dual of the SDP:

* the duals of the last constraints are weights $t_j \ge 0$ with $\sum_j t_j = 1$;
* the duals of the moment constraints are polynomials $Q_j = t_j P_j$, with $P_j \le E_j$ on the
  points $\alpha_g$.

If a decomposition satisfied all the inequalities, then $s_{k,m} \le \sum_j \epsilon_j$ with
$\epsilon_j = \max_\alpha (Q_j(\alpha) - t_j E_j(\alpha))$. So

$$
s_{k,m} > \sum_j \epsilon_j \quad\Longrightarrow\quad \psi \not\to \rho \text{ by LOCC}.
$$

`value` is $s_{k,m} - \sum_j \epsilon_j$ and `excess` is $\sum_j \epsilon_j$. The points
$\alpha_g$ are chosen by the same cutting planes as in `spectral_lower_bound`: points are added
wherever some $Q_j - t_j E_j$ is positive, and $\epsilon_j$ comes from a final, independent
search. As there, this search is numerical evidence, not a proof. The certificate is valid at
every level, including $k = 1$.

Two details differ from Eq. (55):

* **Monotones that always hold.** Every state in a decomposition of $\rho$ lives on
  $\mathrm{supp}\,\rho_A \otimes \mathbb{C}^{d_B}$, so $E_j(\psi_i) = 0$ for $j \ge r_A = \mathrm{rank}\,\rho_A$.
  Those inequalities always hold and are left out.
* **Coefficient bound.** If no distribution on the points has the moments of any feasible
  $\Phi$, Eq. (55) is infeasible. This happens for pure targets whose spectrum is not on the
  grid. By default, `coefficient_bound=100` relaxes the moment constraints with a penalty
  $C\,\|\mu(\Phi) - \sum_g y^{(j)}_g s(\alpha_g)\|_1$ inside each $j$-th constraint. In the dual this
  only bounds the Schur coefficients of $P_j$ by $C$, so the certificate stays valid. For mixed
  targets the bound is usually inactive. Pass `coefficient_bound=None` for Eq. (55) as written.

!!! note "Convertibility"
    The paper also proves convertibility in some cases, by extracting a decomposition from
    the optimal $\Phi$ (for $k \ge 3$) and checking the inequalities on it exactly. The
    extraction of decompositions is not part of this package yet, so here a non-positive
    `value` only means the test is inconclusive.

!!! tip "Reusing the relaxation"
    Pass `relaxation=Relaxation(rho, dims, k, m)` to test several initial states against the
    same target, or to compute the roofs $\widehat E_j(\rho)$ with `spectral_lower_bound` on
    the same relaxation.
