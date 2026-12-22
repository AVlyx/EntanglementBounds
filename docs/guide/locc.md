# LOCC conversion

Can a pure state $\psi$ be turned into a mixed state $\rho$ with local operations and classical
communication? `locc_conversion` answers with the method of Section IX of the paper:
*impossible*, certified by an SDP; *possible*, certified by an explicit decomposition of $\rho$;
or *inconclusive* when neither certificate is found at the chosen level.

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
a time, but the best decomposition for $E_1$ need not be the best for $E_2$. The SDP therefore
looks for a single relaxed decomposition that violates all the inequalities as little as possible.

## Usage

The initial state is given either as a state vector or by its entanglement spectrum. The
targets below are the family of Fig. 4 of the paper,
$\rho(p, \theta) = p\,|\Phi_3\rangle\langle\Phi_3| + (1-p)\,|\chi_\theta\rangle\langle\chi_\theta|$ with
$|\chi_\theta\rangle = \cos\theta|00\rangle + \sin\theta|11\rangle$:

```python
import numpy as np
from entanglement_bounds import locc_conversion

def target(p, theta):
    phi = np.zeros(9); phi[[0, 4, 8]] = 1 / np.sqrt(3)        # maximally entangled
    chi = np.zeros(9); chi[0], chi[4] = np.cos(theta), np.sin(theta)
    return p * np.outer(phi, phi) + (1 - p) * np.outer(chi, chi)

psi = [0.6, 0.3, 0.1]                                          # E_1 = 0.4, E_2 = 0.1

result = locc_conversion(psi, target(0.8, np.pi / 4), (3, 3), k=2, m=4)
result.verdict      # 'impossible'
result.value        # 0.0437          s - excess > 0 is the certificate
result.monotones    # [0.4, 0.1]      E_j(psi)
result.weights      # [0.614, 0.386]  t_j: both inequalities are needed
result.polynomials  # (P_1, P_2)      P_j <= E_j, from the dual

result = locc_conversion(psi, target(0.5, 0.2), (3, 3), k=3)
result.verdict        # 'possible'
result.averages       # [0.2233, 0.0369]   sum_i p_i E_j(psi_i) <= E_j(psi)
result.decomposition  # Decomposition(probabilities=..., states=..., rho_error=2e-16, ...)
```

For the second target the spectral decomposition of $\rho$ does not work (its averages are
$(0.310, 0.119)$, and $0.119 > 0.1$); the decomposition comes from the SDP solution.

The `verdict` is one of:

| verdict | meaning | certificate |
|---|---|---|
| `"impossible"` | $\psi \not\to \rho$ | `value` $> 0$, with `weights`, `polynomials` and `excess` |
| `"possible"` | $\psi \to \rho$ | `decomposition`, with its `averages` $\le$ `monotones` |
| `"inconclusive"` | neither was found | `decomposition` is the best one tried, if any |

`result.impossible` and `result.possible` are shortcuts. Raising $k$ or $m$ can only increase
$s_{k,m}$ (and so `value`, up to the small grid correction), and $k \ge 3$ is needed to extract
decompositions:

| target $\rho(p, \pi/4)$, $\psi = (0.6, 0.3, 0.1)$ | $(1,2)$ | $(2,2)$ | $(2,4)$ | $(3,4)$ |
|---|---|---|---|---|
| $p = 0.8$, `value` | $-0.054$ | $+0.026$ | $+0.044$ | $+0.045$ |
| $p = 0.6$, `value` | $-0.089$ | $-0.046$ | $-0.010$ | $-0.007$ |

For $p = 0.6$ the result stays inconclusive at these levels: the SDP cannot exclude the
conversion, and the decompositions extracted at $(3, 4)$ still violate $E_1 \le 0.4$.

For two qubits only $E_1$ matters, so $\psi \to \rho$ iff $E_1(\psi) \ge \widehat E_1(\rho)$. Here
`value` is the gap $\widehat E_1(\rho) - E_1(\psi)$, which level $(2, 2)$ computes exactly:

```python
bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
werner = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4       # roof of E_1: 0.14293

locc_conversion([0.9, 0.1], werner, (2, 2), k=2).value      # 0.04293 = 0.14293 - 0.1, impossible
locc_conversion([0.8, 0.2], werner, (2, 2), k=3).verdict    # 'possible': 0.2 >= 0.14293
```

## How it works

### Impossible: the SDP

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
search. As there, this search is numerical evidence, not a proof, unless `certify=True`, which
proves each $\epsilon_j$ with [`largest_excess`](nonpolynomial.md#the-excess-epsilon). Vidal's
monotones are linear on the sorted spectra, so this is cheap. The certificate is valid at every
level, including $k = 1$.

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

### Possible: extracting a decomposition

If the SDP does not exclude the conversion, decompositions of $\rho$ are tried, and the
Jonathan–Plenio inequalities are checked on each **exactly**, from the Schmidt coefficients of
its states:

1. the spectral decomposition of $\rho$ (cheap, and enough when $\rho$ is pure);
2. for $k \ge 3$, the decomposition extracted from the SDP solution by
   [`extract_decomposition`](../reference/decompositions.md): when the relaxation is tight its full copies
   are $\Omega_k = \sum_i p_i |\psi_i\rangle\langle\psi_i|^{\otimes k}$, which is recovered by a
   symmetric tensor decomposition and then repaired into an exact decomposition of $\rho$;
3. if that fails, the rank of the solution is lowered and the extraction repeated, up to
   `rank_iterations` times. An interior-point solver returns a solution of maximal rank, a
   mixture of all the good decompositions, which the tensor decomposition cannot separate.
   Each step minimizes $\mathrm{tr}(W\,\Omega_k)$ with $W \propto (\Omega_k + \delta)^{-1}$ at the
   previous solution, keeping $s \le s_{k,m}/2$ (any $s < 0$ will do, and the margin absorbs the
   extraction error).

A decomposition that reproduces $\rho$ (to `rho_error` $\le 10^{-8}$, in practice $10^{-15}$) and
satisfies all the inequalities proves $\psi \to \rho$. Being a decomposition of $\rho$ and
satisfying the inequalities is checked directly, so this certificate does not depend on the
quality of the SDP solution or of the tensor fit. The extraction can fail: the
relaxation may not be tight at the chosen level, or the decompositions that work may not
have linearly independent projectors, which the tensor decomposition needs. The result is
then inconclusive.

!!! tip "Reusing the relaxation"
    Pass `relaxation=Relaxation(rho, dims, k, m)` to test several initial states against the
    same target, or to compute the roofs $\widehat E_j(\rho)$ with `spectral_lower_bound` on
    the same relaxation.
