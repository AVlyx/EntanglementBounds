# Schmidt number

The **Schmidt number** of $\rho$ is the smallest $r$ such that $\rho$ has a decomposition into
pure states of Schmidt rank at most $r$. It measures the dimensionality of entanglement:
separable states have Schmidt number 1.

The Schur basis detects it directly. A Schur polynomial vanishes on spectra with fewer
nonzero entries than its number of rows, and the elementary symmetric polynomial
$e_{r+1} = s_{(1^{r+1})}$ is strictly positive exactly on spectra with more than $r$ nonzero
entries. So

$$
\widehat{e_{r+1}}(\rho) > 0 \iff \text{every decomposition of } \rho \text{ contains a state of Schmidt rank} > r,
$$

and a strictly positive lower bound from the SDP **certifies Schmidt number at least $r + 1$**
(the Observation in Sec. IV of the paper). `schmidt_witness(r, degree)` is $e_{r+1}$,
homogenized to a given degree.

## Example: isotropic states

The isotropic state $\rho_F = F\,|\phi^+\rangle\langle\phi^+| + (1-F)\,\frac{\mathbb{1} - |\phi^+\rangle\langle\phi^+|}{d^2-1}$
on $\mathbb{C}^3\otimes\mathbb{C}^3$ has Schmidt number 3 exactly when $F > 2/3$.

```python
import numpy as np
from entanglement_bounds import polynomial_lower_bound, schmidt_witness

d = 3
phi = np.eye(d).reshape(-1) / np.sqrt(d)
P = np.outer(phi, phi)

for F in [0.5, 0.75, 0.9]:
    rho = F * P + (1 - F) * (np.eye(d * d) - P) / (d * d - 1)
    print(F, polynomial_lower_bound(rho, (3, 3), schmidt_witness(2), k=2, m=3))
```

```text
0.5   -1.9e-09     no certificate (and indeed the Schmidt number is 2)
0.75   0.0014031   Schmidt number 3 certified
0.9    0.0137398   Schmidt number 3 certified
```

Each line takes about 45 seconds: these states have full rank 9, the worst case for the
reductions. Numbers of the order of the solver tolerance ($10^{-8}$) are zero; only a bound
well above it is a certificate.

## Bounding the roof of $e_2$

For $r = 1$, $\widehat{e_2} > 0$ certifies entanglement. Since $e_2 = \frac12(1 - \sum_i\alpha_i^2)$, its
roof is half the roof of the linear entropy, so any bound on one gives a bound on the other.
For two qubits $\widehat{e_2} = C^2/4$, with $C$ the concurrence.
