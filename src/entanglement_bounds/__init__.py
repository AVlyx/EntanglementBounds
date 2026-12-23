r"""Lower bounds on entanglement measures of mixed states, from a semidefinite programming
hierarchy over the entanglement spectra of their decompositions.

Every pure-state entanglement measure is a function of the entanglement spectrum
$\alpha = \mathrm{spec}\,\rho_A$. For mixed states the corresponding measure is the
convex roof

$$
\widehat F(\rho) = \min_{\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|}\ \sum_i p_i\, F(\alpha(\psi_i)),
$$

an optimization over all decompositions of $\rho$. This package computes lower bounds on
$\widehat F(\rho)$ that converge to it, with the method of

> A. Van Cleemput, O. Gühne and A. Rico, *Entanglement measures and LOCC conversion
> criteria from Schur–Weyl duality*, [arXiv:2610.37785](https://arxiv.org/abs/2610.37785).

The main entry points:

* `polynomial_lower_bound` and `Relaxation`: the SDP hierarchy for any symmetric
  polynomial of the spectrum, written in the Schur basis with `SymmetricPolynomial` (from schur-weyl);
* `spectral_lower_bound`: non-polynomial functions such as the entanglement entropy
  (giving the entanglement of formation) or Vidal's monotones;
* `largest_excess`: the excess $\epsilon = \max_\alpha (P - F)$ of a polynomial over a function,
  found by search or proven for concave $F$;
* `roof_upper_bound`: upper bounds on convex roofs, by gradient descent over decompositions;
* `locc_conversion`: certificates that a pure state can or cannot be converted into a
  mixed state by LOCC;
* `extract_decomposition`, `decompose_tensor_power`, `reduce_rank` and `repair_decomposition`:
  decompositions of $\rho$ extracted from the SDP solution (or any tensor power);
* `QICS`: a cvxpy interface to the interior-point solver used by default.

```python
import numpy as np
from entanglement_bounds import entanglement_entropy, linear_entropy, polynomial_lower_bound, spectral_lower_bound

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4      # a two-qubit Werner state

polynomial_lower_bound(rho, (2, 2), linear_entropy(), k=2)                     # 0.245
spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4).value       # 0.5218
```

The representation theory (isotypic projectors, the Schur transform, characters, Kostka
numbers, Schur polynomials and the `SymmetricPolynomial` class) comes from [schur-weyl](https://github.com/AVlyx/schur-weyl).
"""

from importlib.metadata import version as _version

from .decompositions import (
    Decomposition,
    decompose_tensor_power,
    extract_decomposition,
    reduce_rank,
    repair_decomposition,
)
from .excess import Excess, largest_excess
from .functions import entanglement_entropy, renyi_entropy, vidal_monotone
from .locc import LOCCResult, locc_conversion
from .polynomials import (
    SymmetricPolynomial,
    elementary_symmetric,
    linear_entropy,
    power_sum,
    schmidt_witness,
)
from .relaxation import BoundResult, Relaxation, polynomial_lower_bound
from .solvers import QICS, default_solver
from .spectral import SpectralBound, spectral_lower_bound
from .upper import UpperBound, roof_upper_bound

__version__ = _version("entanglement-bounds")  # written only in pyproject.toml

__all__ = [
    "BoundResult",
    "Decomposition",
    "Excess",
    "LOCCResult",
    "QICS",
    "Relaxation",
    "SpectralBound",
    "SymmetricPolynomial",
    "UpperBound",
    "decompose_tensor_power",
    "default_solver",
    "elementary_symmetric",
    "entanglement_entropy",
    "extract_decomposition",
    "largest_excess",
    "linear_entropy",
    "locc_conversion",
    "polynomial_lower_bound",
    "power_sum",
    "reduce_rank",
    "renyi_entropy",
    "repair_decomposition",
    "roof_upper_bound",
    "schmidt_witness",
    "spectral_lower_bound",
    "vidal_monotone",
]
