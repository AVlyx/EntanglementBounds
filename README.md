# entanglement-bounds

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25543565.svg)](https://doi.org/10.5281/zenodo.25543565)

Converging lower bounds on entanglement measures of mixed states, from a semidefinite
programming hierarchy over the entanglement spectra of their decompositions.

This is the reference implementation of

> A. Van Cleemput, O. Gühne and A. Rico, *Entanglement measures and LOCC conversion criteria
> from Schur–Weyl duality*, [arXiv:2610.37785](https://arxiv.org/abs/2610.37785) (2026).

**Documentation:** https://avlyx.github.io/EntanglementBounds/

## What it does

Every pure-state entanglement measure is a function $F$ of the entanglement spectrum, and is
extended to mixed states by the convex roof, a minimization over all decompositions of the
state. This package bounds the convex roof from below:

- for **symmetric polynomials** of the spectrum, written in the Schur basis, with the SDP
  hierarchy of the paper (full and simplified), reduced by all its symmetries;
- for **any symmetric function**, such as the entropy (entanglement of formation), Rényi
  entropies or Vidal's monotones, by optimizing over polynomials below the function;
- for the **Schmidt number**, through the roof of elementary symmetric polynomials.

The excess $\epsilon = \max (P - F)$ of the polynomials over the functions they bound can be
**proven** rather than only searched for (for concave $F$), so that the bounds are proofs. Convex
roofs are also bounded from **above**, by explicit decompositions found by HJW gradient descent
or extracted from the SDP solution (with rank reduction).

It also decides whether a pure state **can be converted into a mixed state by LOCC**: impossible,
certified by the joint SDP over all of Vidal's monotones, or possible, certified by a
decomposition of the target extracted from the SDP solution.

The SDPs are written with [cvxpy](https://www.cvxpy.org) and solved by default with
[QICS](https://github.com/kerry-he/qics) (or MOSEK when it is installed). The representation
theory comes from [schur-weyl](https://github.com/AVlyx/schur-weyl).

## Installation

```bash
pip install entanglement-bounds
```

Python ≥ 3.11. This needs `schur-weyl` ≥ 1.1.1.

## Example

```python
import numpy as np
from entanglement_bounds import entanglement_entropy, linear_entropy, polynomial_lower_bound, spectral_lower_bound

bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
rho = 0.8 * np.outer(bell, bell) + 0.2 * np.eye(4) / 4      # a two-qubit Werner state

polynomial_lower_bound(rho, (2, 2), linear_entropy(), k=2)
# 0.24499999...   the exact roof of the linear entropy, C^2 / 2

spectral_lower_bound(rho, (2, 2), entanglement_entropy, k=2, m=4).value
# 0.52176698...   a lower bound on the entanglement of formation (exactly 0.5919)
```

## Development

```bash
pip install -e ".[dev]"
pytest                  # fast tests (about a minute)
pytest -m slow          # brute-force cross-checks (several minutes)
ruff check . && ruff format --check src tests
```

The documentation is built with [zensical](https://zensical.org):

```bash
pip install -e ".[docs]"
zensical serve
```

## Citing

```bibtex
@misc{VanCleemput2026entanglement,
  title         = {Entanglement measures and {LOCC} conversion criteria from {Schur}--{Weyl} duality},
  author        = {Van Cleemput, Anton and G{\"u}hne, Otfried and Rico, Albert},
  year          = {2026},
  eprint        = {2610.37785},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2610.37785},
}
```

The code is archived on Zenodo. To cite the exact version you used, take its DOI from
[the Zenodo record](https://doi.org/10.5281/zenodo.25543565), which always leads to the latest version; for v0.1.0:

```bibtex
@software{VanCleemput2026entanglementbounds,
  title     = {entanglement-bounds},
  author    = {Van Cleemput, Anton and G{\"u}hne, Otfried and Rico, Albert},
  year      = {2026},
  version   = {v0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25543566},
}
```

## License

MIT, see [LICENSE](https://github.com/AVlyx/EntanglementBounds/blob/main/LICENSE).
