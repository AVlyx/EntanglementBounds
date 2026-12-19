r"""Common non-polynomial functions of the entanglement spectrum, for `spectral_lower_bound`.

Each function takes the spectrum $\alpha$ of $\rho_A$ as a 1-d array (non-negative,
summing to 1, any order) and returns a float. Their convex roofs are the usual
entanglement measures:

| function | convex roof |
|---|---|
| `entanglement_entropy` | entanglement of formation $E_F$ |
| `vidal_monotone(j)` | Vidal's monotone $E_j$, which decide pure-to-mixed LOCC conversion |
| `renyi_entropy(q)` | Rényi entanglement of formation (concave for $0 < q \le 1$) |
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def entanglement_entropy(spectrum, base: float = 2.0) -> float:
    r"""The von Neumann entropy $-\sum_i \alpha_i \log \alpha_i$, in bits by default.

    Examples:
        >>> entanglement_entropy([0.5, 0.5])
        1.0
        >>> entanglement_entropy([1.0, 0.0])
        0.0
    """
    a = np.asarray(spectrum, dtype=float)
    a = a[a > 0]
    return float(-np.sum(a * np.log(a)) / math.log(base)) + 0.0  # + 0.0 turns -0.0 into 0.0


def vidal_monotone(j: int) -> Callable[[np.ndarray], float]:
    r"""$E_j(\alpha) = 1 - \sum_{i \le j} \alpha_i^\downarrow$, the sum of all but the $j$ largest Schmidt coefficients.

    By Nielsen's theorem, $\psi \to \phi$ by LOCC iff $E_j(\psi) \ge E_j(\phi)$ for all $j$.

    Examples:
        >>> E1 = vidal_monotone(1)
        >>> E1([0.2, 0.7, 0.1])
        0.30000000000000004
    """
    if j < 1:
        raise ValueError("j must be at least 1.")

    def E(spectrum) -> float:
        a = np.sort(np.asarray(spectrum, dtype=float))[::-1]
        return float(1.0 - a[:j].sum())

    E.__name__ = f"vidal_monotone_{j}"
    return E


def renyi_entropy(q: float, base: float = 2.0) -> Callable[[np.ndarray], float]:
    r"""The Rényi entropy $\frac{1}{1-q} \log \sum_i \alpha_i^q$ (the von Neumann entropy at $q = 1$).

    Examples:
        >>> round(renyi_entropy(2)([0.5, 0.5]), 12)
        1.0
    """
    if q == 1:
        return lambda spectrum: entanglement_entropy(spectrum, base)

    def S(spectrum) -> float:
        a = np.asarray(spectrum, dtype=float)
        a = a[a > 0]
        return float(math.log(np.sum(a**q)) / ((1 - q) * math.log(base)))

    S.__name__ = f"renyi_entropy_{q}"
    return S
