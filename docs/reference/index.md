# API reference

Everything below is importable from the top-level package, `from entanglement_bounds import ...`.

## Bounds

| | |
|---|---|
| [`polynomial_lower_bound`](relaxation.md#entanglement_bounds.relaxation.polynomial_lower_bound) | Lower bound on the convex roof of a symmetric polynomial of the spectrum. |
| [`Relaxation`](relaxation.md#entanglement_bounds.relaxation.Relaxation) | The reduced SDP relaxation of one state at one level, to reuse or extend. |
| [`BoundResult`](relaxation.md#entanglement_bounds.relaxation.BoundResult) | Value, solver status and cvxpy problem of one bound. |
| [`spectral_lower_bound`](spectral.md#entanglement_bounds.spectral.spectral_lower_bound) | Lower bound on the convex roof of any symmetric function of the spectrum. |
| [`SpectralBound`](spectral.md#entanglement_bounds.spectral.SpectralBound) | Value, polynomial and diagnostics of a spectral bound. |
| [`largest_excess`](excess.md#entanglement_bounds.excess.largest_excess) | The excess $\epsilon = \max_\alpha (P - F)$ of a polynomial over a function, searched or proven. |
| [`Excess`](excess.md#entanglement_bounds.excess.Excess) | The excess found, where, and its certified bound. |
| [`roof_upper_bound`](upper.md#entanglement_bounds.upper.roof_upper_bound) | Upper bound on a convex roof, by HJW gradient descent over decompositions. |
| [`UpperBound`](upper.md#entanglement_bounds.upper.UpperBound) | Value and decomposition of an upper bound. |
| [`locc_conversion`](locc.md#entanglement_bounds.locc.locc_conversion) | Whether a pure state converts into a mixed state by LOCC: impossible, possible or inconclusive. |
| [`LOCCResult`](locc.md#entanglement_bounds.locc.LOCCResult) | Verdict, certificates and diagnostics of the LOCC test. |
| [`extract_decomposition`](decompositions.md#entanglement_bounds.decompositions.extract_decomposition) | A decomposition of $\rho$ extracted from a solved relaxation ($k \ge 3$). |
| [`decompose_tensor_power`](decompositions.md#entanglement_bounds.decompositions.decompose_tensor_power) | A decomposition of $\rho$ from any operator $\Omega \approx \sum_i p_i \psi_i^{\otimes k}$. |
| [`reduce_rank`](decompositions.md#entanglement_bounds.decompositions.reduce_rank) | Lower the rank of a solved relaxation, keeping it optimal, so that extraction works. |
| [`repair_decomposition`](decompositions.md#entanglement_bounds.decompositions.repair_decomposition) | Turn an approximate decomposition of $\rho$ into an exact one. |
| [`Decomposition`](decompositions.md#entanglement_bounds.decompositions.Decomposition) | Weights, states and errors of a decomposition. |

## Polynomials

| | |
|---|---|
| [`SymmetricPolynomial`](https://avlyx.github.io/schur-weyl/reference/symmetric_polynomial/) | Symmetric polynomials in the Schur basis, and their observables (from schur-weyl, re-exported). |
| [`linear_entropy`](polynomials.md#entanglement_bounds.polynomials.linear_entropy) | $1 - \sum_i \alpha_i^2$. |
| [`power_sum`](polynomials.md#entanglement_bounds.polynomials.power_sum) | $p_n = \sum_i \alpha_i^n$. |
| [`elementary_symmetric`](polynomials.md#entanglement_bounds.polynomials.elementary_symmetric) | $e_n$, the Schur polynomial of a single column. |
| [`schmidt_witness`](polynomials.md#entanglement_bounds.polynomials.schmidt_witness) | $e_{r+1}$, whose roof certifies Schmidt number $> r$. |

## Functions of the spectrum

| | |
|---|---|
| [`entanglement_entropy`](functions.md#entanglement_bounds.functions.entanglement_entropy) | Von Neumann entropy; its roof is the entanglement of formation. |
| [`renyi_entropy`](functions.md#entanglement_bounds.functions.renyi_entropy) | Rényi entropy of order $q$. |
| [`vidal_monotone`](functions.md#entanglement_bounds.functions.vidal_monotone) | Vidal's monotone $E_j$, the tail of the sorted spectrum. |

## Solvers

| | |
|---|---|
| [`default_solver`](solvers.md#entanglement_bounds.solvers.default_solver) | MOSEK if installed, otherwise QICS. |
| [`QICS`](solvers.md#entanglement_bounds.solvers.QICS) | A cvxpy interface to the QICS interior-point solver. |
