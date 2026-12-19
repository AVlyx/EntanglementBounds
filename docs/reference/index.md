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

## Polynomials

| | |
|---|---|
| [`SchurPolynomial`](polynomials.md#entanglement_bounds.polynomials.SchurPolynomial) | Symmetric polynomials in the Schur basis, and their observables. |
| [`linear_entropy`](polynomials.md#entanglement_bounds.polynomials.linear_entropy) | $1 - \sum_i \alpha_i^2$. |
| [`power_sum`](polynomials.md#entanglement_bounds.polynomials.power_sum) | $p_n = \sum_i \alpha_i^n$. |
| [`elementary_symmetric`](polynomials.md#entanglement_bounds.polynomials.elementary_symmetric) | $e_n$, the Schur polynomial of a single column. |
| [`schmidt_witness`](polynomials.md#entanglement_bounds.polynomials.schmidt_witness) | $e_{r+1}$, whose roof certifies Schmidt number $> r$. |
| [`schur_values`](polynomials.md#entanglement_bounds.polynomials.schur_values) | Schur polynomials evaluated at many spectra at once. |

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
