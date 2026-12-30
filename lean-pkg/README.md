# Eigenstrapping theory in Lean 4

Machine-checked proofs of the main results behind eigenstrapping. They accompany the theory note *Eigenstrapping as a group action: exactness, heterogeneity and N dimensions* (N. C. Koussis) and use the same numbering. The method itself is described in [Koussis et al. (2025)](https://doi.org/10.1162/IMAG.a.71).

The project has no `sorry` (Lean's marker for a missing proof). Every theorem depends only on Lean's three standard axioms: `propext`, `Classical.choice` and `Quot.sound`.

## What is proved

Eigenstrapping writes a map as a sum of geometric eigenmodes, scales the coefficients by the square root of the eigenvalues, and applies a random rotation within each eigengroup. The central result is:

> The surrogates are exchangeable with the observed map **if and only if** the scaled coefficients of the map are rotationally invariant within each eigengroup. The test is then exact for any statistic, any number of surrogates and any second map.

A map with this property is called *homogeneous*. Normality, a spherical surface and equal eigenvalues within a group are not needed.

| Result in the note | Lean theorem | File |
|:--|:--|:--|
| Theorem 1: the test is exact for a homogeneous map | `eigenstrapping_exact`, `exact_of_homogeneous`, `exact_random` | `Rotations`, `Exactness` |
| Theorem 1, converse: exchangeable only if homogeneous | `eigenstrapping_exchangeable_iff`, `exchangeable_iff_homogeneous` | `Rotations`, `Exactness` |
| Proposition 1: gradient energy is conserved in every group; upper bound on the change in power | `energy_conserved`, `power_ratio_le` | `Rotations` |
| Corollary 1: rotating one map is the same as rotating the other by the inverse | `inner_rotate_left` | `Rotations` |
| Corollary 2: exact in the modes of the map's own operator | `gaussian_homogeneous`, `adapted_modes_exact` | `Rotations` |
| Theorem 2: mean and variance of the null | `null_mean`, `null_variance` | `Variance` |
| Theorem 3: variance gap from shared heterogeneity, its bound, and the case of one homogeneous map | `variance_gap`, `variance_gap_sq_le`, `variance_gap_eq_zero` | `Variance` |
| Theorem 5: truncation cannot narrow the null when the second map's variance per mode is larger in the kept groups | `truncation_margin` | `Variance` |
| Theorem 7: one pair of maps cannot separate association from shared heterogeneity | `one_pair` | `OnePair` |
| Theorem 9, part 3: re-pairing replicates is exact, for a single pair | `replicates_exact` | `Exactness` |
| Proposition 3(a) and Corollary 4: a fixed histogram, and the homogeneity test, keep the test exact | `exact_of_homogeneous'` | `Exactness` |
| Proposition 5: rejection averages at most α over the rotated versions of any map | `average_power_le` | `Exactness` |
| Theorem 11: the larger of two p-values is valid if either model is right | `max_exact` | `Exactness` |
| Extra conditions for rejection never raise the false positive rate | `gate` | `Exactness` |

## What is not formalised

These are proved on paper in the note, or checked by simulation there, but not in Lean:

- the Beta law and characteristic function in Theorem 2
- the step in Corollary 1 that joins the identity to the test
- Theorem 4, Theorem 6, Theorem 8 as a combined statement, Theorem 10, and parts 1 and 2 of Theorem 9
- Propositions 2, 3(b), 4 and 6, and Corollary 3
- the eigengroup sizes in N dimensions

A successful build shows that the stated theorems follow from their assumptions. It does not show that a given brain map meets those assumptions. That is an empirical question, which `SurfaceEigenstrapping.homogeneity_test` in the Python package is there to help with.

## Building

You need [elan](https://github.com/leanprover/elan), the Lean version manager, and several GB of disk space for [Mathlib](https://github.com/leanprover-community/mathlib4). From this folder:

```bash
lake update              # fetch Mathlib v4.37.1 and its dependencies
lake exe cache get       # download compiled Mathlib files
lake build               # check every proof
lake env lean Axioms.lean  # list the axioms each theorem uses
```

The build succeeds if `lake build` finishes without errors.

## Files

- `EigenstrappingTheory/Exactness.lean`: exchangeability, rank tests and combined p-values, for any compact group acting on maps
- `EigenstrappingTheory/Rotations.lean`: the resampling step itself, with Haar rotations within eigengroups (±1 for groups with one mode)
- `EigenstrappingTheory/OnePair.lean`: what a single pair of maps cannot show
- `EigenstrappingTheory/Variance.lean`: variance of the null, shared heterogeneity and truncation
- `Axioms.lean`: prints the axioms used

## Licence

[CC BY-NC 4.0](../LICENSE), like the rest of the repository.
