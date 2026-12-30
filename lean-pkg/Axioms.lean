import EigenstrappingTheory

/-! Prints the axioms behind each main theorem. Run with `lake env lean Axioms.lean`. -/

open Eigenstrapping

#print axioms exact_of_exchangeable
#print axioms exact_of_homogeneous'
#print axioms exact_of_homogeneous
#print axioms exchangeable_iff_homogeneous
#print axioms exact_random
#print axioms exact_random'
#print axioms max_exact
#print axioms gate
#print axioms average_power_le
#print axioms replicates_exact
#print axioms eigenstrapping_exact
#print axioms eigenstrapping_exchangeable_iff
#print axioms energy_conserved
#print axioms power_ratio_le
#print axioms inner_rotate_left
#print axioms adapted_modes_exact
#print axioms one_pair
#print axioms null_mean
#print axioms null_variance
#print axioms variance_gap
#print axioms variance_gap_sq_le
#print axioms variance_gap_eq_zero
#print axioms truncation_margin
