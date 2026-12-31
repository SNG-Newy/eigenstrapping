import EigenstrappingTheory

/-! Prints the axioms behind each theorem. Run with `lake env lean Axioms.lean`. -/

open Eigenstrapping

-- Exactness
#print axioms exact_of_exchangeable
#print axioms exchangeable_of_homogeneous
#print axioms homogeneous_rotated
#print axioms homogeneous_of_exchangeable
#print axioms exchangeable_iff_homogeneous
#print axioms exact_of_homogeneous'
#print axioms exact_of_homogeneous
#print axioms exact_random
#print axioms exact_random'
#print axioms max_exact
#print axioms gate
#print axioms average_power_le
#print axioms replicates_exact

-- Rotations
#print axioms eigenstrapping_exact
#print axioms eigenstrapping_exchangeable_iff
#print axioms energy_conserved
#print axioms power_ratio_le
#print axioms inner_rotate_left
#print axioms gaussian_homogeneous
#print axioms adapted_modes_exact

-- OnePair
#print axioms one_pair

-- Variance
#print axioms null_mean
#print axioms null_variance
#print axioms variance_gap
#print axioms variance_gap_sq_le
#print axioms variance_gap_eq_zero
#print axioms truncation_margin

-- Corollaries
#print axioms same_null
#print axioms either_map_exact
#print axioms corr_same_null
#print axioms corr_either_map_exact
#print axioms power_ratio_ge
#print axioms metric_modes_exact
#print axioms metric_modes_gap
#print axioms null_variance_corr
#print axioms truncation_ratio
#print axioms one_le_truncation_ratio
#print axioms one_le_truncation_ratio_of_antitone
#print axioms truncation_covers
#print axioms max_exact_family
#print axioms remap_perm
#print axioms remap_mono
#print axioms remap_moments
#print axioms remap_exact

-- Size
#print axioms size_of_exchangeable
#print axioms size_of_homogeneous
#print axioms either_map_size

-- Beta
#print axioms law_dot
#print axioms null_law
#print axioms charFun_tLaw
#print axioms charFun_tLaw_bessel
#print axioms charFun_null
#print axioms charFun_null_bessel

-- Isserlis
#print axioms isserlis

-- Association
#print axioms mean_decomposition
#print axioms second_decomposition
#print axioms surrogate_decomposition

-- HomogeneousMaps
#print axioms homogeneous_iff_rotInvariant
#print axioms RotInvariant.mean
#print axioms secondMoment_of_rotInvariant
#print axioms RotInvariant.perp
#print axioms gaussian_ext
#print axioms gaussian_rotInvariant_iff

-- Separation
#print axioms association_size
#print axioms confusion
#print axioms one_map_enough
#print axioms excess_of_homogeneous
#print axioms replicate_mean
#print axioms replicate_second
#print axioms robust_iff

-- Comparison
#print axioms surrogate_gap
#print axioms surrogate_gap_eq_zero_iff
#print axioms signs_homogeneous
#print axioms sign_flip_exact
#print axioms mean_moment
#print axioms flip_moment
#print axioms subject_flip_limit

-- Operators
#print axioms stiffness_conformal
#print axioms stiffness_scale
#print axioms mass_scale
#print axioms modes_scale
#print axioms resample_scale
#print axioms diagGaussian_homogeneous_iff
#print axioms rescaling_exponent
#print axioms rescaling_exponent_iff
#print axioms hasExponent_symbol
#print axioms spectral_exponent_unique
#print axioms groupSize_one
#print axioms groupSize_two
#print axioms groupSize_three
#print axioms spread_le

-- GaussianFamily
#print axioms ExpFamily.hasFPowerSeries
#print axioms ExpFamily.analyticAt
#print axioms ExpFamily.fderiv_eq
#print axioms gaussCov_density
#print axioms gaussCov_tilt
#print axioms gaussCov_moments
#print axioms posDef_perturb
#print axioms pair_expFamily
#print axioms pair_ratio
#print axioms pair_analytic
#print axioms gauss_hasDerivAt

-- Division
#print axioms analytic_division
#print axioms divisible_of_zero_on_axes

-- Onset
#print axioms ip_no_atoms
#print axioms corr_no_atoms
#print axioms corr_either_map_size
#print axioms gauss_no_atoms
#print axioms fpr_eq_of_homogeneous
#print axioms second_order_onset
#print axioms onset_isBigO

-- Power
#print axioms power_hasDerivAt
#print axioms locally_most_powerful
#print axioms locally_most_powerful_level
#print axioms quad_pairCov
#print axioms logLik_hasDerivAt
#print axioms null_corr_mean
#print axioms null_corr_sq
#print axioms null_corr_sq_pair
