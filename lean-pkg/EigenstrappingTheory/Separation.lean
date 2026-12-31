import EigenstrappingTheory.HomogeneousMaps
import EigenstrappingTheory.OnePair

/-!
# Separating shared heterogeneity from association

* `association_size`, `confusion` : the size of the confusion, equation (4).
* `one_map_enough`, `excess_of_homogeneous` : Theorem 8.
* `replicate_mean`, `replicate_second` : Theorem 9, parts 1 and 2. Part 3 is `replicates_exact`.
* `robust_iff` : equation (5).
-/

open MeasureTheory ProbabilityTheory Matrix Finset

namespace Eigenstrapping

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

/-- The part of `𝔼 T²` that is due to association. -/
noncomputable def association (J : Measure (Vec n × Vec n)) [DecidableEq κ] : ℝ :=
  (crossMoment J).trace ^ 2 + (crossMoment J * crossMoment J).trace

variable [DecidableEq κ]

/-- The part of `𝔼 T²` that is due to autocorrelation. -/
noncomputable def autocorrelation (A B : Matrix (Idx n) (Idx n) ℝ) : ℝ :=
  ∑ j, groupTrace A j * groupTrace B j / n j

/-- The part of `𝔼 T²` that is due to shared heterogeneity. -/
noncomputable def sharedHet (A B : Matrix (Idx n) (Idx n) ℝ) : ℝ :=
  frob (A - homPart A) (B - homPart B)

lemma frob_split (A B : Matrix (Idx n) (Idx n) ℝ) :
    frob A B = autocorrelation A B + sharedHet A B := by
  rw [autocorrelation, sharedHet, ← frob_gap]; ring

/-! ### The size of the confusion -/

section Confusion

/-- From two independent copies `(y, ξ)` in the original coordinates, the scaled coefficients of
`y` and of `z = ρ y + √(1 - ρ²) ξ`. -/
noncomputable def pairL (d : (j : κ) → Fin (n j) → ℝ) (ρ : ℝ) :
    Vec n × Vec n →L[ℝ] Vec n × Vec n :=
  LinearMap.toContinuousLinearMap
    { toFun := fun p => (fun j i => d j i * p.1 j i,
        fun j i => (d j i)⁻¹ * (ρ * p.1 j i + √(1 - ρ ^ 2) * p.2 j i))
      map_add' := fun p q => by
        ext j i <;> simp <;> ring
      map_smul' := fun c p => by
        ext j i <;> simp <;> ring }

omit [DecidableEq κ] in
@[simp] lemma pairL_fst (d : (j : κ) → Fin (n j) → ℝ) (ρ : ℝ) (p : Vec n × Vec n) (j : κ)
    (i : Fin (n j)) : (pairL d ρ p).1 j i = d j i * p.1 j i := rfl

omit [DecidableEq κ] in
@[simp] lemma pairL_snd (d : (j : κ) → Fin (n j) → ℝ) (ρ : ℝ) (p : Vec n × Vec n) (j : κ)
    (i : Fin (n j)) :
    (pairL d ρ p).2 j i = (d j i)⁻¹ * (ρ * p.1 j i + √(1 - ρ ^ 2) * p.2 j i) := rfl

/-- The joint law of the scaled coefficients in the model of Section 2.7. It is Gaussian when the
law of `y` is. -/
noncomputable def pairLaw (ν : Measure (Vec n)) (d : (j : κ) → Fin (n j) → ℝ) (ρ : ℝ) :
    Measure (Vec n × Vec n) := (ν.prod ν).map (pairL d ρ)

omit [DecidableEq κ] in
instance (ν : Measure (Vec n)) [IsGaussian ν] (d : (j : κ) → Fin (n j) → ℝ) (ρ : ℝ) :
    IsGaussian (pairLaw ν d ρ) := by unfold pairLaw; infer_instance

variable (ν : Measure (Vec n)) [IsGaussian ν] (d : (j : κ) → Fin (n j) → ℝ) (ρ : ℝ)

omit [DecidableEq κ] in
lemma pairLaw_mean (h0 : ∫ u, u ∂ν = 0) : ∫ p, p ∂(pairLaw ν d ρ) = 0 := by
  unfold pairLaw
  have hi := integral_map (μ := ν.prod ν) (f := fun p : Vec n × Vec n => p)
    (pairL d ρ).continuous.measurable.aemeasurable aestronglyMeasurable_id
  have hg : IsGaussian (ν.prod ν) := inferInstance
  have h1 := (pairL d ρ).integral_comp_comm (μ := ν.prod ν) (φ := fun p => p)
    (IsGaussian.integrable_id (μ := ν.prod ν))
  have h2 : ∫ p : Vec n × Vec n, p ∂(ν.prod ν) = 0 := by
    have i0 : Integrable (fun p : Vec n × Vec n => p) (ν.prod ν) := IsGaussian.integrable_id
    refine Prod.ext ?_ ?_
    · have := (ContinuousLinearMap.fst ℝ (Vec n) (Vec n)).integral_comp_comm i0
      simp only [ContinuousLinearMap.coe_fst'] at this
      rw [← this, integral_fun_fst (μ := ν) (ν := ν) fun u => u]; simp [h0]
    · have := (ContinuousLinearMap.snd ℝ (Vec n) (Vec n)).integral_comp_comm i0
      simp only [ContinuousLinearMap.coe_snd'] at this
      rw [← this, integral_fun_snd (μ := ν) (ν := ν) fun u => u]; simp [h0]
  rw [hi, h1, h2, map_zero]

omit [DecidableEq κ] in
/-- Second moments of two independent zero-mean copies. -/
lemma indep_moments (h0 : ∫ u, u ∂ν = 0) (a b : Idx n) :
    ∫ p : Vec n × Vec n, p.1 a.1 a.2 * p.1 b.1 b.2 ∂(ν.prod ν) = secondMoment ν a b
    ∧ ∫ p : Vec n × Vec n, p.2 a.1 a.2 * p.2 b.1 b.2 ∂(ν.prod ν) = secondMoment ν a b
    ∧ ∫ p : Vec n × Vec n, p.1 a.1 a.2 * p.2 b.1 b.2 ∂(ν.prod ν) = 0 := by
  have hz : ∀ a : Idx n, ∫ u : Vec n, u a.1 a.2 ∂ν = 0 := fun a => by
    have := IsGaussian.integral_dual (μ := ν) (coordL a)
    simpa [h0] using this
  refine ⟨?_, ?_, ?_⟩
  · rw [integral_fun_fst (μ := ν) (ν := ν) fun u => u a.1 a.2 * u b.1 b.2]; simp; rfl
  · rw [integral_fun_snd (μ := ν) (ν := ν) fun u => u a.1 a.2 * u b.1 b.2]; simp; rfl
  · rw [integral_prod_mul (μ := ν) (ν := ν) (fun u => u a.1 a.2) fun u => u b.1 b.2, hz, zero_mul]

omit [DecidableEq κ] in
lemma pair_integrable (a b : Idx n) :
    Integrable (fun p : Vec n × Vec n => p.1 a.1 a.2 * p.1 b.1 b.2) (ν.prod ν)
    ∧ Integrable (fun p : Vec n × Vec n => p.2 a.1 a.2 * p.2 b.1 b.2) (ν.prod ν)
    ∧ Integrable (fun p : Vec n × Vec n => p.1 a.1 a.2 * p.2 b.1 b.2) (ν.prod ν) :=
  ⟨integrable_two (ν.prod ν) (fstL a) (fstL b), integrable_two (ν.prod ν) (sndL a) (sndL b),
    integrable_two (ν.prod ν) (fstL a) (sndL b)⟩

omit [DecidableEq κ] in
lemma pairLaw_cross (h0 : ∫ u, u ∂ν = 0) (a b : Idx n) :
    crossMoment (pairLaw ν d ρ) a b = ρ * d a.1 a.2 * (d b.1 b.2)⁻¹ * secondMoment ν a b := by
  have h1 : crossMoment (pairLaw ν d ρ) a b
      = ∫ p, fstL a (pairL d ρ p) * sndL b (pairL d ρ p) ∂(ν.prod ν) :=
    integral_map (pairL d ρ).continuous.measurable.aemeasurable
      ((fstL a).continuous.mul (sndL b).continuous).measurable.aestronglyMeasurable
  have e : ∀ p : Vec n × Vec n, fstL a (pairL d ρ p) * sndL b (pairL d ρ p)
      = ρ * d a.1 a.2 * (d b.1 b.2)⁻¹ * (p.1 a.1 a.2 * p.1 b.1 b.2)
        + √(1 - ρ ^ 2) * d a.1 a.2 * (d b.1 b.2)⁻¹ * (p.1 a.1 a.2 * p.2 b.1 b.2) := fun p => by
    simp; ring
  obtain ⟨m1, -, m3⟩ := indep_moments ν h0 a b
  obtain ⟨i1, -, i3⟩ := pair_integrable ν a b
  rw [h1]
  simp only [e]
  rw [integral_add (i1.const_mul _) (i3.const_mul _), integral_const_mul, integral_const_mul, m1, m3]
  ring

omit [DecidableEq κ] in
lemma pairLaw_fst (h0 : ∫ u, u ∂ν = 0) (a b : Idx n) :
    secondMoment ((pairLaw ν d ρ).map Prod.fst) a b
      = d a.1 a.2 * d b.1 b.2 * secondMoment ν a b := by
  have h1 : ∫ p, fstL a p * fstL b p ∂(pairLaw ν d ρ)
      = ∫ p, fstL a (pairL d ρ p) * fstL b (pairL d ρ p) ∂(ν.prod ν) :=
    integral_map (pairL d ρ).continuous.measurable.aemeasurable
      ((fstL a).continuous.mul (fstL b).continuous).measurable.aestronglyMeasurable
  have e : ∀ p : Vec n × Vec n, fstL a (pairL d ρ p) * fstL b (pairL d ρ p)
      = d a.1 a.2 * d b.1 b.2 * (p.1 a.1 a.2 * p.1 b.1 b.2) := fun p => by simp; ring
  rw [secondMoment_fst, h1]
  simp only [e]
  rw [integral_const_mul, (indep_moments ν h0 a b).1]

omit [DecidableEq κ] in
lemma pairLaw_snd (h0 : ∫ u, u ∂ν = 0) (hρ : ρ ^ 2 ≤ 1) (a b : Idx n) :
    secondMoment ((pairLaw ν d ρ).map Prod.snd) a b
      = (d a.1 a.2)⁻¹ * (d b.1 b.2)⁻¹ * secondMoment ν a b := by
  have h1 : ∫ p, sndL a p * sndL b p ∂(pairLaw ν d ρ)
      = ∫ p, sndL a (pairL d ρ p) * sndL b (pairL d ρ p) ∂(ν.prod ν) :=
    integral_map (pairL d ρ).continuous.measurable.aemeasurable
      ((sndL a).continuous.mul (sndL b).continuous).measurable.aestronglyMeasurable
  have hs : √(1 - ρ ^ 2) * √(1 - ρ ^ 2) = 1 - ρ ^ 2 := Real.mul_self_sqrt (by linarith)
  set c := (d a.1 a.2)⁻¹ * (d b.1 b.2)⁻¹ with hc
  set r := √(1 - ρ ^ 2)
  have e : ∀ p : Vec n × Vec n, sndL a (pairL d ρ p) * sndL b (pairL d ρ p)
      = c * ρ ^ 2 * (p.1 a.1 a.2 * p.1 b.1 b.2) + c * (r * r) * (p.2 a.1 a.2 * p.2 b.1 b.2)
        + (c * (ρ * r) * (p.1 a.1 a.2 * p.2 b.1 b.2)
          + c * (ρ * r) * (p.1 b.1 b.2 * p.2 a.1 a.2)) := fun p => by
    simp only [sndL_apply, pairL_snd]; ring
  obtain ⟨m1, m2, m3⟩ := indep_moments ν h0 a b
  obtain ⟨-, -, m4⟩ := indep_moments ν h0 b a
  obtain ⟨i1, i2, i3⟩ := pair_integrable ν a b
  obtain ⟨-, -, i4⟩ := pair_integrable ν b a
  rw [secondMoment_snd, h1]
  simp only [e]
  have j1 : Integrable (fun p : Vec n × Vec n => c * ρ ^ 2 * (p.1 a.1 a.2 * p.1 b.1 b.2)
      + c * (r * r) * (p.2 a.1 a.2 * p.2 b.1 b.2)) (ν.prod ν) :=
    (i1.const_mul _).add (i2.const_mul _)
  have j2 : Integrable (fun p : Vec n × Vec n => c * (ρ * r) * (p.1 a.1 a.2 * p.2 b.1 b.2)
      + c * (ρ * r) * (p.1 b.1 b.2 * p.2 a.1 a.2)) (ν.prod ν) :=
    (i3.const_mul _).add (i4.const_mul _)
  rw [integral_add j1 j2,
    integral_add (i1.const_mul _) (i2.const_mul _), integral_add (i3.const_mul _) (i4.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul, m1, m2, m3, m4,
    hs]
  ring

/-- The effective number of samples `N = (tr C)² / tr C²`. -/
noncomputable def effN (C : Matrix (Idx n) (Idx n) ℝ) : ℝ := C.trace ^ 2 / frob C C

/-- **Size of the confusion, first part.** An association of strength `ρ` adds
`ρ² (1 + N) (V₀ + H)` to the second moment of the statistic. The weights `d` cancel. -/
theorem association_size (h0 : ∫ u, u ∂ν = 0) (hd : ∀ j i, d j i ≠ 0) (hρ : ρ ^ 2 ≤ 1)
    (hC : frob (secondMoment ν) (secondMoment ν) ≠ 0) :
    association (pairLaw ν d ρ)
      = ρ ^ 2 * (1 + effN (secondMoment ν))
        * (autocorrelation (secondMoment ((pairLaw ν d ρ).map Prod.fst))
            (secondMoment ((pairLaw ν d ρ).map Prod.snd))
          + sharedHet (secondMoment ((pairLaw ν d ρ).map Prod.fst))
            (secondMoment ((pairLaw ν d ρ).map Prod.snd))) := by
  have hsymm : ∀ a b, secondMoment ν b a = secondMoment ν a b := fun a b =>
    integral_congr_ae (Filter.Eventually.of_forall fun u => mul_comm _ _)
  have hf : frob (secondMoment ((pairLaw ν d ρ).map Prod.fst))
      (secondMoment ((pairLaw ν d ρ).map Prod.snd))
        = frob (secondMoment ν) (secondMoment ν) := by
    refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
    rw [pairLaw_fst ν d ρ h0, pairLaw_snd ν d ρ h0 hρ]
    have ha := hd a.1 a.2
    have hb := hd b.1 b.2
    field_simp
  have ht : (crossMoment (pairLaw ν d ρ)).trace = ρ * (secondMoment ν).trace := by
    simp only [Matrix.trace, Matrix.diag_apply, mul_sum]
    refine sum_congr rfl fun a _ => ?_
    rw [pairLaw_cross ν d ρ h0]
    have ha := hd a.1 a.2
    field_simp
  have ht2 : (crossMoment (pairLaw ν d ρ) * crossMoment (pairLaw ν d ρ)).trace
      = ρ ^ 2 * frob (secondMoment ν) (secondMoment ν) := by
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, frob, mul_sum]
    refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
    rw [pairLaw_cross ν d ρ h0, pairLaw_cross ν d ρ h0, hsymm a b]
    have ha := hd a.1 a.2
    have hb := hd b.1 b.2
    field_simp
  rw [association, ← frob_split, hf, ht, ht2, effN]
  field_simp
  ring

/-- **Size of the confusion, equation (4).** Shared heterogeneity `H = η V₀` adds as much to the
second moment of the statistic as an association of strength `√(η / ((1 + η)(1 + N)))`. -/
theorem confusion (h0 : ∫ u, u ∂ν = 0) (hd : ∀ j i, d j i ≠ 0) (hρ : ρ ^ 2 ≤ 1)
    (hC : 0 < frob (secondMoment ν) (secondMoment ν)) {η : ℝ} (hη : 0 ≤ η)
    (hH : sharedHet (secondMoment ((pairLaw ν d ρ).map Prod.fst))
        (secondMoment ((pairLaw ν d ρ).map Prod.snd))
      = η * autocorrelation (secondMoment ((pairLaw ν d ρ).map Prod.fst))
        (secondMoment ((pairLaw ν d ρ).map Prod.snd)))
    (h : ρ = √(η / ((1 + η) * (1 + effN (secondMoment ν))))) :
    association (pairLaw ν d ρ)
      = sharedHet (secondMoment ((pairLaw ν d ρ).map Prod.fst))
        (secondMoment ((pairLaw ν d ρ).map Prod.snd)) := by
  have hN : 0 ≤ effN (secondMoment ν) := div_nonneg (sq_nonneg _) hC.le
  have h1 : (1 + η) ≠ 0 := by positivity
  have h2 : (1 + effN (secondMoment ν)) ≠ 0 := by positivity
  have hρ2 : ρ ^ 2 = η / ((1 + η) * (1 + effN (secondMoment ν))) := by
    rw [h, Real.sq_sqrt (by positivity)]
  rw [association_size ν d ρ h0 hd hρ hC.ne', hH, hρ2]
  field_simp

end Confusion

/-! ### Theorem 8 -/

section OneMap

/-- **Theorem 8, first part.** If the model makes `y` homogeneous, its shared heterogeneity with
any other map is zero. -/
theorem one_map_enough {P : Measure (Vec n)} (h : RotInvariant P)
    (B : Matrix (Idx n) (Idx n) ℝ) : sharedHet (secondMoment P) B = 0 := by
  rw [sharedHet, h.perp]; simp [frob]

/-- **Theorem 8, second part.** The excess of the observed second moment over the surrogates then
comes from the association alone. Exactness for independent maps is `exact_random`. -/
theorem excess_of_homogeneous (J : Measure (Vec n × Vec n)) [IsGaussian J] (h0 : ∫ p, p ∂J = 0)
    (h : RotInvariant (J.map Prod.fst)) :
    ∫ p, ip p.1 p.2 ^ 2 ∂J - ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) ∂J
      = association J - 2 * ∑ j, (∑ i, ∑ k, crossMoment J ⟨j, i⟩ ⟨j, k⟩ ^ 2) / n j := by
  have h1 := one_map_enough h (secondMoment (J.map Prod.snd))
  rw [sharedHet] at h1
  rw [second_decomposition J h0, surrogate_decomposition J h0, h1, association]
  ring

end OneMap

/-! ### Theorem 9: replicates -/

section Replicates

variable {ι : Type*} [Fintype ι] (J : Measure (Vec n × Vec n)) [IsProbabilityMeasure J]

omit [Fintype κ] [DecidableEq κ] in
/-- The first map of one pair and the second map of another are independent. -/
lemma cross_pair_law [Countable κ] {i j : ι} (hij : i ≠ j) :
    (Measure.pi fun _ : ι => J).map (fun ω => ((ω i).1, (ω j).2))
      = (J.map Prod.fst).prod (J.map Prod.snd) := by
  classical
  have h := (iIndepFun_pi (μ := fun _ : ι => J) (X := fun _ p => p) fun _ => aemeasurable_id).indepFun
    hij
  have h2 := h.comp (φ := Prod.fst) (ψ := Prod.snd) measurable_fst measurable_snd
  have hi : ∀ i : ι, (Measure.pi fun _ : ι => J).map (fun ω => ω i) = J := fun i =>
    (measurePreserving_eval (fun _ : ι => J) i).map_eq
  have h3 := h2.map_prod_eq_prod_map_map
    (measurable_fst.comp (measurable_pi_apply i)).aemeasurable
    (measurable_snd.comp (measurable_pi_apply j)).aemeasurable
  rw [← Measure.map_map measurable_fst (measurable_pi_apply i),
    ← Measure.map_map measurable_snd (measurable_pi_apply j), hi, hi] at h3
  exact h3

/-- The two mean maps, and the cross-covariance. -/
noncomputable def meanFst (J : Measure (Vec n × Vec n)) : Vec n := fun j i => ∫ p, p.1 j i ∂J
/-- The mean of the second map. -/
noncomputable def meanSnd (J : Measure (Vec n × Vec n)) : Vec n := fun j i => ∫ p, p.2 j i ∂J
/-- The covariance between the coefficients of the two maps. -/
noncomputable def crossCov (J : Measure (Vec n × Vec n)) : Matrix (Idx n) (Idx n) ℝ :=
  Matrix.of fun a b => crossMoment J a b - meanFst J a.1 a.2 * meanSnd J b.1 b.2

omit [DecidableEq κ] in
/-- **Theorem 9, part 1.** Pairs that do not belong together average to the product of the two
mean maps. Matched pairs exceed this by the trace of the cross-covariance. No normality is used. -/
theorem replicate_mean {i j : ι} (hij : i ≠ j)
    (h1 : ∀ a : Idx n, Integrable (fun p : Vec n × Vec n => p.1 a.1 a.2) J)
    (h2 : ∀ a : Idx n, Integrable (fun p : Vec n × Vec n => p.2 a.1 a.2) J)
    (h12 : ∀ a : Idx n, Integrable (fun p : Vec n × Vec n => p.1 a.1 a.2 * p.2 a.1 a.2) J) :
    ∫ ω, ip (ω i).1 (ω j).2 ∂(Measure.pi fun _ : ι => J) = ip (meanFst J) (meanSnd J)
    ∧ ∫ ω, ip (ω i).1 (ω i).2 ∂(Measure.pi fun _ : ι => J)
        - ∫ ω, ip (ω i).1 (ω j).2 ∂(Measure.pi fun _ : ι => J) = (crossCov J).trace := by
  have hm : ∀ a : Idx n, Measurable fun u : Vec n => u a.1 a.2 := fun a => by fun_prop
  have e1 : ∫ ω, ip (ω i).1 (ω j).2 ∂(Measure.pi fun _ : ι => J)
      = ip (meanFst J) (meanSnd J) := by
    have hp : Measurable fun ω : ι → Vec n × Vec n => ((ω i).1, (ω j).2) :=
      (measurable_fst.comp (measurable_pi_apply i)).prodMk
        (measurable_snd.comp (measurable_pi_apply j))
    have := integral_map (μ := Measure.pi fun _ : ι => J) hp.aemeasurable
      (measurable_ip (n := n)).aestronglyMeasurable
    rw [← this, cross_pair_law J hij]
    simp only [ip_eq]
    have hi : ∀ a : Idx n, Integrable (fun p : Vec n × Vec n => p.1 a.1 a.2 * p.2 a.1 a.2)
        ((J.map Prod.fst).prod (J.map Prod.snd)) := fun a =>
      Integrable.mul_prod (f := fun u : Vec n => u a.1 a.2) (g := fun u : Vec n => u a.1 a.2)
        ((integrable_map_measure (hm a).aestronglyMeasurable measurable_fst.aemeasurable).mpr (h1 a))
        ((integrable_map_measure (hm a).aestronglyMeasurable measurable_snd.aemeasurable).mpr (h2 a))
    rw [integral_finsetSum _ fun a _ => hi a]
    refine sum_congr rfl fun a _ => ?_
    rw [integral_prod_mul (μ := J.map Prod.fst) (ν := J.map Prod.snd) (fun u => u a.1 a.2)
      fun u => u a.1 a.2,
      integral_map measurable_fst.aemeasurable (hm a).aestronglyMeasurable,
      integral_map measurable_snd.aemeasurable (hm a).aestronglyMeasurable]
    rfl
  refine ⟨e1, ?_⟩
  have e2 : ∫ ω, ip (ω i).1 (ω i).2 ∂(Measure.pi fun _ : ι => J) = ∫ p, ip p.1 p.2 ∂J := by
    have h := measurePreserving_eval (fun _ : ι => J) i
    conv_rhs => rw [← h.map_eq]
    exact (integral_map h.measurable.aemeasurable (measurable_ip (n := n)).aestronglyMeasurable).symm
  rw [e1, e2, mean_decomposition J h12, ip_eq]
  simp only [Matrix.trace, Matrix.diag_apply, crossCov, Matrix.of_apply, sum_sub_distrib]

/-- **Theorem 9, part 2.** For zero-mean Gaussian maps, pairs that do not belong together measure
the shared heterogeneity, and matched pairs measure the association. -/
theorem replicate_second [IsGaussian J] (h0 : ∫ p, p ∂J = 0) {i j : ι} (hij : i ≠ j) :
    ∫ ω, ip (ω i).1 (ω j).2 ^ 2 ∂(Measure.pi fun _ : ι => J)
        - ∫ ω, ∫ R, ip (rot R (ω i).1) (ω j).2 ^ 2 ∂(rotLaw n) ∂(Measure.pi fun _ : ι => J)
      = sharedHet (secondMoment (J.map Prod.fst)) (secondMoment (J.map Prod.snd))
    ∧ ∫ ω, ip (ω i).1 (ω i).2 ^ 2 ∂(Measure.pi fun _ : ι => J)
        - ∫ ω, ip (ω i).1 (ω j).2 ^ 2 ∂(Measure.pi fun _ : ι => J) = association J := by
  have hp : Measurable fun ω : ι → Vec n × Vec n => ((ω i).1, (ω j).2) :=
    (measurable_fst.comp (measurable_pi_apply i)).prodMk
      (measurable_snd.comp (measurable_pi_apply j))
  have hP : FiniteSecond (J.map Prod.fst) := fun a b => by
    have hm : Measurable fun u : Vec n => u a.1 a.2 * u b.1 b.2 := by fun_prop
    exact (integrable_map_measure hm.aestronglyMeasurable measurable_fst.aemeasurable).mpr
      (integrable_two J (fstL a) (fstL b))
  have hQ : FiniteSecond (J.map Prod.snd) := fun a b => by
    have hm : Measurable fun u : Vec n => u a.1 a.2 * u b.1 b.2 := by fun_prop
    exact (integrable_map_measure hm.aestronglyMeasurable measurable_snd.aemeasurable).mpr
      (integrable_two J (sndL a) (sndL b))
  have e1 : ∫ ω, ip (ω i).1 (ω j).2 ^ 2 ∂(Measure.pi fun _ : ι => J)
      = ∫ p, ip p.1 p.2 ^ 2 ∂((J.map Prod.fst).prod (J.map Prod.snd)) := by
    rw [← cross_pair_law J hij]
    exact (integral_map (μ := Measure.pi fun _ : ι => J) hp.aemeasurable
      ((measurable_ip (n := n)).pow_const 2).aestronglyMeasurable).symm
  have e3 : ∫ ω, ∫ R, ip (rot R (ω i).1) (ω j).2 ^ 2 ∂(rotLaw n) ∂(Measure.pi fun _ : ι => J)
      = ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n)
          ∂((J.map Prod.fst).prod (J.map Prod.snd)) := by
    rw [← cross_pair_law J hij]
    have hm : Measurable fun p : Vec n × Vec n => ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) := by
      simp only [null_variance, dotProduct]
      fun_prop
    exact (integral_map (μ := Measure.pi fun _ : ι => J) hp.aemeasurable
      hm.aestronglyMeasurable).symm
  have e2 : ∫ ω, ip (ω i).1 (ω i).2 ^ 2 ∂(Measure.pi fun _ : ι => J)
      = ∫ p, ip p.1 p.2 ^ 2 ∂J := by
    have h := measurePreserving_eval (fun _ : ι => J) i
    conv_rhs => rw [← h.map_eq]
    exact (integral_map h.measurable.aemeasurable
      ((measurable_ip (n := n)).pow_const 2).aestronglyMeasurable).symm
  refine ⟨?_, ?_⟩
  · rw [e1, e3, variance_gap hP hQ, sharedHet]
  · rw [e1, e2, observed_variance hP hQ, second_moment_gaussian J h0, association]
    ring

end Replicates

/-- **Equation (5).** With `q` the surrogate quantile, `|r|` exceeds the null widened by an amount
`η` of shared heterogeneity exactly when `η` is below `η* = (|r| / q)² - 1`. -/
theorem robust_iff {r q η : ℝ} (hq : 0 < q) (hr : 0 ≤ r) (hη : -1 ≤ η) :
    √(1 + η) * q < r ↔ η < (r / q) ^ 2 - 1 := by
  rw [← lt_div_iff₀ hq, Real.sqrt_lt (by linarith) (by positivity)]
  constructor <;> intro h <;> linarith

end Eigenstrapping
