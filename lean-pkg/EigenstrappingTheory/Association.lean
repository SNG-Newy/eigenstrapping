import EigenstrappingTheory.Corollaries
import EigenstrappingTheory.Isserlis

/-!
# Shared heterogeneity and true association

* `mean_decomposition`, `second_decomposition`, `surrogate_decomposition` : Theorem 6.
-/

open MeasureTheory ProbabilityTheory Matrix Finset

namespace Eigenstrapping

variable {κ : Type*} [Fintype κ] [DecidableEq κ] {n : κ → ℕ}

section Coordinates

/-- One coefficient, as a linear functional. -/
noncomputable def coordL (a : Idx n) : StrongDual ℝ (Vec n) :=
  (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin (n a.1) => ℝ) a.2).comp
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun j : κ => Fin (n j) → ℝ) a.1)

omit [Fintype κ] [DecidableEq κ] in
@[simp] lemma coordL_apply (a : Idx n) (u : Vec n) : coordL a u = u a.1 a.2 := rfl

/-- One coefficient of the first map of a pair. -/
noncomputable def fstL (a : Idx n) : StrongDual ℝ (Vec n × Vec n) :=
  (coordL a).comp (ContinuousLinearMap.fst ℝ (Vec n) (Vec n))

/-- One coefficient of the second map of a pair. -/
noncomputable def sndL (a : Idx n) : StrongDual ℝ (Vec n × Vec n) :=
  (coordL a).comp (ContinuousLinearMap.snd ℝ (Vec n) (Vec n))

omit [Fintype κ] [DecidableEq κ] in
@[simp] lemma fstL_apply (a : Idx n) (p : Vec n × Vec n) : fstL a p = p.1 a.1 a.2 := rfl

omit [Fintype κ] [DecidableEq κ] in
@[simp] lemma sndL_apply (a : Idx n) (p : Vec n × Vec n) : sndL a p = p.2 a.1 a.2 := rfl

end Coordinates

/-- The matrix `𝔼[u wᵀ]` of a pair of coefficient vectors. -/
noncomputable def crossMoment (J : Measure (Vec n × Vec n)) : Matrix (Idx n) (Idx n) ℝ :=
  Matrix.of fun a b => ∫ p, p.1 a.1 a.2 * p.2 b.1 b.2 ∂J

omit [DecidableEq κ] in
/-- **Theorem 6, mean.** For any joint distribution, the mean of the statistic is the trace of the
cross-moment matrix. It does not involve the covariances of the two maps. -/
theorem mean_decomposition (J : Measure (Vec n × Vec n))
    (hi : ∀ a : Idx n, Integrable (fun p : Vec n × Vec n => p.1 a.1 a.2 * p.2 a.1 a.2) J) :
    ∫ p, ip p.1 p.2 ∂J = (crossMoment J).trace := by
  simp only [ip_eq]
  rw [integral_finsetSum _ fun a _ => hi a]
  rfl

section Gaussian

variable (J : Measure (Vec n × Vec n)) [IsGaussian J]

omit [DecidableEq κ] in
lemma integrable_two (f g : StrongDual ℝ (Vec n × Vec n)) :
    Integrable (fun p => f p * g p) J := by
  simpa using integrable_prod_dual J Finset.univ ![f, g]

omit [DecidableEq κ] in
lemma integrable_four (f g h k : StrongDual ℝ (Vec n × Vec n)) :
    Integrable (fun p => f p * g p * h p * k p) J := by
  simpa [Fin.prod_univ_four] using integrable_prod_dual J Finset.univ ![f, g, h, k]

omit [Fintype κ] [DecidableEq κ] [IsGaussian J] in
lemma secondMoment_fst (a b : Idx n) :
    secondMoment (J.map Prod.fst) a b = ∫ p, fstL a p * fstL b p ∂J := by
  have hm : Measurable fun u : Vec n => u a.1 a.2 * u b.1 b.2 := by fun_prop
  exact integral_map measurable_fst.aemeasurable hm.aestronglyMeasurable

omit [Fintype κ] [DecidableEq κ] [IsGaussian J] in
lemma secondMoment_snd (a b : Idx n) :
    secondMoment (J.map Prod.snd) a b = ∫ p, sndL a p * sndL b p ∂J := by
  have hm : Measurable fun u : Vec n => u a.1 a.2 * u b.1 b.2 := by fun_prop
  exact integral_map measurable_snd.aemeasurable hm.aestronglyMeasurable

omit [DecidableEq κ] in
/-- The second moment of the statistic, before the middle term is split. -/
lemma second_moment_gaussian (h0 : ∫ p, p ∂J = 0) :
    ∫ p, ip p.1 p.2 ^ 2 ∂J
      = frob (secondMoment (J.map Prod.fst)) (secondMoment (J.map Prod.snd))
        + ((crossMoment J).trace ^ 2 + (crossMoment J * crossMoment J).trace) := by
  have e : ∀ p : Vec n × Vec n, ip p.1 p.2 ^ 2
      = ∑ a : Idx n, ∑ b : Idx n, fstL a p * sndL a p * fstL b p * sndL b p := by
    intro p
    rw [ip_eq, sq, sum_mul_sum]
    exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by simp; ring
  simp only [e]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => integrable_four J _ _ _ _]
  have h : ∀ a b : Idx n, ∫ p, fstL a p * sndL a p * fstL b p * sndL b p ∂J
      = crossMoment J a a * crossMoment J b b
        + secondMoment (J.map Prod.fst) a b * secondMoment (J.map Prod.snd) a b
        + crossMoment J a b * crossMoment J b a := by
    intro a b
    rw [isserlis J h0, secondMoment_fst, secondMoment_snd]
    have : ∫ p, sndL a p * fstL b p ∂J = crossMoment J b a :=
      integral_congr_ae (Filter.Eventually.of_forall fun p => mul_comm _ _)
    rw [this]
    rfl
  calc _ = ∑ a : Idx n, ∑ b : Idx n, (crossMoment J a a * crossMoment J b b
        + secondMoment (J.map Prod.fst) a b * secondMoment (J.map Prod.snd) a b
        + crossMoment J a b * crossMoment J b a) := by
        refine sum_congr rfl fun a _ => ?_
        rw [integral_finsetSum _ fun b _ => integrable_four J _ _ _ _]
        exact sum_congr rfl fun b _ => h a b
    _ = _ := by
        simp only [sum_add_distrib, frob, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, sq,
          sum_mul_sum]
        ring

/-- **Theorem 6, second moment.** For jointly Gaussian zero-mean maps the second moment of the
statistic is the sum of autocorrelation, shared heterogeneity and association. -/
theorem second_decomposition (h0 : ∫ p, p ∂J = 0) :
    ∫ p, ip p.1 p.2 ^ 2 ∂J
      = ∑ j, groupTrace (secondMoment (J.map Prod.fst)) j
            * groupTrace (secondMoment (J.map Prod.snd)) j / n j
        + frob (secondMoment (J.map Prod.fst) - homPart (secondMoment (J.map Prod.fst)))
            (secondMoment (J.map Prod.snd) - homPart (secondMoment (J.map Prod.snd)))
        + ((crossMoment J).trace ^ 2 + (crossMoment J * crossMoment J).trace) := by
  rw [second_moment_gaussian J h0, ← frob_gap]
  ring

omit [DecidableEq κ] in
/-- **Theorem 6, surrogates.** The surrogates have the autocorrelation term, and a small addition
from the association within groups. The shared heterogeneity is missing. -/
theorem surrogate_decomposition (h0 : ∫ p, p ∂J = 0) :
    ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) ∂J
      = ∑ j, groupTrace (secondMoment (J.map Prod.fst)) j
            * groupTrace (secondMoment (J.map Prod.snd)) j / n j
        + 2 * ∑ j, (∑ i, ∑ k, crossMoment J ⟨j, i⟩ ⟨j, k⟩ ^ 2) / n j := by
  simp only [null_variance]
  have e : ∀ (j : κ) (p : Vec n × Vec n), (p.1 j ⬝ᵥ p.1 j) * (p.2 j ⬝ᵥ p.2 j)
      = ∑ i, ∑ k, fstL ⟨j, i⟩ p * fstL ⟨j, i⟩ p * sndL ⟨j, k⟩ p * sndL ⟨j, k⟩ p := by
    intro j p
    rw [dotProduct, dotProduct, sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun k _ => by simp; ring
  have hi : ∀ j : κ, Integrable (fun p : Vec n × Vec n => (p.1 j ⬝ᵥ p.1 j) * (p.2 j ⬝ᵥ p.2 j)) J := by
    intro j
    simp only [e]
    exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun k _ =>
      integrable_four J _ _ _ _
  rw [integral_finsetSum _ fun j _ => (hi j).div_const _, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [integral_div, ← mul_div_assoc, ← add_div]
  congr 1
  simp only [e]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun k _ => integrable_four J _ _ _ _]
  have h : ∀ i k, ∫ p, fstL (⟨j, i⟩ : Idx n) p * fstL ⟨j, i⟩ p * sndL ⟨j, k⟩ p * sndL ⟨j, k⟩ p ∂J
      = secondMoment (J.map Prod.fst) ⟨j, i⟩ ⟨j, i⟩ * secondMoment (J.map Prod.snd) ⟨j, k⟩ ⟨j, k⟩
        + 2 * crossMoment J ⟨j, i⟩ ⟨j, k⟩ ^ 2 := by
    intro i k
    rw [isserlis J h0, secondMoment_fst, secondMoment_snd]
    have : ∫ p, fstL (⟨j, i⟩ : Idx n) p * sndL ⟨j, k⟩ p ∂J = crossMoment J ⟨j, i⟩ ⟨j, k⟩ := rfl
    rw [this]; ring
  calc _ = ∑ i, ∑ k, (secondMoment (J.map Prod.fst) ⟨j, i⟩ ⟨j, i⟩
          * secondMoment (J.map Prod.snd) ⟨j, k⟩ ⟨j, k⟩ + 2 * crossMoment J ⟨j, i⟩ ⟨j, k⟩ ^ 2) := by
        refine sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun k _ => integrable_four J _ _ _ _]
        exact sum_congr rfl fun k _ => h i k
    _ = _ := by rw [groupTrace, groupTrace, sum_mul_sum]; simp only [sum_add_distrib, mul_sum]

end Gaussian

end Eigenstrapping
