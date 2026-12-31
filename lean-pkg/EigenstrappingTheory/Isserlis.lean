import Mathlib.Probability.Distributions.Gaussian.Fernique

/-!
# Isserlis' theorem

`isserlis` : for a zero-mean Gaussian vector `x` and four linear functionals,
`𝔼[a b c d] = 𝔼[ab] 𝔼[cd] + 𝔼[ac] 𝔼[bd] + 𝔼[ad] 𝔼[bc]`.

If `x` and `y` are independent copies, `(x + y) / √2` has the same law as `x`. Expanding the product
of the four functionals at this point gives sixteen terms. Two are the left side, six are the
products on the right (each twice), and the rest contain a mean and vanish.
-/

open MeasureTheory ProbabilityTheory

namespace Eigenstrapping

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
  [CompleteSpace E] [SecondCountableTopology E]

/-- Products of linear functionals of a Gaussian vector have finite means. -/
lemma integrable_prod_dual (μ : Measure E) [IsGaussian μ] {ι : Type*} (S : Finset ι)
    (f : ι → StrongDual ℝ E) : Integrable (fun x => ∏ i ∈ S, f i x) μ := by
  have h1 : Integrable (fun x : E => ‖x‖ ^ S.card) μ := by
    have := (IsGaussian.memLp_id μ (S.card : ENNReal) (by simp)).integrable_norm_pow'
    simpa using this
  refine (h1.const_mul (∏ i ∈ S, ‖f i‖)).mono' ?_ (Filter.Eventually.of_forall fun x => ?_)
  · exact (continuous_finsetProd S fun i _ => (f i).continuous).aestronglyMeasurable
  · rw [norm_prod, ← Finset.prod_const, ← Finset.prod_mul_distrib]
    exact Finset.prod_le_prod₀ (fun i _ => norm_nonneg _) fun i _ => (f i).le_opNorm x

/-- **Isserlis' theorem.** -/
theorem isserlis (μ : Measure E) [IsGaussian μ] (h0 : ∫ x, x ∂μ = 0) (a b c d : StrongDual ℝ E) :
    ∫ x, a x * b x * c x * d x ∂μ
      = (∫ x, a x * b x ∂μ) * (∫ x, c x * d x ∂μ) + (∫ x, a x * c x ∂μ) * (∫ x, b x * d x ∂μ)
        + (∫ x, a x * d x ∂μ) * ∫ x, b x * c x ∂μ := by
  have i1 : ∀ f : StrongDual ℝ E, Integrable (fun x => f x) μ := fun f => f.integrable_comp
    IsGaussian.integrable_id
  have i2 : ∀ f g : StrongDual ℝ E, Integrable (fun x => f x * g x) μ := fun f g => by
    simpa using integrable_prod_dual μ Finset.univ ![f, g]
  have i3 : ∀ f g h : StrongDual ℝ E, Integrable (fun x => f x * g x * h x) μ := fun f g h => by
    simpa [Fin.prod_univ_three] using integrable_prod_dual μ Finset.univ ![f, g, h]
  have i4 : Integrable (fun x => a x * b x * c x * d x) μ := by
    simpa [Fin.prod_univ_four] using integrable_prod_dual μ Finset.univ ![a, b, c, d]
  have z : ∀ f : StrongDual ℝ E, ∫ x, f x ∂μ = 0 := fun f => by
    rw [IsGaussian.integral_dual, h0, map_zero]
  have hF : Measurable fun x => a x * b x * c x * d x := by fun_prop
  have hrot := IsGaussian.map_rotation_eq_self (μ := μ) (by simpa using h0) (Real.pi / 4)
  have key : ∫ x, a x * b x * c x * d x ∂μ
      = ∫ p : E × E, (1 / 4) * ((a p.1 + a p.2) * (b p.1 + b p.2) * (c p.1 + c p.2)
          * (d p.1 + d p.2)) ∂(μ.prod μ) := by
    have e1 : ∫ x, a x * b x * c x * d x ∂μ
        = ∫ p : E × E, a p.1 * b p.1 * c p.1 * d p.1 ∂(μ.prod μ) := by
      rw [integral_fun_fst (μ := μ) (ν := μ) fun x => a x * b x * c x * d x]; simp
    rw [e1]
    have hG : Measurable fun p : E × E => a p.1 * b p.1 * c p.1 * d p.1 := hF.comp measurable_fst
    have hR : Measurable (ContinuousLinearMap.rotation (E := E) (Real.pi / 4)) :=
      (ContinuousLinearMap.rotation (E := E) (Real.pi / 4)).continuous.measurable
    conv_lhs => rw [← hrot, integral_map hR.aemeasurable hG.aestronglyMeasurable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
    have hs : (√2 / 2 : ℝ) ^ 4 = 1 / 4 := by
      have : (√2 : ℝ) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
      calc (√2 / 2 : ℝ) ^ 4 = ((√2) ^ 2) ^ 2 / 16 := by ring
        _ = 1 / 4 := by rw [this]; norm_num
    simp only [ContinuousLinearMap.rotation_apply, Real.cos_pi_div_four, Real.sin_pi_div_four,
      map_add, map_smul, smul_eq_mul]
    rw [← hs]; ring
  -- `P F v`: `F` has a finite mean, equal to `v`
  let P : (E × E → ℝ) → ℝ → Prop := fun F v => Integrable F (μ.prod μ) ∧ ∫ p, F p ∂(μ.prod μ) = v
  have t : ∀ {f g : E → ℝ}, Integrable f μ → Integrable g μ →
      P (fun p => f p.1 * g p.2) ((∫ x, f x ∂μ) * ∫ x, g x ∂μ) :=
    fun {f g} hf hg => ⟨hf.mul_prod hg, integral_prod_mul f g⟩
  have add : ∀ {F G : E × E → ℝ} {v w : ℝ}, P F v → P G w → P (fun p => F p + G p) (v + w) :=
    fun hF hG => ⟨hF.1.add hG.1, by rw [integral_add hF.1 hG.1, hF.2, hG.2]⟩
  have one : Integrable (fun _ : E => (1 : ℝ)) μ := integrable_const _
  have e : ∀ p : E × E, (1 / 4) * ((a p.1 + a p.2) * (b p.1 + b p.2) * (c p.1 + c p.2)
          * (d p.1 + d p.2))
      = (1 / 4) * (((a p.1 * b p.1 * c p.1 * d p.1) * 1 + 1 * (a p.2 * b p.2 * c p.2 * d p.2))
        + ((a p.1 * b p.1) * (c p.2 * d p.2) + (c p.1 * d p.1) * (a p.2 * b p.2))
        + ((a p.1 * c p.1) * (b p.2 * d p.2) + (b p.1 * d p.1) * (a p.2 * c p.2))
        + ((a p.1 * d p.1) * (b p.2 * c p.2) + (b p.1 * c p.1) * (a p.2 * d p.2))
        + ((a p.1 * b p.1 * c p.1) * d p.2 + d p.1 * (a p.2 * b p.2 * c p.2))
        + ((a p.1 * b p.1 * d p.1) * c p.2 + c p.1 * (a p.2 * b p.2 * d p.2))
        + ((a p.1 * c p.1 * d p.1) * b p.2 + b p.1 * (a p.2 * c p.2 * d p.2))
        + ((b p.1 * c p.1 * d p.1) * a p.2 + a p.1 * (b p.2 * c p.2 * d p.2))) := fun p => by ring
  have h := add (add (add (add (add (add (add (add (t i4 one) (t one i4))
    (add (t (i2 a b) (i2 c d)) (t (i2 c d) (i2 a b))))
    (add (t (i2 a c) (i2 b d)) (t (i2 b d) (i2 a c))))
    (add (t (i2 a d) (i2 b c)) (t (i2 b c) (i2 a d))))
    (add (t (i3 a b c) (i1 d)) (t (i1 d) (i3 a b c))))
    (add (t (i3 a b d) (i1 c)) (t (i1 c) (i3 a b d))))
    (add (t (i3 a c d) (i1 b)) (t (i1 b) (i3 a c d))))
    (add (t (i3 b c d) (i1 a)) (t (i1 a) (i3 b c d)))
  rw [integral_congr_ae (Filter.Eventually.of_forall e), integral_const_mul, h.2] at key
  simp only [z, mul_zero, zero_mul, add_zero, integral_const, probReal_univ, smul_eq_mul,
    mul_one, one_mul] at key ⊢
  linarith

end Eigenstrapping
