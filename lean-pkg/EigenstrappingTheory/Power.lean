import EigenstrappingTheory.GaussianFamily
import EigenstrappingTheory.Variance

/-!
# The most powerful statistic (Proposition 2)

`x : ι ⊕ ι → ℝ` holds a pair of white maps, `ỹ j = x (inl j)` and `z̃ j = x (inr j)`. Under
`whitePair ρ` every coefficient has variance one, and `Cov(ỹ, z̃) = ρ I`.

* `power_hasDerivAt` : the derivative of the power of any test at `ρ = 0` is the null covariance
  of the test with `ỹᵀ z̃`.
* `locally_most_powerful` : **Proposition 2.** Among tests of the same size, the one that rejects
  for large `ỹᵀ z̃` has the steepest power at `ρ = 0`. `locally_most_powerful_level` covers tests
  of the same level.
* `quad_pairCov`, `logLik_hasDerivAt` : the exponent of the density, and the derivative of the
  log-likelihood at zero, as written in the paper.
* `null_corr_mean`, `null_corr_sq` : for white maps with `J` modes, `r` has null mean zero and null
  variance exactly `1 / J`.
-/

open MeasureTheory Measure ProbabilityTheory Matrix Finset
open scoped Topology ENNReal

namespace Eigenstrapping

section Score

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The direction in which the covariance moves: the two maps become correlated. -/
def cross (ι : Type*) [DecidableEq ι] : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ := fromBlocks 0 1 1 0

/-- The law of two white maps with `Cov(ỹ, z̃) = ρ I`. -/
noncomputable def whitePair (ι : Type*) [Fintype ι] [DecidableEq ι] (ρ : ℝ) :
    Measure (ι ⊕ ι → ℝ) := gaussCov (1 + ρ • cross ι)

instance (ρ : ℝ) : IsProbabilityMeasure (whitePair ι ρ) := by unfold whitePair; infer_instance
instance (ρ : ℝ) : IsGaussian (whitePair ι ρ) := by unfold whitePair; infer_instance

/-- The statistic of Proposition 2, `ỹᵀ z̃`. -/
def score (x : ι ⊕ ι → ℝ) : ℝ := ∑ j, x (.inl j) * x (.inr j)

omit [Fintype ι] in
lemma cross_symm : (cross ι).IsSymm := by
  simp [Matrix.IsSymm, cross, fromBlocks_transpose]

lemma form_cross (x : ι ⊕ ι → ℝ) : x ⬝ᵥ cross ι *ᵥ x = 2 * score x := by
  rw [cross, fromBlocks_mulVec]
  simp only [dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, zero_mulVec,
    one_mulVec, zero_add, add_zero, Function.comp_apply, score]
  rw [two_mul]
  exact congrArg₂ _ rfl (sum_congr rfl fun j _ => mul_comm _ _)

lemma quad_cross (x : ι ⊕ ι → ℝ) : quad (cross ι) x = score x := by
  rw [quad, form_cross]; ring

omit [DecidableEq ι] in
lemma measurable_score : Measurable (score (ι := ι)) := by
  unfold score
  exact Finset.measurable_sum _ fun j _ => (measurable_pi_apply _).mul (measurable_pi_apply _)

lemma integrable_score (ρ : ℝ) : Integrable (score (ι := ι)) (whitePair ι ρ) := by
  have h : ∀ a : ι ⊕ ι, MemLp (fun x : ι ⊕ ι → ℝ => x a) 2 (whitePair ι ρ) := fun a =>
    IsGaussian.memLp_dual _ (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι ⊕ ι => ℝ) a) 2
      (by simp)
  have h1 : ∀ j : ι, Integrable (fun x : ι ⊕ ι → ℝ => x (.inl j) * x (.inr j)) (whitePair ι ρ) :=
    fun j => (h (.inl j)).integrable_mul (h (.inr j))
  exact integrable_finsetSum _ fun j _ => h1 j

lemma whitePair_zero : whitePair ι 0 = gaussCov (1 : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ) := by
  simp [whitePair]

/-- The statistic is centred when the maps are independent. -/
lemma integral_score : ∫ x, score x ∂whitePair ι 0 = 0 := by
  have h := (gaussCov_moments (A := (1 : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ)) Matrix.PosDef.one).2
  have hi : ∀ j ∈ (univ : Finset ι), Integrable
      (fun x : ι ⊕ ι → ℝ => x (.inl j) * x (.inr j)) (whitePair ι 0) := fun j _ => by
    have h : ∀ a : ι ⊕ ι, MemLp (fun x : ι ⊕ ι → ℝ => x a) 2 (whitePair ι 0) := fun a =>
      IsGaussian.memLp_dual _ (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι ⊕ ι => ℝ) a) 2
        (by simp)
    exact (h (.inl j)).integrable_mul (h (.inr j))
  unfold score
  rw [integral_finsetSum _ hi]
  refine sum_eq_zero fun j _ => ?_
  rw [whitePair_zero, h]
  simp

/-- The derivative of the power of a test at `ρ = 0`. A test `φ` rejects with probability
`φ x`. -/
theorem power_hasDerivAt {φ : (ι ⊕ ι → ℝ) → ℝ} (hφ : Measurable φ) (hb : ∀ x, |φ x| ≤ 1) :
    HasDerivAt (fun ρ : ℝ => ∫ x, φ x ∂whitePair ι ρ) (∫ x, φ x * score x ∂whitePair ι 0) 0 := by
  have h := gauss_hasDerivAt (A₀ := (1 : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ)) (E := cross ι)
    Matrix.PosDef.one cross_symm hφ hb
  have e : (1 : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ)⁻¹ * cross ι * (1 : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ)⁻¹
      = cross ι := by simp
  rw [e, ← whitePair_zero] at h
  simp only [quad_cross] at h
  rw [integral_score, mul_zero, sub_zero] at h
  exact h

/-- The test that rejects when `ỹᵀ z̃ > c`. -/
noncomputable def scoreTest (c : ℝ) : (ι ⊕ ι → ℝ) → ℝ :=
  Set.indicator {x | c < score x} 1

omit [DecidableEq ι] in
lemma measurable_scoreTest (c : ℝ) : Measurable (scoreTest (ι := ι) c) :=
  measurable_one.indicator (measurableSet_lt measurable_const measurable_score)

omit [DecidableEq ι] in
lemma scoreTest_mem (c : ℝ) (x : ι ⊕ ι → ℝ) : 0 ≤ scoreTest c x ∧ scoreTest c x ≤ 1 := by
  unfold scoreTest
  by_cases h : c < score x
  · simp [Set.indicator_of_mem, Set.mem_ofPred_eq, h]
  · simp [Set.indicator_of_notMem, Set.mem_ofPred_eq, h]

/-- The Neyman–Pearson step: a test that is not larger, in the direction of `c`, does not have a
larger covariance with the statistic. -/
lemma score_optimal {φ : (ι ⊕ ι → ℝ) → ℝ} (hφ : Measurable φ) (hb : ∀ x, 0 ≤ φ x ∧ φ x ≤ 1)
    (c : ℝ) (hs : 0 ≤ c * (∫ x, scoreTest c x ∂whitePair ι 0 - ∫ x, φ x ∂whitePair ι 0)) :
    ∫ x, φ x * score x ∂whitePair ι 0 ≤ ∫ x, scoreTest c x * score x ∂whitePair ι 0 := by
  have hi : ∀ {ψ : (ι ⊕ ι → ℝ) → ℝ}, Measurable ψ → (∀ x, 0 ≤ ψ x ∧ ψ x ≤ 1) →
      Integrable ψ (whitePair ι 0) ∧ Integrable (fun x => ψ x * score x) (whitePair ι 0) := by
    intro ψ h1 h2
    have h3 : ∀ x, ‖ψ x‖ ≤ 1 := fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (h2 x).1]; exact (h2 x).2
    exact ⟨Integrable.of_bound h1.aestronglyMeasurable 1 (Filter.Eventually.of_forall h3),
      (integrable_score 0).bdd_mul h1.aestronglyMeasurable (Filter.Eventually.of_forall h3)⟩
  obtain ⟨a1, a2⟩ := hi hφ hb
  obtain ⟨b1, b2⟩ := hi (measurable_scoreTest c) (scoreTest_mem c)
  have hp : ∀ x, 0 ≤ (scoreTest c x - φ x) * (score x - c) := fun x => by
    by_cases h : c < score x
    · have e : scoreTest c x = 1 := by simp [scoreTest, Set.mem_ofPred_eq, h]
      rw [e]; exact mul_nonneg (by linarith [(hb x).2]) (by linarith)
    · have e : scoreTest c x = 0 := by simp [scoreTest, Set.mem_ofPred_eq, h]
      rw [e]; exact mul_nonneg_of_nonpos_of_nonpos (by linarith [(hb x).1]) (by linarith)
  have h0 := integral_nonneg (μ := whitePair ι 0) hp
  have e : ∀ x, (scoreTest c x - φ x) * (score x - c)
      = (scoreTest c x * score x - φ x * score x) - c * (scoreTest c x - φ x) := fun x => by ring
  have i1 : Integrable (fun x => scoreTest c x * score x - φ x * score x) (whitePair ι 0) :=
    b2.sub a2
  have i2 : Integrable (fun x => c * (scoreTest c x - φ x)) (whitePair ι 0) :=
    (b1.sub a1).const_mul c
  simp only [e] at h0
  rw [integral_sub i1 i2, integral_sub b2 a2, integral_const_mul, integral_sub b1 a1] at h0
  linarith

/-- **Proposition 2.** Let `φ` be any test with the same size as the test that rejects when
`ỹᵀ z̃ > c`. Its power rises no faster at `ρ = 0`. -/
theorem locally_most_powerful {φ : (ι ⊕ ι → ℝ) → ℝ} (hφ : Measurable φ)
    (hb : ∀ x, 0 ≤ φ x ∧ φ x ≤ 1) (c : ℝ)
    (hs : ∫ x, φ x ∂whitePair ι 0 = ∫ x, scoreTest c x ∂whitePair ι 0) :
    deriv (fun ρ : ℝ => ∫ x, φ x ∂whitePair ι ρ) 0
      ≤ deriv (fun ρ : ℝ => ∫ x, scoreTest c x ∂whitePair ι ρ) 0 := by
  have ha : ∀ {ψ : (ι ⊕ ι → ℝ) → ℝ}, (∀ x, 0 ≤ ψ x ∧ ψ x ≤ 1) → ∀ x, |ψ x| ≤ 1 := fun h x => by
    rw [abs_of_nonneg (h x).1]; exact (h x).2
  rw [(power_hasDerivAt hφ (ha hb)).deriv,
    (power_hasDerivAt (measurable_scoreTest c) (ha (scoreTest_mem c))).deriv]
  exact score_optimal hφ hb c (by rw [hs, sub_self, mul_zero])

/-- Proposition 2 for tests of the same level: `φ` may be smaller than the score test, when
`c ≥ 0`. -/
theorem locally_most_powerful_level {φ : (ι ⊕ ι → ℝ) → ℝ} (hφ : Measurable φ)
    (hb : ∀ x, 0 ≤ φ x ∧ φ x ≤ 1) {c : ℝ} (hc : 0 ≤ c)
    (hs : ∫ x, φ x ∂whitePair ι 0 ≤ ∫ x, scoreTest c x ∂whitePair ι 0) :
    deriv (fun ρ : ℝ => ∫ x, φ x ∂whitePair ι ρ) 0
      ≤ deriv (fun ρ : ℝ => ∫ x, scoreTest c x ∂whitePair ι ρ) 0 := by
  have ha : ∀ {ψ : (ι ⊕ ι → ℝ) → ℝ}, (∀ x, 0 ≤ ψ x ∧ ψ x ≤ 1) → ∀ x, |ψ x| ≤ 1 := fun h x => by
    rw [abs_of_nonneg (h x).1]; exact (h x).2
  rw [(power_hasDerivAt hφ (ha hb)).deriv,
    (power_hasDerivAt (measurable_scoreTest c) (ha (scoreTest_mem c))).deriv]
  exact score_optimal hφ hb c (mul_nonneg hc (sub_nonneg.mpr hs))

/-! ### The log-likelihood -/

lemma cross_sq : cross ι * cross ι = 1 := by
  rw [cross, fromBlocks_multiply]; simp [fromBlocks_one]

/-- The exponent of the density of the pair, as written in the paper. -/
theorem quad_pairCov {ρ : ℝ} (h : 1 - ρ ^ 2 ≠ 0) (x : ι ⊕ ι → ℝ) :
    quad (1 + ρ • cross ι)⁻¹ x
      = ((∑ j, x (.inl j) ^ 2) + (∑ j, x (.inr j) ^ 2) - 2 * ρ * score x)
        / (2 * (1 - ρ ^ 2)) := by
  have hinv : (1 + ρ • cross ι)⁻¹ = (1 - ρ ^ 2)⁻¹ • (1 - ρ • cross ι) := by
    refine Matrix.inv_eq_right_inv ?_
    rw [Matrix.mul_smul]
    have : (1 + ρ • cross ι) * (1 - ρ • cross ι) = (1 - ρ ^ 2) • 1 := by
      rw [add_mul, mul_sub, mul_sub, one_mul, one_mul, mul_one, smul_mul_smul_comm, cross_sq,
        sub_smul, one_smul, sq]
      abel
    rw [this, smul_smul, inv_mul_cancel₀ h, one_smul]
  have hx : x ⬝ᵥ x = (∑ j, x (.inl j) ^ 2) + ∑ j, x (.inr j) ^ 2 := by
    simp [dotProduct, Fintype.sum_sum_type, sq]
  rw [hinv, quad, smul_mulVec, dotProduct_smul, sub_mulVec, one_mulVec, smul_mulVec,
    dotProduct_sub, dotProduct_smul, form_cross, hx]
  simp only [smul_eq_mul]
  field_simp

/-- The derivative of the log-likelihood at `ρ = 0` is `ỹᵀ z̃`. Here `a = |ỹ|²`, `b = |z̃|²` and
`t = ỹᵀ z̃`. -/
theorem logLik_hasDerivAt (J a b t : ℝ) :
    HasDerivAt (fun ρ : ℝ => -(J / 2) * Real.log (1 - ρ ^ 2)
      - (a + b - 2 * ρ * t) / (2 * (1 - ρ ^ 2))) t 0 := by
  have h1 : HasDerivAt (fun ρ : ℝ => 1 - ρ ^ 2) 0 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).pow 2).const_sub 1
  have h2 : HasDerivAt (fun ρ : ℝ => Real.log (1 - ρ ^ 2)) 0 0 := by
    simpa using h1.log (by norm_num)
  have h3 : HasDerivAt (fun ρ : ℝ => a + b - 2 * ρ * t) (-(2 * t)) 0 := by
    simpa using (((hasDerivAt_id (0 : ℝ)).const_mul 2).mul_const t).const_sub (a + b)
  have h4 : HasDerivAt (fun ρ : ℝ => 2 * (1 - ρ ^ 2)) 0 0 := by simpa using h1.const_mul 2
  have h5 := (h2.const_mul (-(J / 2))).sub (h3.fun_div h4 (by norm_num))
  convert h5 using 1
  ring

end Score

/-! ### The spread of the null -/

section Null

variable {J : ℕ}

/-- The correlation of two maps with `J` modes. -/
noncomputable def flatCorr (y z : Fin J → ℝ) : ℝ := (y ⬝ᵥ z) / √((y ⬝ᵥ y) * (z ⬝ᵥ z))

lemma flatCorr_sq (y z : Fin J → ℝ) :
    flatCorr y z ^ 2 = (y ⬝ᵥ z) ^ 2 / ((y ⬝ᵥ y) * (z ⬝ᵥ z)) := by
  rw [flatCorr, div_pow, Real.sq_sqrt (mul_nonneg (dot_nonneg' y) (dot_nonneg' z))]

lemma flatCorr_abs_le (y z : Fin J → ℝ) : |flatCorr y z| ≤ 1 := by
  rw [← sq_le_one_iff_abs_le_one, flatCorr_sq]
  refine div_le_one_of_le₀ ?_ (mul_nonneg (dot_nonneg' y) (dot_nonneg' z))
  have h := sum_mul_sq_le_sq_mul_sq univ y z
  simpa [dotProduct, sq] using h

lemma measurable_flatCorr : Measurable fun p : (Fin J → ℝ) × (Fin J → ℝ) => flatCorr p.1 p.2 := by
  have h : ∀ {f g : (Fin J → ℝ) × (Fin J → ℝ) → Fin J → ℝ}, Continuous f → Continuous g →
      Measurable fun p => f p ⬝ᵥ g p := fun hf hg => (hf.dotProduct hg).measurable
  exact (h continuous_fst continuous_snd).div
    ((h continuous_fst continuous_fst).mul (h continuous_snd continuous_snd)).sqrt

lemma measurable_flatCorr_left (z : Fin J → ℝ) : Measurable fun y => flatCorr y z :=
  Measurable.comp (g := fun p : (Fin J → ℝ) × (Fin J → ℝ) => flatCorr p.1 p.2)
    (f := fun y => (y, z)) measurable_flatCorr measurable_prodMk_right

/-- White noise may be rotated at random before a statistic is computed. -/
lemma noise_average {f : (Fin J → ℝ) → ℝ} (hf : Measurable f) (hb : ∀ y, |f y| ≤ 1) :
    ∫ y, f y ∂noise (Fin J)
      = ∫ y, ∫ R, f (mat R.1 *ᵥ y) ∂haarProb (groupRot J) ∂noise (Fin J) := by
  have hc : Continuous fun p : (Fin J → ℝ) × groupRot J => mat p.2.1 *ᵥ p.1 :=
    (continuous_subtypeVal.comp (continuous_subtypeVal.comp continuous_snd)).matrix_mulVec
      continuous_fst
  have hi : Integrable (Function.uncurry fun (y : Fin J → ℝ) (R : groupRot J) =>
      f (mat R.1 *ᵥ y)) ((noise (Fin J)).prod (haarProb (groupRot J))) :=
    Integrable.of_bound (hf.comp hc.measurable).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun p => hb _)
  have h1 : ∀ R : groupRot J, ∫ y, f (mat R.1 *ᵥ y) ∂noise (Fin J) = ∫ y, f y ∂noise (Fin J) := by
    intro R
    have hm : Measurable fun y : Fin J → ℝ => mat R.1 *ᵥ y :=
      (continuous_const.matrix_mulVec continuous_id).measurable
    have h2 := integral_map (μ := noise (Fin J)) hm.aemeasurable (f := f) hf.aestronglyMeasurable
    rw [← h2]
    exact congrArg (fun μ : Measure (Fin J → ℝ) => ∫ y, f y ∂μ) (gaussian_orth R.1)
  rw [integral_integral_swap hi]
  simp [h1]

lemma noise_ne_zero (hJ : 0 < J) : ∀ᵐ y ∂noise (Fin J), y ≠ 0 := by
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have h := Measure.ae_eval_ne (μ := fun _ : Fin J => gaussianReal 0 1) ⟨0, hJ⟩ 0
  exact h.mono fun y hy h0 => hy (by rw [h0]; rfl)

/-- For white maps `r` has null mean zero. -/
theorem null_corr_mean (z : Fin J → ℝ) : ∫ y, flatCorr y z ∂noise (Fin J) = 0 := by
  rw [noise_average (f := fun y => flatCorr y z) (measurable_flatCorr_left z) fun y => flatCorr_abs_le y z]
  have h : ∀ y : Fin J → ℝ, ∫ R, flatCorr (mat R.1 *ᵥ y) z ∂haarProb (groupRot J) = 0 := by
    intro y
    simp only [flatCorr, orth_dotProduct]
    rw [integral_div, mean_dot, zero_div]
  simp [h]

/-- For white maps `r` has null variance `1 / J`, for any fixed second map. -/
theorem null_corr_sq (hJ : 0 < J) {z : Fin J → ℝ} (hz : z ≠ 0) :
    ∫ y, flatCorr y z ^ 2 ∂noise (Fin J) = 1 / J := by
  have hb : ∀ y, |flatCorr y z ^ 2| ≤ 1 := fun y => by
    rw [abs_pow]; exact pow_le_one₀ (abs_nonneg _) (flatCorr_abs_le y z)
  have hpos : ∀ {x : Fin J → ℝ}, x ≠ 0 → x ⬝ᵥ x ≠ 0 := fun hx h =>
    hx (dotProduct_self_eq_zero.mp h)
  rw [noise_average (f := fun y => flatCorr y z ^ 2) ((measurable_flatCorr_left z).pow_const 2) hb]
  have h : ∀ᵐ y ∂noise (Fin J), ∫ R, flatCorr (mat R.1 *ᵥ y) z ^ 2 ∂haarProb (groupRot J)
      = 1 / J := by
    filter_upwards [noise_ne_zero hJ] with y hy
    simp only [flatCorr_sq, orth_dotProduct]
    rw [integral_div, second_dot]
    have h1 := hpos hy
    have h2 := hpos hz
    field_simp
  rw [integral_congr_ae h]
  simp

/-- The same when both maps are white and independent. -/
theorem null_corr_sq_pair (hJ : 0 < J) :
    ∫ p, flatCorr p.1 p.2 ^ 2 ∂(noise (Fin J)).prod (noise (Fin J)) = 1 / J := by
  have hi : Integrable (fun p : (Fin J → ℝ) × (Fin J → ℝ) => flatCorr p.1 p.2 ^ 2)
      ((noise (Fin J)).prod (noise (Fin J))) :=
    Integrable.of_bound (measurable_flatCorr.pow_const 2).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun p => by
        rw [Real.norm_eq_abs, abs_pow]
        exact pow_le_one₀ (abs_nonneg _) (flatCorr_abs_le _ _))
  rw [integral_prod_symm _ hi, integral_congr_ae ((noise_ne_zero hJ).mono fun z hz => null_corr_sq hJ hz)]
  simp

end Null

end Eigenstrapping
