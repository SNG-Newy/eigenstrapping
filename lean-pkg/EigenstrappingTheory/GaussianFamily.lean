import EigenstrappingTheory.HomogeneousMaps
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Calculus.FDeriv.Analytic
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-!
# Gaussian expectations as functions of the covariance

* `ExpFamily.analyticAt` : `v ↦ ∫ g exp(q v) dμ` is analytic at zero when `q` is linear in `v` and
  `exp(r s)` is integrable, where `|q v x| ≤ ‖v‖ s x`. Its derivative is `v ↦ ∫ g (q v) dμ`.
* `gaussCov A` : the law `N(0, A)`. `gaussCov_density` gives its density and `gaussCov_moments` its
  mean and covariance.
* `pair_ratio` : the expectation of any function under `N(0, A) × N(0, B)` as a ratio of two such
  integrals under `N(0, A₀) × N(0, B₀)`, with `q K x = ½ xᵀ K x` and `K = A₀⁻¹ - A⁻¹`.
* `pair_analytic` : the expectation of any bounded function of two independent Gaussian vectors is
  analytic in their covariances.
* `gauss_hasDerivAt` : its derivative in one covariance.

These are the analytic steps of Theorem 4 and Proposition 2.
-/

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped Topology ENNReal NNReal MatrixOrder Matrix.Norms.L2Operator

namespace Eigenstrapping

section Analytic

variable {E V : Type*} [MeasurableSpace E] [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- An exponential family: exponents `q v` linear in the parameter `v` and dominated by `‖v‖ s`,
with `exp(r s)` integrable. -/
structure ExpFamily (μ : Measure E) (q : V → E → ℝ) (s : E → ℝ) (r : ℝ≥0) : Prop where
  add : ∀ v w x, q (v + w) x = q v x + q w x
  smul : ∀ (c : ℝ) v x, q (c • v) x = c * q v x
  meas : ∀ v, Measurable (q v)
  bound : ∀ v x, |q v x| ≤ ‖v‖ * s x
  nonneg : ∀ x, 0 ≤ s x
  smeas : Measurable s
  pos : 0 < r
  int : Integrable (fun x => Real.exp (r * s x)) μ

namespace ExpFamily

variable {μ : Measure E} {q : V → E → ℝ} {s : E → ℝ} {r : ℝ≥0} {g : E → ℝ}

lemma term_le (h : ExpFamily μ q s r) (hb : ∀ x, |g x| ≤ 1) {k : ℕ} (v : Fin k → V) (x : E) :
    ‖g x * ((k.factorial : ℝ)⁻¹ * ∏ i, q (v i) x)‖
      ≤ ((r : ℝ)⁻¹ ^ k * ∏ i, ‖v i‖) * Real.exp (r * s x) := by
  have hr : (0 : ℝ) < r := by exact_mod_cast h.pos
  have h1 : ∏ i, |q (v i) x| ≤ (∏ i, ‖v i‖) * s x ^ k := by
    calc ∏ i, |q (v i) x| ≤ ∏ i, (‖v i‖ * s x) :=
          prod_le_prod₀ (fun i _ => abs_nonneg _) fun i _ => h.bound _ _
      _ = _ := by rw [prod_mul_distrib, prod_const, card_univ, Fintype.card_fin]
  have h2 : (k.factorial : ℝ)⁻¹ * s x ^ k ≤ (r : ℝ)⁻¹ ^ k * Real.exp (r * s x) := by
    have h3 := Real.pow_div_factorial_le_exp (r * s x) (mul_nonneg hr.le (h.nonneg x)) k
    rw [inv_pow, inv_mul_eq_div, inv_mul_eq_div, le_div_iff₀ (by positivity)]
    calc s x ^ k / k.factorial * r ^ k = (r * s x) ^ k / k.factorial := by rw [mul_pow]; ring
      _ ≤ _ := h3
  rw [norm_mul, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs, abs_prod,
    abs_of_pos (by positivity : (0 : ℝ) < (k.factorial : ℝ)⁻¹)]
  have hp : 0 ≤ ∏ i, ‖v i‖ := prod_nonneg fun i _ => norm_nonneg _
  calc |g x| * ((k.factorial : ℝ)⁻¹ * ∏ i, |q (v i) x|)
      ≤ 1 * ((k.factorial : ℝ)⁻¹ * ((∏ i, ‖v i‖) * s x ^ k)) := by
        refine mul_le_mul (hb x) (mul_le_mul_of_nonneg_left h1 (by positivity)) ?_ one_pos.le
        exact mul_nonneg (by positivity) (prod_nonneg fun i _ => abs_nonneg _)
    _ = (∏ i, ‖v i‖) * ((k.factorial : ℝ)⁻¹ * s x ^ k) := by ring
    _ ≤ (∏ i, ‖v i‖) * ((r : ℝ)⁻¹ ^ k * Real.exp (r * s x)) := mul_le_mul_of_nonneg_left h2 hp
    _ = _ := by ring

lemma term_measurable (h : ExpFamily μ q s r) (hg : Measurable g) {k : ℕ} (v : Fin k → V) :
    Measurable fun x => g x * ((k.factorial : ℝ)⁻¹ * ∏ i, q (v i) x) :=
  hg.mul ((Finset.measurable_fun_prod _ fun i _ => h.meas (v i)).const_mul _)

lemma term_integrable (h : ExpFamily μ q s r) (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) {k : ℕ}
    (v : Fin k → V) : Integrable (fun x => g x * ((k.factorial : ℝ)⁻¹ * ∏ i, q (v i) x)) μ :=
  (h.int.const_mul _).mono' (h.term_measurable hg v).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => h.term_le hb v x)

omit [MeasurableSpace E] [NormedAddCommGroup V] [NormedSpace ℝ V] in
lemma prod_update {k : ℕ} [DecidableEq (Fin k)] (v : Fin k → V) (i : Fin k) (a : V) (x : E) :
    ∏ j, q (Function.update v i a j) x = q a x * ∏ j ∈ univ \ {i}, q (v j) x := by
  have : (fun j => q (Function.update v i a j) x)
      = Function.update (fun j => q (v j) x) i (q a x) := by
    funext j
    by_cases hj : j = i
    · subst hj; simp
    · simp [Function.update_of_ne hj]
  rw [this, prod_update_of_mem (mem_univ i)]

/-- The `k`-th Taylor coefficient, `(v₁, …, v_k) ↦ (1/k!) ∫ g ∏ q(v_i) dμ`. -/
noncomputable def coef (h : ExpFamily μ q s r) (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) (k : ℕ) :
    ContinuousMultilinearMap ℝ (fun _ : Fin k => V) ℝ :=
  MultilinearMap.mkContinuous
    { toFun := fun v => ∫ x, g x * ((k.factorial : ℝ)⁻¹ * ∏ i, q (v i) x) ∂μ
      map_update_add' := fun {_} v i a b => by
        rw [← integral_add (h.term_integrable hg hb _) (h.term_integrable hg hb _)]
        refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
        simp only [prod_update, h.add]; ring
      map_update_smul' := fun {_} v i c a => by
        rw [smul_eq_mul, ← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
        simp only [prod_update, h.smul, RingHom.id_apply]; ring }
    ((r : ℝ)⁻¹ ^ k * ∫ x, Real.exp (r * s x) ∂μ) fun v => by
      refine (norm_integral_le_of_norm_le (h.int.const_mul _)
        (Filter.Eventually.of_forall fun x => h.term_le hb v x)).trans (le_of_eq ?_)
      rw [integral_const_mul]; ring

lemma coef_apply (h : ExpFamily μ q s r) (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) (k : ℕ)
    (v : Fin k → V) :
    h.coef hg hb k v = ∫ x, g x * ((k.factorial : ℝ)⁻¹ * ∏ i, q (v i) x) ∂μ := rfl

/-- The Taylor series converges to the integral on a ball of radius `r`. -/
theorem hasFPowerSeries (h : ExpFamily μ q s r) (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) :
    HasFPowerSeriesOnBall (fun v => ∫ x, g x * Real.exp (q v x) ∂μ)
      (fun k => h.coef hg hb k) 0 r := by
  have hr : (0 : ℝ) < r := by exact_mod_cast h.pos
  have hI : 0 ≤ ∫ x, Real.exp (r * s x) ∂μ := integral_nonneg fun x => (Real.exp_pos _).le
  refine ⟨?_, by exact_mod_cast h.pos, fun {y} hy => ?_⟩
  · refine FormalMultilinearSeries.le_radius_of_bound _ (∫ x, Real.exp (r * s x) ∂μ) fun k => ?_
    have h1 : ‖h.coef hg hb k‖ ≤ (r : ℝ)⁻¹ ^ k * ∫ x, Real.exp (r * s x) ∂μ :=
      MultilinearMap.mkContinuous_norm_le _ (by positivity) _
    calc ‖h.coef hg hb k‖ * (r : ℝ) ^ k
        ≤ (r : ℝ)⁻¹ ^ k * (∫ x, Real.exp (r * s x) ∂μ) * (r : ℝ) ^ k :=
          mul_le_mul_of_nonneg_right h1 (by positivity)
      _ = _ := by rw [inv_pow]; field_simp
  · have hy' : ‖y‖ < r := by
      have := Metric.mem_eball.mp hy
      rw [edist_zero_right] at this
      exact_mod_cast this
    rw [zero_add]
    simp only [coef_apply, prod_const, card_univ, Fintype.card_fin]
    have hle : ∀ x, ‖y‖ * s x ≤ r * s x := fun x =>
      mul_le_mul_of_nonneg_right hy'.le (h.nonneg x)
    refine hasSum_integral_of_dominated_convergence
      (fun k x => (‖y‖ * s x) ^ k / k.factorial) (fun k => ?_) (fun k => ?_) ?_ ?_ ?_
    · exact (hg.mul (((h.meas y).pow_const k).const_mul _)).aestronglyMeasurable
    · refine Filter.Eventually.of_forall fun x => ?_
      rw [norm_mul, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, norm_pow, Real.norm_eq_abs,
        abs_of_pos (by positivity : (0 : ℝ) < (k.factorial : ℝ)⁻¹)]
      calc |g x| * ((k.factorial : ℝ)⁻¹ * |q y x| ^ k)
          ≤ 1 * ((k.factorial : ℝ)⁻¹ * (‖y‖ * s x) ^ k) := by
            refine mul_le_mul (hb x) (mul_le_mul_of_nonneg_left
              (pow_le_pow_left₀ (abs_nonneg _) (h.bound y x) k) (by positivity)) (by positivity)
              one_pos.le
        _ = _ := by ring
    · exact Filter.Eventually.of_forall fun x => Real.summable_pow_div_factorial _
    · have e : ∀ x, ∑' k : ℕ, (‖y‖ * s x) ^ k / k.factorial = Real.exp (‖y‖ * s x) := fun x => by
        rw [Real.exp_eq_exp_ℝ, NormedSpace.exp_eq_tsum_div]
      simp only [e]
      refine h.int.mono' ((h.smeas.const_mul _).exp).aestronglyMeasurable
        (Filter.Eventually.of_forall fun x => ?_)
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_le_exp.mpr (hle x)
    · refine Filter.Eventually.of_forall fun x => HasSum.mul_left (g x) ?_
      have h1 := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) (q y x)
      rw [← Real.exp_eq_exp_ℝ] at h1
      exact h1.congr_fun fun k => by rw [div_eq_inv_mul]

theorem analyticAt (h : ExpFamily μ q s r) (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) :
    AnalyticAt ℝ (fun v => ∫ x, g x * Real.exp (q v x) ∂μ) 0 :=
  (h.hasFPowerSeries hg hb).analyticAt

/-- The derivative at zero is `v ↦ ∫ g (q v) dμ`. -/
theorem fderiv_eq (h : ExpFamily μ q s r) (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) (v : V) :
    fderiv ℝ (fun v => ∫ x, g x * Real.exp (q v x) ∂μ) 0 v = ∫ x, g x * q v x ∂μ := by
  rw [(h.hasFPowerSeries hg hb).hasFPowerSeriesAt.fderiv_eq]
  change h.coef hg hb 1 _ = _
  rw [coef_apply]
  simp

end ExpFamily

end Analytic

section Density

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- White noise. -/
noncomputable def noise (ι : Type*) [Fintype ι] : Measure (ι → ℝ) :=
  Measure.pi fun _ : ι => gaussianReal 0 1

instance : IsProbabilityMeasure (noise ι) := by unfold noise; infer_instance

instance : IsGaussian (noise ι) := by
  have h := map_pi_eq_stdGaussian (ι := ι)
  have e : noise ι = (stdGaussian (EuclideanSpace ℝ ι)).map
      (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ) := by
    rw [← h, Measure.map_map (by fun_prop) (by fun_prop)]
    exact Measure.map_id.symm
  rw [e]; infer_instance

/-- The centred Gaussian law with covariance `A`: the law of `√A w` for white noise `w`. -/
noncomputable def gaussCov (A : Matrix ι ι ℝ) : Measure (ι → ℝ) :=
  (noise ι).map (CFC.sqrt A).mulVecLin

omit [DecidableEq ι] in
lemma measurable_mulVecLin (F : Matrix ι ι ℝ) : Measurable F.mulVecLin :=
  (LinearMap.continuous_on_pi _).measurable

instance (A : Matrix ι ι ℝ) : IsProbabilityMeasure (gaussCov A) := by
  unfold gaussCov; infer_instance

instance (A : Matrix ι ι ℝ) : IsGaussian (gaussCov A) := by
  have : gaussCov A = (noise ι).map (LinearMap.toContinuousLinearMap (CFC.sqrt A).mulVecLin) := rfl
  rw [this]; infer_instance

/-- The quadratic form `½ xᵀ K x`. -/
noncomputable def quad (K : Matrix ι ι ℝ) (x : ι → ℝ) : ℝ := 1 / 2 * (x ⬝ᵥ K *ᵥ x)

omit [DecidableEq ι] in
lemma continuous_quad (K : Matrix ι ι ℝ) : Continuous (quad K) := by
  unfold quad
  exact continuous_const.mul (continuous_id.dotProduct (continuous_const.matrix_mulVec continuous_id))

omit [DecidableEq ι] in
lemma noise_density : noise ι = volume.withDensity
    fun x => ENNReal.ofReal (∏ i, gaussianPDFReal 0 1 (x i)) := by
  refine Measure.pi_eq fun s hs => ?_
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), volume_pi, Measure.restrict_pi_pi,
    ← ofReal_integral_eq_lintegral_ofReal
      (Integrable.fintype_prod fun i => (integrable_gaussianPDFReal 0 1).restrict)
      (Filter.Eventually.of_forall fun x => prod_nonneg fun i _ => gaussianPDFReal_nonneg _ _ _),
    integral_fintype_prod_eq_prod (𝕜 := ℝ) (fun _ x => gaussianPDFReal 0 1 x),
    ENNReal.ofReal_prod_of_nonneg fun i _ =>
      integral_nonneg fun x => gaussianPDFReal_nonneg _ _ _]
  exact prod_congr rfl fun i _ => (gaussianReal_apply_eq_integral 0 one_ne_zero (s i)).symm

omit [DecidableEq ι] in
lemma prod_pdf (x : ι → ℝ) : ∏ i, gaussianPDFReal 0 1 (x i)
    = (√(2 * Real.pi))⁻¹ ^ Fintype.card ι * Real.exp (-(1 / 2 * (x ⬝ᵥ x))) := by
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  rw [prod_mul_distrib, prod_const, card_univ, ← Real.exp_sum]
  congr 2
  rw [dotProduct, mul_sum, ← sum_neg_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- The square root of a positive definite matrix is invertible and squares to it. -/
lemma sqrt_facts {A : Matrix ι ι ℝ} (hA : A.PosDef) :
    CFC.sqrt A * (CFC.sqrt A)ᵀ = A ∧ (CFC.sqrt A).det ≠ 0 := by
  have h0 : (CFC.sqrt A)ᵀ = CFC.sqrt A := by
    have := (Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg A)).isHermitian
    rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  have h1 : CFC.sqrt A * CFC.sqrt A = A :=
    CFC.sqrt_mul_sqrt_self A (Matrix.nonneg_iff_posSemidef.mpr hA.posSemidef)
  refine ⟨by rw [h0, h1], fun h => hA.det_pos.ne' ?_⟩
  rw [← h1, det_mul, h, zero_mul]

/-- The density of a centred Gaussian law with positive definite covariance. -/
theorem gaussCov_density {A : Matrix ι ι ℝ} (hA : A.PosDef) :
    ∃ c : ℝ≥0, 0 < c ∧ gaussCov A = volume.withDensity
      fun x => (c : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-quad A⁻¹ x)) := by
  obtain ⟨hF, hd⟩ := sqrt_facts hA
  set F := CFC.sqrt A with hFdef
  have hu : IsUnit F.det := isUnit_iff_ne_zero.mpr hd
  have hinv : ∀ w, F⁻¹ *ᵥ (F *ᵥ w) = w := fun w => by
    rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have hq : ∀ w, quad A⁻¹ (F *ᵥ w) = 1 / 2 * (w ⬝ᵥ w) := fun w => by
    have h1 : A⁻¹ = (F⁻¹)ᵀ * F⁻¹ := by
      conv_lhs => rw [← hF]
      rw [Matrix.mul_inv_rev, transpose_nonsing_inv]
    rw [quad, h1, ← mulVec_mulVec, hinv, dotProduct_mulVec, vecMul_transpose, hinv]
  have hp : (0 : ℝ) < (√(2 * Real.pi))⁻¹ ^ Fintype.card ι := by positivity
  have hdp : 0 < |F.det⁻¹| := abs_pos.mpr (inv_ne_zero hd)
  let a : ℝ := (√(2 * Real.pi))⁻¹ ^ Fintype.card ι
  refine ⟨Real.toNNReal (a * |F.det⁻¹|), Real.toNNReal_pos.mpr (mul_pos hp hdp), ?_⟩
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hm : Measurable fun x : ι → ℝ => ENNReal.ofReal (Real.exp (-quad A⁻¹ x)) :=
    (continuous_quad _).measurable.neg.exp.ennreal_ofReal
  have hmp : Measurable fun x : ι → ℝ => ENNReal.ofReal (∏ i, gaussianPDFReal 0 1 (x i)) := by
    simp only [prod_pdf]
    refine (Measurable.const_mul ?_ _).ennreal_ofReal
    exact (measurable_const.mul
      (continuous_id.dotProduct continuous_id : Continuous fun x : ι → ℝ => x ⬝ᵥ x).measurable).neg.exp
  have hc : ((Real.toNNReal (a * |F.det⁻¹|) : ℝ≥0) : ℝ≥0∞)
      = ENNReal.ofReal a * ENNReal.ofReal |F.det⁻¹| := by
    rw [← ENNReal.ofReal_mul hp.le]; rfl
  rw [gaussCov, lintegral_map hf (measurable_mulVecLin _), noise_density,
    lintegral_withDensity_eq_lintegral_mul _ (hm.const_mul _) hf]
  have h1 := lintegral_withDensity_eq_lintegral_mul volume hmp (hf.comp (measurable_mulVecLin F))
  simp only [Function.comp_apply] at h1
  rw [← hFdef, h1]
  have hvol := Real.map_matrix_volume_pi_eq_smul_volume_pi hd
  have h2 : ∀ g : (ι → ℝ) → ℝ≥0∞, Measurable g →
      ∫⁻ w, g (F *ᵥ w) = ENNReal.ofReal |F.det⁻¹| * ∫⁻ x, g x := fun g hg => by
    have h3 := lintegral_map (μ := volume) hg (measurable_mulVecLin F)
    rw [hvol, lintegral_smul_measure, smul_eq_mul] at h3
    exact h3.symm
  have h4 := h2 (fun x => ENNReal.ofReal a * (ENNReal.ofReal (Real.exp (-quad A⁻¹ x)) * f x))
    ((hm.mul hf).const_mul _)
  calc _ = ∫⁻ w, ENNReal.ofReal a
          * (ENNReal.ofReal (Real.exp (-quad A⁻¹ (F *ᵥ w))) * f (F *ᵥ w)) := by
        refine lintegral_congr fun w => ?_
        simp only [Pi.mul_apply, Function.comp_apply, mulVecLin_apply]
        rw [prod_pdf, ENNReal.ofReal_mul hp.le, hq, mul_assoc]
    _ = _ := by
        have hmf : Measurable fun x => ENNReal.ofReal (Real.exp (-quad A⁻¹ x)) * f x := hm.mul hf
        rw [h4, hc, ← lintegral_const_mul _ (hmf.const_mul _)]
        refine lintegral_congr fun x => ?_
        simp only [Pi.mul_apply]
        ring

/-- Changing the covariance from `A₀` to `A` multiplies the law by `exp(½ xᵀ(A₀⁻¹ - A⁻¹)x)`,
up to a constant. -/
theorem gaussCov_tilt {A₀ A : Matrix ι ι ℝ} (h₀ : A₀.PosDef) (hA : A.PosDef) :
    ∃ c : ℝ≥0, 0 < c ∧ (gaussCov A₀).withDensity
      (fun x => ENNReal.ofReal (Real.exp (quad (A₀⁻¹ - A⁻¹) x))) = (c : ℝ≥0∞) • gaussCov A := by
  obtain ⟨c₀, hc₀, e₀⟩ := gaussCov_density h₀
  obtain ⟨c, hc, e⟩ := gaussCov_density hA
  have hm : ∀ K : Matrix ι ι ℝ, Measurable fun x : ι → ℝ => ENNReal.ofReal (Real.exp (quad K x)) :=
    fun K => (continuous_quad _).measurable.exp.ennreal_ofReal
  have hm' : ∀ K : Matrix ι ι ℝ,
      Measurable fun x : ι → ℝ => ENNReal.ofReal (Real.exp (-quad K x)) :=
    fun K => (continuous_quad _).measurable.neg.exp.ennreal_ofReal
  refine ⟨c₀ / c, div_pos hc₀ hc, ?_⟩
  rw [e₀, e, ← withDensity_mul _ ((hm' _).const_mul _) (hm _), ← withDensity_smul _
    ((hm' _).const_mul _)]
  congr 1
  funext x
  simp only [Pi.mul_apply, Pi.smul_apply, smul_eq_mul]
  rw [mul_assoc, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add, ← mul_assoc,
    ← ENNReal.coe_mul, div_mul_cancel₀ _ hc.ne']
  congr 4
  simp only [quad, sub_mulVec, dotProduct_sub]
  ring

lemma gaussCov_eq (A : Matrix ι ι ℝ) :
    gaussCov A = (multivariateGaussian (0 : EuclideanSpace ℝ ι) A).map (WithLp.ofLp) := by
  rw [multivariateGaussian, ← map_pi_eq_stdGaussian, Measure.map_map (by fun_prop) (by fun_prop),
    Measure.map_map (by fun_prop) (by fun_prop)]
  refine congrArg (fun f => (noise ι).map f) (funext fun w => ?_)
  simp [Function.comp_apply]

/-- The covariance of `gaussCov A` is `A`, and its mean is zero. -/
theorem gaussCov_moments {A : Matrix ι ι ℝ} (hA : A.PosDef) :
    ∫ x, x ∂gaussCov A = 0 ∧ ∀ i j, ∫ x, x i * x j ∂gaussCov A = A i j := by
  have hid : Integrable (fun x : ι → ℝ => x) (gaussCov A) := IsGaussian.integrable_id
  have hev : ∀ i, ∫ x, x i ∂gaussCov A = 0 := fun i => by
    have h1 := integral_map (μ := multivariateGaussian (0 : EuclideanSpace ℝ ι) A)
      (φ := WithLp.ofLp) (f := fun x : ι → ℝ => x i) (by fun_prop)
      (measurable_pi_apply i).aestronglyMeasurable
    rw [gaussCov_eq, h1]
    have h2 := (EuclideanSpace.proj (𝕜 := ℝ) i).integral_comp_comm
      (μ := multivariateGaussian (0 : EuclideanSpace ℝ ι) A) (φ := fun x => x)
      IsGaussian.integrable_id
    rw [integral_id_multivariateGaussian] at h2
    simpa using h2
  refine ⟨funext fun i => ?_, fun i j => ?_⟩
  · have := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ) i).integral_comp_comm hid
    simpa [hev] using this.symm
  · have hc := covariance_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ ι)) hA.posSemidef i j
    have h1 := integral_map (μ := multivariateGaussian (0 : EuclideanSpace ℝ ι) A)
      (φ := WithLp.ofLp) (f := fun x : ι → ℝ => x i * x j) (by fun_prop)
      ((measurable_pi_apply i).mul (measurable_pi_apply j)).aestronglyMeasurable
    have h2 : ∀ i, ∫ x, x i ∂multivariateGaussian (0 : EuclideanSpace ℝ ι) A = 0 := fun i => by
      have h := integral_map (μ := multivariateGaussian (0 : EuclideanSpace ℝ ι) A)
        (φ := WithLp.ofLp) (f := fun x : ι → ℝ => x i) (by fun_prop)
        (measurable_pi_apply i).aestronglyMeasurable
      rw [← h, ← gaussCov_eq, hev]
    rw [gaussCov_eq, h1, ← hc, covariance]
    simp only [h2, sub_zero]

end Density

section Perturb

variable {ι ι' : Type*} [Fintype ι] [DecidableEq ι] [Fintype ι'] [DecidableEq ι']

omit [DecidableEq ι] in
lemma norm_toLp_sq (x : ι → ℝ) : ‖WithLp.toLp 2 x‖ ^ 2 = x ⬝ᵥ x := by
  rw [EuclideanSpace.norm_sq_eq, dotProduct]
  exact sum_congr rfl fun i _ => by simp [sq]

lemma abs_form_le (K : Matrix ι ι ℝ) (x : ι → ℝ) : |x ⬝ᵥ K *ᵥ x| ≤ ‖K‖ * (x ⬝ᵥ x) := by
  have h1 : x ⬝ᵥ K *ᵥ x = inner ℝ (WithLp.toLp 2 (K *ᵥ x)) (WithLp.toLp 2 x) := by
    rw [EuclideanSpace.inner_toLp_toLp]; simp
  rw [h1]
  calc _ ≤ ‖WithLp.toLp 2 (K *ᵥ x)‖ * ‖WithLp.toLp 2 x‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖K‖ * ‖WithLp.toLp 2 x‖ * ‖WithLp.toLp 2 x‖ :=
        mul_le_mul_of_nonneg_right (l2_opNorm_mulVec K x) (norm_nonneg _)
    _ = _ := by rw [mul_assoc, ← sq, norm_toLp_sq]

omit [DecidableEq ι] in
lemma dot_nonneg' (x : ι → ℝ) : 0 ≤ x ⬝ᵥ x := by rw [← norm_toLp_sq]; positivity

lemma abs_quad_le (K : Matrix ι ι ℝ) (x : ι → ℝ) : |quad K x| ≤ ‖K‖ * (1 / 2 * (x ⬝ᵥ x)) := by
  rw [quad, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
  linarith [abs_form_le K x]

/-- A symmetric perturbation of a positive definite covariance is positive definite when it is
small enough. -/
theorem posDef_perturb {A₀ E : Matrix ι ι ℝ} (h₀ : A₀.PosDef) (hE : E.IsSymm) :
    ∀ᶠ ε in 𝓝 (0 : ℝ), (A₀ + ε • E).PosDef := by
  obtain ⟨hF, hd⟩ := sqrt_facts h₀
  set F := CFC.sqrt A₀
  have hu : IsUnit F.det := isUnit_iff_ne_zero.mpr hd
  have hlow : ∀ x : ι → ℝ, x ⬝ᵥ x ≤ ‖(F⁻¹)ᵀ‖ ^ 2 * (x ⬝ᵥ A₀ *ᵥ x) := fun x => by
    have h1 : x ⬝ᵥ A₀ *ᵥ x = (Fᵀ *ᵥ x) ⬝ᵥ (Fᵀ *ᵥ x) := by
      conv_lhs => rw [← hF]
      rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
    have h2 : (F⁻¹)ᵀ *ᵥ (Fᵀ *ᵥ x) = x := by
      rw [mulVec_mulVec, ← transpose_mul, mul_nonsing_inv _ hu, transpose_one, one_mulVec]
    have h3 := l2_opNorm_mulVec (F⁻¹)ᵀ (Fᵀ *ᵥ x)
    rw [h2] at h3
    rw [h1, ← norm_toLp_sq, ← norm_toLp_sq, ← mul_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) h3 2
  have hlim : Filter.Tendsto (fun ε : ℝ => |ε| * (‖E‖ * ‖(F⁻¹)ᵀ‖ ^ 2)) (𝓝 0) (𝓝 0) := by
    have : Continuous fun ε : ℝ => |ε| * (‖E‖ * ‖(F⁻¹)ᵀ‖ ^ 2) := by fun_prop
    simpa using this.tendsto 0
  filter_upwards [hlim.eventually (gt_mem_nhds one_pos)] with ε hε
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · have hA : A₀ᵀ = A₀ := by
      have := h₀.isHermitian
      rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
    rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, transpose_add, transpose_smul, hA, hE]
  · have hpos : 0 < x ⬝ᵥ A₀ *ᵥ x := by simpa using h₀.dotProduct_mulVec_pos hx
    have h1 := (abs_form_le E x).trans (mul_le_mul_of_nonneg_left (hlow x) (norm_nonneg _))
    have h2 : |ε * (x ⬝ᵥ E *ᵥ x)| ≤ |ε| * (‖E‖ * ‖(F⁻¹)ᵀ‖ ^ 2) * (x ⬝ᵥ A₀ *ᵥ x) := by
      rw [abs_mul]
      calc _ ≤ |ε| * (‖E‖ * (‖(F⁻¹)ᵀ‖ ^ 2 * (x ⬝ᵥ A₀ *ᵥ x))) :=
            mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
        _ = _ := by ring
    have h3 := (abs_le.mp h2).1
    have h4 := mul_lt_mul_of_pos_right hε hpos
    simp only [star_trivial, add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
    linarith

/-- The exponent for a pair of independent Gaussian vectors. -/
noncomputable def pairQuad (K : Matrix ι ι ℝ × Matrix ι' ι' ℝ) (x : (ι → ℝ) × (ι' → ℝ)) : ℝ :=
  quad K.1 x.1 + quad K.2 x.2

omit [DecidableEq ι] in
lemma dot_le_card (y : ι → ℝ) (b : ℝ) (hb : ‖y‖ ≤ b) : y ⬝ᵥ y ≤ Fintype.card ι * b ^ 2 := by
  rw [dotProduct]
  calc ∑ i, y i * y i ≤ ∑ _i : ι, b ^ 2 := sum_le_sum fun i _ => by
        rw [← sq, ← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) ((norm_le_pi_norm y i).trans hb) 2
    _ = _ := by simp

/-- Fernique's theorem supplies the exponential moment. -/
theorem pair_expFamily (A₀ : Matrix ι ι ℝ) (B₀ : Matrix ι' ι' ℝ) :
    ∃ r : ℝ≥0, ExpFamily ((gaussCov A₀).prod (gaussCov B₀)) (pairQuad (ι := ι) (ι' := ι'))
      (fun x => 1 / 2 * (x.1 ⬝ᵥ x.1) + 1 / 2 * (x.2 ⬝ᵥ x.2)) r := by
  obtain ⟨C, hC, hint⟩ := IsGaussian.exists_integrable_exp_sq ((gaussCov A₀).prod (gaussCov B₀))
  let N : ℝ := Fintype.card ι + Fintype.card ι' + 1
  have hN : 0 < N := by positivity
  have hcont : Continuous fun x : (ι → ℝ) × (ι' → ℝ) =>
      1 / 2 * (x.1 ⬝ᵥ x.1) + 1 / 2 * (x.2 ⬝ᵥ x.2) :=
    (continuous_const.mul (continuous_fst.dotProduct continuous_fst)).add
      (continuous_const.mul (continuous_snd.dotProduct continuous_snd))
  refine ⟨⟨C / N, (div_pos hC hN).le⟩, ?_, ?_, ?_, ?_, ?_, hcont.measurable, div_pos hC hN, ?_⟩
  · intro v w x
    simp only [pairQuad, quad, Prod.fst_add, Prod.snd_add, add_mulVec, dotProduct_add]; ring
  · intro c v x
    simp only [pairQuad, quad, Prod.smul_fst, Prod.smul_snd, smul_mulVec, dotProduct_smul,
      smul_eq_mul]; ring
  · exact fun v => (((continuous_quad v.1).comp continuous_fst).add
      ((continuous_quad v.2).comp continuous_snd)).measurable
  · intro v x
    refine (abs_add_le _ _).trans ?_
    rw [mul_add]
    refine add_le_add ((abs_quad_le _ _).trans ?_) ((abs_quad_le _ _).trans ?_)
    · exact mul_le_mul_of_nonneg_right (norm_fst_le v)
        (mul_nonneg (by norm_num) (dot_nonneg' _))
    · exact mul_le_mul_of_nonneg_right (norm_snd_le v)
        (mul_nonneg (by norm_num) (dot_nonneg' _))
  · exact fun x => add_nonneg (mul_nonneg (by norm_num) (dot_nonneg' _))
      (mul_nonneg (by norm_num) (dot_nonneg' _))
  · refine hint.mono' ((hcont.measurable.const_mul _).exp).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    refine Real.exp_le_exp.mpr ?_
    have h1 := dot_le_card x.1 ‖x‖ (norm_fst_le x)
    have h2 := dot_le_card x.2 ‖x‖ (norm_snd_le x)
    have h3 : 1 / 2 * (x.1 ⬝ᵥ x.1) + 1 / 2 * (x.2 ⬝ᵥ x.2) ≤ N * ‖x‖ ^ 2 := by
      have h4 : (0 : ℝ) ≤ Fintype.card ι * ‖x‖ ^ 2 := by positivity
      have h5 : (0 : ℝ) ≤ Fintype.card ι' * ‖x‖ ^ 2 := by positivity
      have h6 : 0 ≤ ‖x‖ ^ 2 := by positivity
      simp only [N]; linarith
    calc C / N * (1 / 2 * (x.1 ⬝ᵥ x.1) + 1 / 2 * (x.2 ⬝ᵥ x.2)) ≤ C / N * (N * ‖x‖ ^ 2) :=
          mul_le_mul_of_nonneg_left h3 (div_pos hC hN).le
      _ = C * ‖x‖ ^ 2 := by field_simp

omit [DecidableEq ι] [DecidableEq ι'] in
lemma measurable_pairQuad (K : Matrix ι ι ℝ × Matrix ι' ι' ℝ) : Measurable (pairQuad K) :=
  (((continuous_quad K.1).comp continuous_fst).add
    ((continuous_quad K.2).comp continuous_snd)).measurable

/-- The expectation under covariances `(A, B)` as a ratio of integrals under `(A₀, B₀)`. -/
theorem pair_ratio {A₀ A : Matrix ι ι ℝ} {B₀ B : Matrix ι' ι' ℝ} (hA₀ : A₀.PosDef) (hA : A.PosDef)
    (hB₀ : B₀.PosDef) (hB : B.PosDef) (g : (ι → ℝ) × (ι' → ℝ) → ℝ) :
    ∫ x, g x ∂(gaussCov A).prod (gaussCov B)
      = (∫ x, g x * Real.exp (pairQuad (A₀⁻¹ - A⁻¹, B₀⁻¹ - B⁻¹) x)
            ∂(gaussCov A₀).prod (gaussCov B₀))
        / ∫ x, 1 * Real.exp (pairQuad (A₀⁻¹ - A⁻¹, B₀⁻¹ - B⁻¹) x)
            ∂(gaussCov A₀).prod (gaussCov B₀) := by
  obtain ⟨a, ha, ea⟩ := gaussCov_tilt hA₀ hA
  obtain ⟨b, hb, eb⟩ := gaussCov_tilt hB₀ hB
  set Q := (A₀⁻¹ - A⁻¹, B₀⁻¹ - B⁻¹)
  have hp : ((gaussCov A₀).prod (gaussCov B₀)).withDensity
      (fun x => ENNReal.ofReal (Real.exp (pairQuad Q x)))
      = ((a * b : ℝ≥0) : ℝ≥0∞) • (gaussCov A).prod (gaussCov B) := by
    have h1 := prod_withDensity (μ := gaussCov A₀) (ν := gaussCov B₀)
      ((continuous_quad Q.1).measurable.exp.ennreal_ofReal)
      ((continuous_quad Q.2).measurable.exp.ennreal_ofReal)
    rw [ea, eb, Measure.prod_smul_left, Measure.prod_smul_right, smul_smul, ← ENNReal.coe_mul] at h1
    rw [h1]
    congr 1
    funext x
    rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]; rfl
  have key : ∀ f : (ι → ℝ) × (ι' → ℝ) → ℝ,
      ∫ x, f x * Real.exp (pairQuad Q x) ∂(gaussCov A₀).prod (gaussCov B₀)
        = (a * b : ℝ) * ∫ x, f x ∂(gaussCov A).prod (gaussCov B) := fun f => by
    have h2 := integral_withDensity_eq_integral_toReal_smul
      (μ := (gaussCov A₀).prod (gaussCov B₀))
      (f := fun x => ENNReal.ofReal (Real.exp (pairQuad Q x)))
      (measurable_pairQuad Q).exp.ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top) f
    rw [hp, integral_smul_measure] at h2
    simp only [ENNReal.coe_toReal, NNReal.coe_mul, smul_eq_mul,
      ENNReal.toReal_ofReal (Real.exp_pos _).le] at h2
    rw [h2]
    exact integral_congr_ae (Filter.Eventually.of_forall fun x => mul_comm _ _)
  have hab : (a * b : ℝ) ≠ 0 := by
    have : 0 < a * b := mul_pos ha hb
    exact_mod_cast this.ne'
  rw [key, key fun _ => 1, mul_div_mul_left _ _ hab]
  simp

/-- The change of precision matrix along `A₀ + ε E`. -/
noncomputable def path (A₀ E : Matrix ι ι ℝ) (ε : ℝ) : Matrix ι ι ℝ := A₀⁻¹ - (A₀ + ε • E)⁻¹

lemma path_zero (A₀ E : Matrix ι ι ℝ) : path A₀ E 0 = 0 := by simp [path]

lemma path_analytic {A₀ : Matrix ι ι ℝ} (h₀ : A₀.PosDef) (E : Matrix ι ι ℝ) :
    AnalyticAt ℝ (path A₀ E) 0 := by
  have hu : IsUnit A₀ := (Matrix.isUnit_iff_isUnit_det _).mpr (isUnit_iff_ne_zero.mpr h₀.det_pos.ne')
  have h1 : AnalyticAt ℝ (fun ε : ℝ => A₀ + ε • E) 0 := by fun_prop
  have h2 : AnalyticAt ℝ (Ring.inverse : Matrix ι ι ℝ → Matrix ι ι ℝ) (A₀ + (0 : ℝ) • E) := by
    rw [zero_smul, add_zero]
    exact analyticAt_inverse hu.unit
  have h3 := (analyticAt_const (𝕜 := ℝ) (v := A₀⁻¹) (x := (0 : ℝ))).sub
    (AnalyticAt.comp (g := Ring.inverse) (f := fun ε : ℝ => A₀ + ε • E) h2 h1)
  refine h3.congr (Filter.Eventually.of_forall fun ε => ?_)
  simp only [path, nonsing_inv_eq_ringInverse]; rfl

lemma path_deriv {A₀ : Matrix ι ι ℝ} (h₀ : A₀.PosDef) (E : Matrix ι ι ℝ) :
    HasDerivAt (path A₀ E) (A₀⁻¹ * E * A₀⁻¹) 0 := by
  have hu : IsUnit A₀ := (Matrix.isUnit_iff_isUnit_det _).mpr (isUnit_iff_ne_zero.mpr h₀.det_pos.ne')
  have h1 : HasDerivAt (fun ε : ℝ => A₀ + ε • E) E 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const E).const_add A₀
  have h2 := hasFDerivAt_ringInverse (𝕜 := ℝ) hu.unit
  have h5 : ((hu.unit⁻¹ : (Matrix ι ι ℝ)ˣ) : Matrix ι ι ℝ) = A₀⁻¹ := by
    rw [nonsing_inv_eq_ringInverse, ← Ring.inverse_unit, IsUnit.unit_spec]
  rw [h5] at h2
  have h3 : HasFDerivAt (Ring.inverse : Matrix ι ι ℝ → Matrix ι ι ℝ)
      (-ContinuousLinearMap.mulLeftRight ℝ (Matrix ι ι ℝ) A₀⁻¹ A₀⁻¹) (A₀ + (0 : ℝ) • E) := by
    rw [zero_smul, add_zero]; exact h2
  have h4 := (h3.comp_hasDerivAt (0 : ℝ) h1).const_sub A₀⁻¹
  refine (h4.congr_of_eventuallyEq (Filter.Eventually.of_forall fun ε => ?_)).congr_deriv ?_
  · simp only [path, nonsing_inv_eq_ringInverse]; rfl
  · simp

/-- The expectation of a bounded function of two independent Gaussian vectors is analytic in the
size of a perturbation of each covariance. -/
theorem pair_analytic {A₀ E : Matrix ι ι ℝ} {B₀ E' : Matrix ι' ι' ℝ} (hA₀ : A₀.PosDef)
    (hB₀ : B₀.PosDef) (hE : E.IsSymm) (hE' : E'.IsSymm) {g : (ι → ℝ) × (ι' → ℝ) → ℝ}
    (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) :
    AnalyticAt ℝ (fun ε : ℝ × ℝ =>
      ∫ x, g x ∂(gaussCov (A₀ + ε.1 • E)).prod (gaussCov (B₀ + ε.2 • E'))) (0, 0) := by
  obtain ⟨r, h⟩ := pair_expFamily A₀ B₀
  let P : ℝ × ℝ → Matrix ι ι ℝ × Matrix ι' ι' ℝ := fun ε => (path A₀ E ε.1, path B₀ E' ε.2)
  have hP0 : P (0, 0) = 0 := by simp only [P, path_zero]; rfl
  have hP : AnalyticAt ℝ P (0, 0) :=
    (AnalyticAt.comp (g := path A₀ E) (f := Prod.fst) (x := ((0, 0) : ℝ × ℝ))
      (path_analytic hA₀ E) analyticAt_fst).prod
      (AnalyticAt.comp (g := path B₀ E') (f := Prod.snd) (x := ((0, 0) : ℝ × ℝ))
        (path_analytic hB₀ E') analyticAt_snd)
  have an : ∀ f : (ι → ℝ) × (ι' → ℝ) → ℝ, Measurable f → (∀ x, |f x| ≤ 1) →
      AnalyticAt ℝ (fun ε => ∫ x, f x * Real.exp (pairQuad (P ε) x)
        ∂(gaussCov A₀).prod (gaussCov B₀)) (0, 0) := fun f hf hf1 => by
    have h1 := h.analyticAt hf hf1
    rw [← hP0] at h1
    exact h1.comp hP
  have h1 := an g hg hb
  have h2 := an (fun _ => 1) measurable_const (by simp)
  refine (h1.div h2 ?_).congr ?_
  · rw [hP0]
    simp [pairQuad, quad]
  · have e1 := (continuous_fst.tendsto ((0, 0) : ℝ × ℝ)).eventually (posDef_perturb hA₀ hE)
    have e2 := (continuous_snd.tendsto ((0, 0) : ℝ × ℝ)).eventually (posDef_perturb hB₀ hE')
    filter_upwards [e1, e2] with ε h3 h4
    exact (pair_ratio hA₀ h3 hB₀ h4 g).symm

/-- The first derivative in the covariance: the covariance of `g` with the score
`½ xᵀ A₀⁻¹ E A₀⁻¹ x`. -/
theorem gauss_hasDerivAt {A₀ E : Matrix ι ι ℝ} (hA₀ : A₀.PosDef) (hE : E.IsSymm)
    {g : (ι → ℝ) → ℝ} (hg : Measurable g) (hb : ∀ x, |g x| ≤ 1) :
    HasDerivAt (fun ε : ℝ => ∫ x, g x ∂gaussCov (A₀ + ε • E))
      (∫ x, g x * quad (A₀⁻¹ * E * A₀⁻¹) x ∂gaussCov A₀
        - (∫ x, g x ∂gaussCov A₀) * ∫ x, quad (A₀⁻¹ * E * A₀⁻¹) x ∂gaussCov A₀) 0 := by
  let B₀ : Matrix (Fin 0) (Fin 0) ℝ := 1
  have hB₀ : B₀.PosDef := Matrix.PosDef.one
  obtain ⟨r, h⟩ := pair_expFamily A₀ B₀
  set K := A₀⁻¹ * E * A₀⁻¹
  let P : ℝ → Matrix ι ι ℝ × Matrix (Fin 0) (Fin 0) ℝ := fun ε => (path A₀ E ε, B₀⁻¹ - B₀⁻¹)
  have hP0 : P 0 = 0 := by simp only [P, path_zero, sub_self]; rfl
  have hP : HasDerivAt P (K, 0) 0 := (path_deriv hA₀ E).prodMk (hasDerivAt_const _ _)
  have hfst : ∀ (A : Matrix ι ι ℝ) (f : (ι → ℝ) → ℝ),
      ∫ x, f x.1 ∂(gaussCov A).prod (gaussCov B₀) = ∫ x, f x ∂gaussCov A := fun A f => by
    rw [integral_fun_fst]; simp
  have an : ∀ f : (ι → ℝ) → ℝ, Measurable f → (∀ x, |f x| ≤ 1) →
      HasDerivAt (fun ε => ∫ x, f x.1 * Real.exp (pairQuad (P ε) x)
        ∂(gaussCov A₀).prod (gaussCov B₀)) (∫ x, f x * quad K x ∂gaussCov A₀) 0 :=
    fun f hf hf1 => by
    have hf' : Measurable fun x : (ι → ℝ) × (Fin 0 → ℝ) => f x.1 := hf.comp measurable_fst
    have h1 := (h.analyticAt hf' fun x => hf1 x.1).differentiableAt.hasFDerivAt
    have h1' := h1
    rw [← hP0] at h1'
    have h2 := h1'.comp_hasDerivAt (0 : ℝ) hP
    rw [hP0, h.fderiv_eq hf' fun x => hf1 x.1] at h2
    have h3 : ∫ x : (ι → ℝ) × (Fin 0 → ℝ), f x.1 * pairQuad (K, 0) x
        ∂(gaussCov A₀).prod (gaussCov B₀) = ∫ x, f x * quad K x ∂gaussCov A₀ := by
      rw [← hfst]
      simp [pairQuad, quad]
    rw [h3] at h2
    exact h2
  have h1 := an g hg hb
  have h2 := an (fun _ => 1) measurable_const (by simp)
  have h0 : ∀ f : (ι → ℝ) → ℝ, ∫ x, f x.1 * Real.exp (pairQuad (P 0) x)
      ∂(gaussCov A₀).prod (gaussCov B₀) = ∫ x, f x ∂gaussCov A₀ := fun f => by
    rw [hP0, ← hfst]; simp [pairQuad, quad]
  have h3 := h1.fun_div h2 (by rw [h0 fun _ => 1]; simp)
  rw [h0 g, h0 fun _ => 1] at h3
  refine (h3.congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [posDef_perturb hA₀ hE] with ε hε
    rw [← hfst]
    exact pair_ratio hA₀ hε hB₀ hB₀ fun x => g x.1
  · simp

end Perturb

end Eigenstrapping
