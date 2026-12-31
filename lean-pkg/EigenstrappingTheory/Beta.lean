import EigenstrappingTheory.Variance
import Mathlib.Probability.Distributions.Beta
import Mathlib.Analysis.SpecialFunctions.Bessel
import Mathlib.Analysis.Calculus.ParametricIntegral

/-!
# The null in closed form

* `tLaw m` : the law of `T` in Theorem 2, where `(1 + T) / 2` has the
  `Beta((m - 1) / 2, (m - 1) / 2)` distribution for `m ≥ 2` and `T = ±1` for `m = 1`.
* `null_law` : Theorem 2. The surrogate null is the law of `∑ |u_Λ| |w_Λ| T_Λ` with independent
  `T_Λ`.
* `tLaw_mean`, `tLaw_variance` : `T` has mean zero and variance `1 / m`.
* `charFun_null`, `charFun_null_bessel` : its characteristic function, a product of Bessel functions.
-/

open MeasureTheory Measure Matrix Finset ProbabilityTheory
open scoped Topology

namespace Eigenstrapping

/-! ### Rotation by any angle in a coordinate plane -/

section PlaneRotation

variable {m : ℕ}

/-- Rotation by the angle `θ` in the plane of coordinates `i` and `k`. -/
noncomputable def planeMat (i k : Fin m) (θ : ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of fun a b =>
    if a = i then (if b = i then Real.cos θ else if b = k then Real.sin θ else 0)
    else if a = k then (if b = i then -Real.sin θ else if b = k then Real.cos θ else 0)
    else if a = b then 1 else 0

lemma planeMat_mulVec {i k : Fin m} (h : i ≠ k) (θ : ℝ) (v : Fin m → ℝ) (a : Fin m) :
    (planeMat i k θ *ᵥ v) a =
      if a = i then Real.cos θ * v i + Real.sin θ * v k
      else if a = k then -Real.sin θ * v i + Real.cos θ * v k else v a := by
  have two : ∀ p q : ℝ, ∑ b, (if b = i then p else if b = k then q else 0) * v b
      = p * v i + q * v k := fun p q => by
    have : ∀ b, (if b = i then p else if b = k then q else 0) * v b
        = (if b = i then p * v i else 0) + if b = k then q * v k else 0 := fun b => by
      by_cases h1 : b = i
      · subst h1; simp [h]
      · by_cases h2 : b = k
        · subst h2; simp [h1]
        · simp [h1, h2]
    simp only [this, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]
  simp only [mulVec, dotProduct, planeMat, Matrix.of_apply]
  split_ifs with h1 h2
  · exact two _ _
  · exact two _ _
  · simp

lemma planeMat_add {i k : Fin m} (h : i ≠ k) (θ φ : ℝ) :
    planeMat i k θ * planeMat i k φ = planeMat i k (θ + φ) := by
  refine Matrix.ext_of_mulVec_single fun b => ?_
  funext a
  rw [← mulVec_mulVec, planeMat_mulVec h, planeMat_mulVec h, planeMat_mulVec h, planeMat_mulVec h,
    planeMat_mulVec h, Real.cos_add, Real.sin_add]
  simp only [ite_true, h.symm, ite_false]
  split_ifs <;> ring

lemma planeMat_transpose {i k : Fin m} (h : i ≠ k) (θ : ℝ) :
    (planeMat i k θ)ᵀ = planeMat i k (-θ) := by
  ext a b
  simp only [transpose_apply, planeMat, Matrix.of_apply, Real.cos_neg, Real.sin_neg, neg_neg]
  by_cases h1 : a = i <;> by_cases h2 : a = k <;> by_cases h3 : b = i <;> by_cases h4 : b = k <;>
    simp only [h1, h2, h3, h4, h, h.symm, ite_true, ite_false, eq_comm (a := b) (b := a)]

lemma planeMat_zero {i k : Fin m} (h : i ≠ k) : planeMat i k 0 = 1 := by
  refine Matrix.ext_of_mulVec_single fun b => ?_
  funext a
  rw [planeMat_mulVec h, one_mulVec]
  split_ifs with h1 h2 <;> simp_all

lemma planeMat_mem {i k : Fin m} (h : i ≠ k) (θ : ℝ) :
    planeMat i k θ ∈ Matrix.orthogonalGroup (Fin m) ℝ := by
  rw [Matrix.mem_orthogonalGroup_iff, planeMat_transpose h, planeMat_add h, add_neg_cancel, planeMat_zero h]

lemma planeMat_det {i k : Fin m} (h : i ≠ k) (θ : ℝ) : (planeMat i k θ).det = 1 := by
  have h1 : (planeMat i k (θ / 2)).det * (planeMat i k (θ / 2)).det = 1 := by
    have := congrArg Matrix.det ((Matrix.mem_orthogonalGroup_iff _ _).mp (planeMat_mem h (θ / 2)))
    rwa [det_mul, det_transpose,
      det_one] at this
  rw [← add_halves θ, ← planeMat_add h, det_mul, h1]

/-- Rotation by `θ` as an element of the group used by eigenstrapping. -/
noncomputable def planeRot {i k : Fin m} (h : i ≠ k) (θ : ℝ) : groupRot m :=
  ⟨⟨planeMat i k θ, planeMat_mem h θ⟩, by
    unfold groupRot
    split_ifs with hm
    · trivial
    · exact (mem_specialOrth _).mpr (planeMat_det h θ)⟩

lemma planeRot_fst {i k : Fin m} (h : i ≠ k) (θ : ℝ) (v : Fin m → ℝ) :
    (mat (planeRot h θ).1 *ᵥ v) i = Real.cos θ * v i + Real.sin θ * v k := by
  change (planeMat i k θ *ᵥ v) i = _
  rw [planeMat_mulVec h]; simp

lemma planeRot_snd {i k : Fin m} (h : i ≠ k) (θ : ℝ) (v : Fin m → ℝ) :
    (mat (planeRot h θ).1 *ᵥ v) k = -Real.sin θ * v i + Real.cos θ * v k := by
  change (planeMat i k θ *ᵥ v) k = _
  rw [planeMat_mulVec h]; simp [h.symm]

end PlaneRotation

/-! ### Every unit vector is a rotation of a coordinate vector -/

section Transitive

variable {m : ℕ}

lemma exists_orth (i : Fin m) (y : Fin m → ℝ) (hy : y ⬝ᵥ y = 1) :
    ∃ H ∈ Matrix.orthogonalGroup (Fin m) ℝ, H *ᵥ Pi.single i 1 = y := by
  by_cases h : y = Pi.single i 1
  · exact ⟨1, one_mem _, by rw [one_mulVec, h]⟩
  · set e : Fin m → ℝ := Pi.single i 1
    set v := y - e
    have hee : e ⬝ᵥ e = 1 := by simp [e]
    have hv0 : v ⬝ᵥ v ≠ 0 := fun h0 => h (sub_eq_zero.mp (dotProduct_self_eq_zero.mp h0))
    have hvv : v ⬝ᵥ v = 2 - 2 * (y ⬝ᵥ e) := by
      simp only [v, sub_dotProduct, dotProduct_sub, hy, hee, dotProduct_comm e y]; ring
    have hve : v ⬝ᵥ e = -(v ⬝ᵥ v) / 2 := by
      rw [hvv]; simp only [v, sub_dotProduct, hee]; ring
    let H : Matrix (Fin m) (Fin m) ℝ := 1 - (2 / (v ⬝ᵥ v)) • vecMulVec v v
    have hsymm : Hᵀ = H := by
      simp only [H, transpose_sub, transpose_one, transpose_smul, transpose_vecMulVec]
    have hsq : H * H = 1 := by
      have h1 : vecMulVec v v * vecMulVec v v = (v ⬝ᵥ v) • vecMulVec v v := by
        rw [vecMulVec_mul_vecMulVec, vecMulVec_smul]
      simp only [H, sub_mul, mul_sub, one_mul, mul_one, smul_mul_assoc, mul_smul_comm, h1, smul_smul]
      have h2 : 2 / (v ⬝ᵥ v) * (v ⬝ᵥ v) = 2 := by field_simp
      rw [h2, two_smul, smul_sub, smul_add]; abel
    refine ⟨H, ?_, ?_⟩
    · rw [Matrix.mem_orthogonalGroup_iff, hsymm, hsq]
    · have h3 : vecMulVec v v *ᵥ e = (v ⬝ᵥ e) • v := by
        rw [vecMulVec_mulVec]; ext; simp [mul_comm]
      simp only [H, sub_mulVec, one_mulVec, smul_mulVec, h3, smul_smul, hve]
      have h4 : 2 / (v ⬝ᵥ v) * (-(v ⬝ᵥ v) / 2) = -1 := by field_simp
      rw [h4]; simp [v]

/-- Any unit vector is a rotation of a coordinate vector. -/
lemma exists_rot (i : Fin m) (y : Fin m → ℝ) (hy : y ⬝ᵥ y = 1) :
    ∃ Q : groupRot m, mat Q.1 *ᵥ Pi.single i 1 = y := by
  obtain ⟨H, hH, hHy⟩ := exists_orth i y hy
  by_cases hm : m = 1
  · exact ⟨⟨⟨H, hH⟩, by simp [groupRot, hm]⟩, hHy⟩
  · have hdet : H.det * H.det = 1 := by
      have := congrArg Matrix.det ((Matrix.mem_orthogonalGroup_iff _ _).mp hH)
      rwa [det_mul, det_transpose,
        det_one] at this
    have hmem : ∀ {A : Matrix (Fin m) (Fin m) ℝ} (hA : A ∈ Matrix.orthogonalGroup (Fin m) ℝ),
        A.det = 1 → (⟨A, hA⟩ : Orth m) ∈ groupRot m := fun hA h1 => by
      rw [groupRot, ite_eq_right hm]; exact (mem_specialOrth _).mpr h1
    rcases mul_self_eq_one_iff.mp hdet with h1 | h1
    · exact ⟨⟨⟨H, hH⟩, hmem hH h1⟩, hHy⟩
    · obtain ⟨k, hk⟩ : ∃ k : Fin m, k ≠ i := by
        have : Nontrivial (Fin m) := Fin.nontrivial_iff_two_le.mpr (by have := i.pos; omega)
        exact exists_ne i
      let D : Matrix (Fin m) (Fin m) ℝ := Matrix.diagonal (Function.update 1 k (-1))
      have hD : D ∈ Matrix.orthogonalGroup (Fin m) ℝ := by
        rw [Matrix.mem_orthogonalGroup_iff, diagonal_transpose, diagonal_mul_diagonal,
          ← diagonal_one]
        congr 1; funext a
        by_cases ha : a = k
        · subst ha; simp
        · simp [Function.update_of_ne ha]
      have hDdet : D.det = -1 := by
        simp only [D, det_diagonal]
        rw [prod_update_of_mem (mem_univ k)]; simp
      have hHD : H * D ∈ Matrix.orthogonalGroup (Fin m) ℝ := mul_mem hH hD
      refine ⟨⟨⟨H * D, hHD⟩, hmem hHD (by rw [det_mul, h1, hDdet]; norm_num)⟩, ?_⟩
      change (H * D) *ᵥ Pi.single i 1 = y
      rw [← mulVec_mulVec, ← hHy]
      congr 1
      funext a
      rw [mulVec_diagonal]
      by_cases ha : a = i
      · subst ha; simp [Function.update_of_ne hk.symm]
      · simp [ha]

/-- The law of the inner product with a rotated unit vector is that of one coordinate. -/
lemma law_dot_unit (i : Fin m) (x y : Fin m → ℝ) (hy : y ⬝ᵥ y = 1) :
    (haarProb (groupRot m)).map (fun R => (mat R.1 *ᵥ x) ⬝ᵥ y)
      = (haarProb (groupRot m)).map fun R => (mat R.1 *ᵥ x) i := by
  obtain ⟨Q, hQ⟩ := exists_rot i y hy
  have hm : Measurable fun R : groupRot m => (mat R.1 *ᵥ x) i := (continuous_rot x i).measurable
  have e : (fun R : groupRot m => (mat R.1 *ᵥ x) ⬝ᵥ y)
      = (fun R => (mat R.1 *ᵥ x) i) ∘ fun R => Q⁻¹ * R := by
    funext R
    have h1 : (mat (Q⁻¹ * R).1 *ᵥ x) i = (mat (Q⁻¹).1 *ᵥ (mat R.1 *ᵥ x)) ⬝ᵥ Pi.single i 1 := by
      rw [mat_mul_mulVec]; simp
    simp only [Function.comp_apply, h1]
    have h2 := orth_dotProduct Q.1 (mat (Q⁻¹).1 *ᵥ (mat R.1 *ᵥ x)) (Pi.single i 1)
    rw [hQ, ← mat_mul_mulVec, ← mat_mul_mulVec, mul_inv_cancel, one_mul] at h2
    exact h2
  rw [e, ← Measure.map_map hm (measurable_const_mul _), map_mul_left_eq_self]

end Transitive

/-! ### Moments of one coordinate of a randomly rotated unit vector -/

section Moments

variable {m : ℕ}

lemma dot_self_nonneg (v : Fin m → ℝ) : 0 ≤ v ⬝ᵥ v := sum_nonneg fun _ _ => mul_self_nonneg _

lemma sq_le_dot (v : Fin m → ℝ) (i : Fin m) : v i ^ 2 ≤ v ⬝ᵥ v := by
  rw [pow_two]
  exact single_le_sum (f := fun j => v j * v j) (fun j _ => mul_self_nonneg _) (mem_univ i)

/-- Invariance under a small rotation in the plane of `i` and `k`, differentiated at angle zero. -/
lemma moment_pair {i k : Fin m} (h : i ≠ k) (x : Fin m → ℝ) (g g' : ℝ → ℝ)
    (hg : ∀ z, HasDerivAt g (g' z) z) (hc : Continuous g') :
    ∫ R, g' ((mat R.1 *ᵥ x) i) * (mat R.1 *ᵥ x) k ^ 2 ∂(haarProb (groupRot m))
      = ∫ R, g ((mat R.1 *ᵥ x) i) * (mat R.1 *ᵥ x) i ∂(haarProb (groupRot m)) := by
  have hgc : Continuous g := continuous_iff_continuousAt.mpr fun z => (hg z).continuousAt
  set a : groupRot m → ℝ := fun R => (mat R.1 *ᵥ x) i
  set b : groupRot m → ℝ := fun R => (mat R.1 *ᵥ x) k
  have ha : Continuous a := continuous_rot x i
  have hb : Continuous b := continuous_rot x k
  let F : ℝ → groupRot m → ℝ := fun θ R =>
    g (Real.cos θ * a R + Real.sin θ * b R) * (-Real.sin θ * a R + Real.cos θ * b R)
  let F' : ℝ → groupRot m → ℝ := fun θ R =>
    g' (Real.cos θ * a R + Real.sin θ * b R) * (-Real.sin θ * a R + Real.cos θ * b R)
        * (-Real.sin θ * a R + Real.cos θ * b R)
      + g (Real.cos θ * a R + Real.sin θ * b R) * (-Real.cos θ * a R + -Real.sin θ * b R)
  have hF : ∀ θ, Continuous (F θ) := fun θ => by fun_prop
  have hF2 : Continuous fun p : ℝ × groupRot m => F' p.1 p.2 := by
    have h1 : Continuous fun p : ℝ × groupRot m => a p.2 := ha.comp continuous_snd
    have h2 : Continuous fun p : ℝ × groupRot m => b p.2 := hb.comp continuous_snd
    fun_prop
  obtain ⟨C, hC⟩ := (isCompact_Icc (a := (-1 : ℝ)) (b := 1)).prod (isCompact_univ (X := groupRot m))
    |>.exists_bound_of_continuousOn hF2.continuousOn
  have hd : ∀ θ R, HasDerivAt (F · R) (F' θ R) θ := fun θ R => by
    have h1 : HasDerivAt (fun θ => Real.cos θ * a R + Real.sin θ * b R)
        (-Real.sin θ * a R + Real.cos θ * b R) θ :=
      ((Real.hasDerivAt_cos θ).mul_const _).add ((Real.hasDerivAt_sin θ).mul_const _)
    have h2 : HasDerivAt (fun θ => -Real.sin θ * a R + Real.cos θ * b R)
        (-Real.cos θ * a R + -Real.sin θ * b R) θ :=
      (((Real.hasDerivAt_sin θ).neg).mul_const _).add ((Real.hasDerivAt_cos θ).mul_const _)
    exact ((hg _).comp θ h1).mul h2
  have key := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := haarProb (groupRot m)) (F := F) (F' := F') (x₀ := (0 : ℝ)) (bound := fun _ => C)
    (Icc_mem_nhds (by norm_num : (-1 : ℝ) < 0) (by norm_num : (0 : ℝ) < 1))
    (Filter.Eventually.of_forall fun θ => (hF θ).aestronglyMeasurable)
    (integrable_of_continuous (hF 0))
    (hF2.comp (Continuous.prodMk_right (0 : ℝ))).aestronglyMeasurable
    (Filter.Eventually.of_forall fun R θ hθ => hC (θ, R) ⟨hθ, Set.mem_univ _⟩)
    (integrable_const _) (Filter.Eventually.of_forall fun R θ _ => hd θ R)).2
  have hconst : (fun θ => ∫ R, F θ R ∂(haarProb (groupRot m)))
      = fun _ => ∫ R, F 0 R ∂(haarProb (groupRot m)) := by
    have : ∀ θ, ∫ R, F θ R ∂(haarProb (groupRot m)) = ∫ R, g (a R) * b R ∂(haarProb (groupRot m)) :=
      fun θ => by
        have := integral_rot (planeRot h θ) x fun v => g (v i) * v k
        simp only [planeRot_fst, planeRot_snd] at this
        exact this
    funext θ; rw [this, this]
  rw [hconst] at key
  have h0 : ∫ R, F' 0 R ∂(haarProb (groupRot m)) = 0 := key.unique (hasDerivAt_const _ _)
  have e : ∀ R, F' 0 R = g' (a R) * b R ^ 2 - g (a R) * a R := fun R => by simp [F']; ring
  simp only [e] at h0
  rw [integral_sub (integrable_of_continuous (by fun_prop))
    (integrable_of_continuous (by fun_prop))] at h0
  linarith

/-- The differential identity satisfied by one coordinate `z` of a rotated unit vector:
`𝔼[(1 - z²) g'(z)] = (m - 1) 𝔼[z g(z)]`. -/
lemma moment_identity (i : Fin m) (x : Fin m → ℝ) (hx : x ⬝ᵥ x = 1) (g g' : ℝ → ℝ)
    (hg : ∀ z, HasDerivAt g (g' z) z) (hc : Continuous g') :
    ∫ R, g' ((mat R.1 *ᵥ x) i) * (1 - (mat R.1 *ᵥ x) i ^ 2) ∂(haarProb (groupRot m))
      = (m - 1) * ∫ R, g ((mat R.1 *ᵥ x) i) * (mat R.1 *ᵥ x) i ∂(haarProb (groupRot m)) := by
  have h1 : ∀ R : groupRot m, g' ((mat R.1 *ᵥ x) i) * (1 - (mat R.1 *ᵥ x) i ^ 2)
      = ∑ k ∈ univ.erase i, g' ((mat R.1 *ᵥ x) i) * (mat R.1 *ᵥ x) k ^ 2 := fun R => by
    have h2 : ∑ k, (mat R.1 *ᵥ x) k ^ 2 = 1 := by
      have := orth_dotProduct R.1 x x
      rw [hx] at this
      rw [← this]; simp only [dotProduct, mat, pow_two]
    rw [← mul_sum, ← h2, ← add_sum_erase _ _ (mem_univ i)]
    ring
  simp only [h1]
  have hint : ∀ k : Fin m, Integrable (fun R : groupRot m =>
      g' ((mat R.1 *ᵥ x) i) * (mat R.1 *ᵥ x) k ^ 2) (haarProb (groupRot m)) := fun k =>
    integrable_of_continuous ((hc.comp (continuous_rot x i)).mul ((continuous_rot x k).pow 2))
  rw [integral_finsetSum _ fun k _ => hint k]
  rw [sum_congr rfl fun k hk => moment_pair (ne_of_mem_erase hk).symm x g g' hg hc]
  rw [sum_const, card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_sub i.pos, Nat.cast_one]

/-- The recursion for the moments of a coordinate. -/
lemma moment_rec (i : Fin m) (x : Fin m → ℝ) (hx : x ⬝ᵥ x = 1) (k : ℕ) :
    ((m : ℝ) + k) * ∫ R, (mat R.1 *ᵥ x) i ^ (k + 2) ∂(haarProb (groupRot m))
      = (k + 1) * ∫ R, (mat R.1 *ᵥ x) i ^ k ∂(haarProb (groupRot m)) := by
  have h := moment_identity i x hx (fun z => z ^ (k + 1)) (fun z => ((k + 1 : ℕ) : ℝ) * z ^ k)
    (fun z => by simpa using hasDerivAt_pow (k + 1) z) (by fun_prop)
  have hi : ∀ j : ℕ, Integrable (fun R : groupRot m => (mat R.1 *ᵥ x) i ^ j)
      (haarProb (groupRot m)) := fun j => integrable_of_continuous ((continuous_rot x i).pow j)
  have e1 : ∀ R : groupRot m, ((k + 1 : ℕ) : ℝ) * (mat R.1 *ᵥ x) i ^ k * (1 - (mat R.1 *ᵥ x) i ^ 2)
      = ((k + 1 : ℕ) : ℝ) * (mat R.1 *ᵥ x) i ^ k - ((k + 1 : ℕ) : ℝ) * (mat R.1 *ᵥ x) i ^ (k + 2) :=
    fun R => by ring
  have e2 : ∀ R : groupRot m, (mat R.1 *ᵥ x) i ^ (k + 1) * (mat R.1 *ᵥ x) i
      = (mat R.1 *ᵥ x) i ^ (k + 2) := fun R => by ring
  simp only [e1, e2] at h
  rw [integral_sub ((hi k).const_mul _) ((hi (k + 2)).const_mul _), integral_const_mul,
    integral_const_mul] at h
  push_cast at h
  linarith

/-- The recursion for the moments of `(1 + z) / 2`. -/
lemma half_moment_rec (i : Fin m) (x : Fin m → ℝ) (hx : x ⬝ᵥ x = 1) (k : ℕ) :
    ((m : ℝ) - 1 + k)
        * ∫ R, ((1 + (mat R.1 *ᵥ x) i) / 2) ^ (k + 1) ∂(haarProb (groupRot m))
      = ((m - 1) / 2 + k) * ∫ R, ((1 + (mat R.1 *ᵥ x) i) / 2) ^ k ∂(haarProb (groupRot m)) := by
  have hi : ∀ j : ℕ, Integrable (fun R : groupRot m => ((1 + (mat R.1 *ᵥ x) i) / 2) ^ j)
      (haarProb (groupRot m)) := fun j =>
    integrable_of_continuous (((continuous_const.add (continuous_rot x i)).div_const 2).pow j)
  have hd : ∀ z : ℝ, HasDerivAt (fun z : ℝ => ((1 + z) / 2) ^ k)
      ((k : ℝ) * ((1 + z) / 2) ^ (k - 1) * (1 / 2)) z := fun z =>
    (((hasDerivAt_id z).const_add 1).div_const 2).pow k
  have h := moment_identity i x hx _ _ hd (by fun_prop)
  have e1 : ∀ R : groupRot m, (k : ℝ) * ((1 + (mat R.1 *ᵥ x) i) / 2) ^ (k - 1) * (1 / 2)
      * (1 - (mat R.1 *ᵥ x) i ^ 2) = 2 * k * ((1 + (mat R.1 *ᵥ x) i) / 2) ^ k
        - 2 * k * ((1 + (mat R.1 *ᵥ x) i) / 2) ^ (k + 1) := fun R => by
    rcases k with _ | k
    · simp
    · simp only [Nat.add_sub_cancel]; push_cast; ring
  have e2 : ∀ R : groupRot m, ((1 + (mat R.1 *ᵥ x) i) / 2) ^ k * (mat R.1 *ᵥ x) i
      = 2 * ((1 + (mat R.1 *ᵥ x) i) / 2) ^ (k + 1) - ((1 + (mat R.1 *ᵥ x) i) / 2) ^ k :=
    fun R => by ring
  simp only [e1, e2] at h
  rw [integral_sub ((hi k).const_mul _) ((hi (k + 1)).const_mul _), integral_const_mul,
    integral_const_mul, integral_sub ((hi (k + 1)).const_mul _) (hi k), integral_const_mul] at h
  linarith

end Moments

/-! ### A bounded law is fixed by its moments -/

section Determinacy

/-- The characteristic function of a law on `[-1, 1]` as a power series in its moments. -/
lemma hasSum_charFun (μ : Measure ℝ) [IsFiniteMeasure μ] (h : ∀ᵐ x ∂μ, |x| ≤ 1) (t : ℝ) :
    HasSum (fun k : ℕ => (t * Complex.I) ^ k / k.factorial * ((∫ x, x ^ k ∂μ : ℝ) : ℂ))
      (charFun μ t) := by
  have hs : Summable fun k : ℕ => |t| ^ k / k.factorial := Real.summable_pow_div_factorial |t|
  have key := hasSum_integral_of_dominated_convergence (μ := μ)
    (F := fun (k : ℕ) (x : ℝ) => (t * Complex.I) ^ k / k.factorial * ((x ^ k : ℝ) : ℂ))
    (f := fun x : ℝ => Complex.exp (t * x * Complex.I))
    (fun k _ => |t| ^ k / k.factorial)
    (fun k => (Continuous.aestronglyMeasurable (by fun_prop)))
    (fun k => by
      filter_upwards [h] with x hx
      rw [norm_mul, norm_div, norm_pow, norm_mul, Complex.norm_I, mul_one, Complex.norm_real,
        Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs, norm_pow, Real.norm_eq_abs]
      exact mul_le_of_le_one_right (by positivity) (pow_le_one₀ (abs_nonneg _) hx))
    (Filter.Eventually.of_forall fun _ => hs) (integrable_const _)
    (Filter.Eventually.of_forall fun x => by
      have h1 := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℂ) (t * x * Complex.I)
      rw [← Complex.exp_eq_exp_ℂ] at h1
      refine h1.congr_fun fun k => ?_
      push_cast; ring)
  rw [charFun_apply_real]
  refine key.congr_fun fun k => ?_
  rw [integral_const_mul, integral_complex_ofReal]

/-- Two finite laws on `[-1, 1]` with the same moments are equal. -/
lemma law_eq_of_moments (μ ν : Measure ℝ) [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (hμ : ∀ᵐ x ∂μ, |x| ≤ 1) (hν : ∀ᵐ x ∂ν, |x| ≤ 1)
    (h : ∀ k : ℕ, ∫ x, x ^ k ∂μ = ∫ x, x ^ k ∂ν) : μ = ν := by
  refine Measure.ext_of_charFun (funext fun t => ?_)
  have h1 := hasSum_charFun μ hμ t
  simp only [h] at h1
  exact h1.unique (hasSum_charFun ν hν t)

end Determinacy

/-! ### The Beta law and its moments -/

section BetaMoments

variable {a b : ℝ}

lemma betaPDFReal_nonneg (ha : 0 < a) (hb : 0 < b) (x : ℝ) : 0 ≤ betaPDFReal a b x := by
  by_cases h : 0 < x ∧ x < 1
  · exact (betaPDFReal_pos h.1 h.2 ha hb).le
  · rw [betaPDFReal, ite_eq_right h]

lemma integral_betaPDFReal (ha : 0 < a) (hb : 0 < b) : ∫ x, betaPDFReal a b x = 1 := by
  rw [integral_eq_lintegral_of_nonneg_ae
    (Filter.Eventually.of_forall (betaPDFReal_nonneg ha hb))
    (stronglyMeasurable_betaPDFReal a b).aestronglyMeasurable]
  exact (ENNReal.toReal_eq_one_iff _).mpr (lintegral_betaPDF_eq_one ha hb)

lemma measurable_betaPDF : Measurable (betaPDF a b) :=
  (measurable_betaPDFReal a b).ennreal_ofReal

lemma beta_ae (a b : ℝ) : ∀ᵐ x ∂(betaMeasure a b), 0 < x ∧ x < 1 := by
  rw [betaMeasure, ae_withDensity_iff measurable_betaPDF]
  refine Filter.Eventually.of_forall fun x hx => ?_
  by_contra h
  exact hx (by rw [betaPDF, betaPDFReal, ite_eq_right h, ENNReal.ofReal_zero])

/-- The moments of the Beta law. -/
lemma beta_moment (ha : 0 < a) (hb : 0 < b) (k : ℕ) :
    ∫ x, x ^ k ∂(betaMeasure a b) = beta (a + k) b / beta a b := by
  have hak : 0 < a + k := by positivity
  rw [betaMeasure, integral_withDensity_eq_integral_toReal_smul measurable_betaPDF
    (Filter.Eventually.of_forall fun x => ENNReal.ofReal_lt_top)]
  have e : ∀ x, (betaPDF a b x).toReal • x ^ k
      = beta (a + k) b / beta a b * betaPDFReal (a + k) b x := fun x => by
    rw [betaPDF, ENNReal.toReal_ofReal (betaPDFReal_nonneg ha hb x), smul_eq_mul]
    by_cases h : 0 < x ∧ x < 1
    · rw [betaPDFReal, betaPDFReal, ite_eq_left h, ite_eq_left h,
        show a + k - 1 = (a - 1) + k by ring, Real.rpow_add_natCast h.1.ne']
      have h1 := (beta_pos ha hb).ne'
      have h2 := (beta_pos hak hb).ne'
      field_simp
    · rw [betaPDFReal, betaPDFReal, ite_eq_right h, ite_eq_right h]; ring
  simp only [e]
  rw [integral_const_mul, integral_betaPDFReal hak hb, mul_one]

lemma beta_moment_rec (ha : 0 < a) (hb : 0 < b) (k : ℕ) :
    (a + b + k) * ∫ x, x ^ (k + 1) ∂(betaMeasure a b)
      = (a + k) * ∫ x, x ^ k ∂(betaMeasure a b) := by
  rw [beta_moment ha hb, beta_moment ha hb]
  have hak : 0 < a + k := by positivity
  have habk : 0 < a + b + k := by positivity
  have e : beta (a + (k + 1 : ℕ)) b = (a + k) / (a + b + k) * beta (a + k) b := by
    unfold beta
    rw [show a + ((k + 1 : ℕ) : ℝ) = (a + k) + 1 by push_cast; ring,
      show a + (k : ℝ) + 1 + b = (a + b + k) + 1 by ring, show a + (k : ℝ) + b = a + b + k by ring,
      Real.Gamma_add_one hak.ne', Real.Gamma_add_one habk.ne']
    have := (Real.Gamma_pos_of_pos habk).ne'
    field_simp
  rw [e]
  field_simp

end BetaMoments

/-! ### The law of one group -/

section OneGroup

/-- The law of `(1 + T) / 2` : `Beta((m - 1) / 2, (m - 1) / 2)` for `m ≥ 2`, and `0` or `1` with
equal probability for `m = 1`. -/
noncomputable def halfLaw (m : ℕ) : Measure ℝ :=
  if m ≤ 1 then (2 : ENNReal)⁻¹ • (dirac 0 + dirac 1)
  else betaMeasure (((m : ℝ) - 1) / 2) (((m : ℝ) - 1) / 2)

/-- The law of `T` in Theorem 2. -/
noncomputable def tLaw (m : ℕ) : Measure ℝ := (halfLaw m).map fun b => 2 * b - 1

lemma half_pos {m : ℕ} (hm : ¬ m ≤ 1) : (0 : ℝ) < ((m : ℝ) - 1) / 2 := by
  have : (1 : ℝ) < m := by exact_mod_cast not_le.mp hm
  linarith

instance (m : ℕ) : IsProbabilityMeasure (halfLaw m) := by
  unfold halfLaw
  split_ifs with hm
  · refine ⟨?_⟩
    simp only [smul_apply, add_apply, measure_univ, smul_eq_mul]
    rw [one_add_one_eq_two, ENNReal.inv_mul_cancel (by norm_num) (by norm_num)]
  · exact isProbabilityMeasureBeta (half_pos hm) (half_pos hm)

instance (m : ℕ) : IsProbabilityMeasure (tLaw m) := by unfold tLaw; infer_instance

lemma tLaw_one : tLaw 1 = (2 : ENNReal)⁻¹ • (dirac (-1) + dirac 1) := by
  have h : Measurable fun b : ℝ => 2 * b - 1 := by fun_prop
  rw [tLaw, halfLaw, ite_eq_left le_rfl, Measure.map_smul _ h.aemeasurable, Measure.map_add _ _ h,
    Measure.map_dirac' h, Measure.map_dirac' h]
  norm_num

lemma halfLaw_ae (m : ℕ) : ∀ᵐ x ∂(halfLaw m), |x| ≤ 1 := by
  unfold halfLaw
  split_ifs with hm
  · refine Measure.ae_smul_measure ?_ _
    rw [ae_add_measure_iff]
    exact ⟨(ae_dirac_iff (measurableSet_le (by fun_prop) measurable_const)).mpr (by norm_num),
      (ae_dirac_iff (measurableSet_le (by fun_prop) measurable_const)).mpr (by norm_num)⟩
  · filter_upwards [beta_ae _ _] with x hx
    rw [abs_of_pos hx.1]; exact hx.2.le

variable {m : ℕ}

lemma coord_abs_le (i : Fin m) (x : Fin m → ℝ) (hx : x ⬝ᵥ x = 1) (R : groupRot m) :
    |(mat R.1 *ᵥ x) i| ≤ 1 := by
  have h1 := sq_le_dot (mat R.1 *ᵥ x) i
  have h2 : (mat R.1 *ᵥ x) ⬝ᵥ (mat R.1 *ᵥ x) = 1 := (orth_dotProduct R.1 x x).trans hx
  rw [h2] at h1
  exact abs_le_one_iff_mul_self_le_one.mpr (by rwa [← pow_two])

/-- One coordinate of a rotated unit vector has the law `tLaw m`. -/
lemma law_half (i : Fin m) (x : Fin m → ℝ) (hx : x ⬝ᵥ x = 1) :
    (haarProb (groupRot m)).map (fun R => (1 + (mat R.1 *ᵥ x) i) / 2) = halfLaw m := by
  have hc : Continuous fun R : groupRot m => (1 + (mat R.1 *ᵥ x) i) / 2 :=
    (continuous_const.add (continuous_rot x i)).div_const 2
  have hmom : ∀ k : ℕ, ∫ z, z ^ k ∂((haarProb (groupRot m)).map
      fun R => (1 + (mat R.1 *ᵥ x) i) / 2)
        = ∫ R, ((1 + (mat R.1 *ᵥ x) i) / 2) ^ k ∂(haarProb (groupRot m)) := fun k =>
    integral_map hc.aemeasurable (Continuous.aestronglyMeasurable (by fun_prop))
  refine law_eq_of_moments _ _ ?_ (halfLaw_ae m) fun k => ?_
  · refine (ae_map_iff hc.aemeasurable (measurableSet_le (by fun_prop) measurable_const)).mpr
      (Filter.Eventually.of_forall fun R => ?_)
    have := abs_le.mp (coord_abs_le i x hx R)
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · rw [hmom k]
    have hrec := half_moment_rec i x hx
    by_cases hm : m ≤ 1
    · have hm1 : m = 1 := le_antisymm hm i.pos
      have hr : ∀ k : ℕ, ∫ z, z ^ k ∂(halfLaw m) = (0 ^ k + 1) / 2 := fun k => by
        rw [halfLaw, ite_eq_left hm, integral_smul_measure, integral_add_measure
          (integrable_dirac (by simp)) (integrable_dirac (by simp)), integral_dirac, integral_dirac]
        simp; ring
      have h1 : ∀ k : ℕ, ∫ R, ((1 + (mat R.1 *ᵥ x) i) / 2) ^ (k + 1) ∂(haarProb (groupRot m))
          = 1 / 2 := fun k => by
        induction k with
        | zero =>
          simp only [zero_add, pow_one]
          rw [integral_div, integral_add (integrable_const _)
            (integrable_of_continuous (continuous_rot x i)), mean_rot]
          simp
        | succ k ih =>
          have := hrec (k + 1)
          have hm2 : (m : ℝ) = 1 := by exact_mod_cast hm1
          rw [ih, hm2] at this
          push_cast at this
          have hk : (0 : ℝ) < (k : ℝ) + 1 := by positivity
          have h2 : ((k : ℝ) + 1) * ∫ R, ((1 + (mat R.1 *ᵥ x) i) / 2) ^ (k + 1 + 1)
              ∂(haarProb (groupRot m)) = (k + 1) * (1 / 2) := by linarith
          exact mul_left_cancel₀ hk.ne' h2
      rcases k with _ | k
      · rw [hr]; simp
      · rw [hr, h1]; simp
    · have ha := half_pos hm
      rw [halfLaw, ite_eq_right hm]
      have := isProbabilityMeasureBeta ha ha
      induction k with
      | zero => simp
      | succ k ih =>
        have h1 := hrec k
        have h2 := beta_moment_rec ha ha k
        rw [add_halves] at h2
        have hk : (0 : ℝ) < (m : ℝ) - 1 + k := by
          have : (0 : ℝ) ≤ k := by positivity
          linarith
        exact mul_left_cancel₀ hk.ne' (by rw [h1, h2, ih])

lemma law_coord (i : Fin m) (x : Fin m → ℝ) (hx : x ⬝ᵥ x = 1) :
    (haarProb (groupRot m)).map (fun R => (mat R.1 *ᵥ x) i) = tLaw m := by
  have hc : Continuous fun R : groupRot m => (1 + (mat R.1 *ᵥ x) i) / 2 :=
    (continuous_const.add (continuous_rot x i)).div_const 2
  rw [tLaw, ← law_half i x hx, Measure.map_map (by fun_prop) hc.measurable]
  congr 1; funext R; simp only [Function.comp_apply]; ring

/-- The length of a vector. -/
noncomputable def len (x : Fin m → ℝ) : ℝ := √(x ⬝ᵥ x)

/-- **One group of Theorem 2.** The inner product of `y` with a random rotation of `x` has the law
of `|x| |y| T`. -/
theorem law_dot (x y : Fin m → ℝ) :
    (haarProb (groupRot m)).map (fun R => (mat R.1 *ᵥ x) ⬝ᵥ y)
      = (tLaw m).map fun t => len x * len y * t := by
  by_cases h0 : len x * len y = 0
  · have h1 : ∀ R : groupRot m, (mat R.1 *ᵥ x) ⬝ᵥ y = 0 := fun R => by
      rcases mul_eq_zero.mp h0 with h | h
      · have : x = 0 := dotProduct_self_eq_zero.mp
          (le_antisymm (Real.sqrt_eq_zero'.mp h) (dot_self_nonneg x))
        simp [this]
      · have : y = 0 := dotProduct_self_eq_zero.mp
          (le_antisymm (Real.sqrt_eq_zero'.mp h) (dot_self_nonneg y))
        simp [this]
    simp only [h1, h0, zero_mul, Measure.map_const, measure_univ]
  · obtain ⟨hx, hy⟩ := mul_ne_zero_iff.mp h0
    have hsq : ∀ v : Fin m → ℝ, len v * len v = v ⬝ᵥ v := fun v =>
      Real.mul_self_sqrt (dot_self_nonneg v)
    have hunit : ∀ v : Fin m → ℝ, len v ≠ 0 → ((len v)⁻¹ • v) ⬝ᵥ ((len v)⁻¹ • v) = 1 :=
      fun v hv => by
        rw [smul_dotProduct, dotProduct_smul, ← hsq v, smul_eq_mul, smul_eq_mul]; field_simp
    have hm : 0 < m := by
      rcases Nat.eq_zero_or_pos m with h | h
      · subst h; exact absurd (by simp [len]) hx
      · exact h
    let i : Fin m := ⟨0, hm⟩
    rw [← law_coord i _ (hunit x hx), ← law_dot_unit i _ _ (hunit y hy),
      Measure.map_map (by fun_prop) (Continuous.measurable (by
        simp only [dotProduct]
        exact continuous_finsetSum _ fun k _ => (continuous_rot _ k).mul continuous_const))]
    congr 1; funext R
    simp only [Function.comp_apply, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    field_simp

end OneGroup

/-! ### Theorem 2 -/

section Null

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

/-- **Theorem 2.** For any two maps, the surrogate null of the inner product is the law of
`∑ |u_Λ| |w_Λ| T_Λ`, with `T_Λ` independent and `(1 + T_Λ) / 2` following
`Beta((n_Λ - 1) / 2, (n_Λ - 1) / 2)` (`T_Λ = ±1` when `n_Λ = 1`). -/
theorem null_law (u w : Vec n) :
    (rotLaw n).map (fun R => ip (rot R u) w)
      = (Measure.pi fun j => tLaw (n j)).map fun T => ∑ j, len (u j) * len (w j) * T j := by
  have hm : ∀ j, Measurable fun R : groupRot (n j) => (mat R.1 *ᵥ u j) ⬝ᵥ w j := fun j => by
    simp only [dotProduct]
    exact (continuous_finsetSum _ fun k _ =>
      (continuous_rot (u j) k).mul continuous_const).measurable
  have hsum : Measurable fun a : κ → ℝ => ∑ j, a j := by fun_prop
  have h1 : (Measure.pi fun j => haarProb (groupRot (n j))).map
      (fun R j => (mat (R j).1 *ᵥ u j) ⬝ᵥ w j)
        = (Measure.pi fun j => tLaw (n j)).map fun T j => len (u j) * len (w j) * T j := by
    rw [Measure.pi_map_pi fun j => (hm j).aemeasurable, Measure.pi_map_pi fun j => by fun_prop]
    simp only [law_dot]
  have e1 : (fun R : Rotations n => ip (rot R u) w)
      = (fun a : κ → ℝ => ∑ j, a j) ∘ fun R j => (mat (R j).1 *ᵥ u j) ⬝ᵥ w j := rfl
  have e2 : (fun T : κ → ℝ => ∑ j, len (u j) * len (w j) * T j)
      = (fun a : κ → ℝ => ∑ j, a j) ∘ fun T j => len (u j) * len (w j) * T j := rfl
  have h2 : Measurable fun (R : Rotations n) j => (mat (R j).1 *ᵥ u j) ⬝ᵥ w j :=
    Measurable.of_eval fun j => (hm j).comp (measurable_pi_apply j)
  have h3 : Measurable fun (T : κ → ℝ) j => len (u j) * len (w j) * T j := by fun_prop
  rw [e1, e2, ← Measure.map_map hsum h2, ← Measure.map_map hsum h3]
  exact congrArg _ h1

/-! ### The characteristic function -/

lemma tLaw_ae (m : ℕ) : ∀ᵐ x ∂(tLaw m), |x| ≤ 1 := by
  rw [tLaw, ae_map_iff (by fun_prop) (measurableSet_le (by fun_prop) measurable_const)]
  unfold halfLaw
  split_ifs with hm
  · refine Measure.ae_smul_measure ?_ _
    rw [ae_add_measure_iff]
    exact ⟨(ae_dirac_iff (measurableSet_le (by fun_prop) measurable_const)).mpr (by norm_num),
      (ae_dirac_iff (measurableSet_le (by fun_prop) measurable_const)).mpr (by norm_num)⟩
  · filter_upwards [beta_ae _ _] with x hx
    exact abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩

lemma tLaw_moment {m : ℕ} (hm : 0 < m) (k : ℕ) :
    ∫ x, x ^ k ∂(tLaw m) = ∫ R, (mat R.1 *ᵥ Pi.single (⟨0, hm⟩ : Fin m) 1) ⟨0, hm⟩ ^ k
      ∂(haarProb (groupRot m)) := by
  rw [← law_coord (⟨0, hm⟩ : Fin m) (Pi.single ⟨0, hm⟩ 1) (by simp)]
  exact integral_map (continuous_rot _ _).aemeasurable
    (Continuous.aestronglyMeasurable (by fun_prop))

lemma tLaw_moment_rec {m : ℕ} (hm : 0 < m) (k : ℕ) :
    ((m : ℝ) + k) * ∫ x, x ^ (k + 2) ∂(tLaw m) = (k + 1) * ∫ x, x ^ k ∂(tLaw m) := by
  rw [tLaw_moment hm, tLaw_moment hm]
  exact moment_rec _ _ (by simp) k

/-- `T` is centred. -/
lemma tLaw_mean {m : ℕ} (hm : 0 < m) : ∫ x, x ∂(tLaw m) = 0 := by
  have := tLaw_moment hm 1
  simp only [pow_one] at this
  rw [this, mean_rot]

/-- `T` has variance `1 / m`. -/
lemma tLaw_variance {m : ℕ} (hm : 0 < m) : ∫ x, x ^ 2 ∂(tLaw m) = 1 / m := by
  have h := tLaw_moment_rec hm 0
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  simp only [Nat.cast_zero, add_zero, zero_add, pow_zero, integral_const, probReal_univ,
    smul_eq_mul, mul_one] at h
  field_simp; linarith

lemma tLaw_moment_odd {m : ℕ} (hm : 0 < m) (j : ℕ) : ∫ x, x ^ (2 * j + 1) ∂(tLaw m) = 0 := by
  induction j with
  | zero => simpa using tLaw_mean hm
  | succ j ih =>
    have h := tLaw_moment_rec hm (2 * j + 1)
    rw [ih, mul_zero] at h
    have hm' : (0 : ℝ) < (m : ℝ) + (2 * j + 1 : ℕ) := by positivity
    exact (mul_eq_zero.mp h).resolve_left hm'.ne'

lemma tLaw_moment_even {m : ℕ} (hm : 0 < m) (j : ℕ) :
    (∫ x, x ^ (2 * j) ∂(tLaw m)) / (2 * j).factorial
      = Real.Gamma (m / 2) / (4 ^ j * (j.factorial * Real.Gamma (m / 2 + j))) := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  induction j with
  | zero =>
    have := (Real.Gamma_pos_of_pos (_root_.half_pos hm')).ne'
    simp [this]
  | succ j ih =>
    have h := tLaw_moment_rec hm (2 * j)
    have hG : (0 : ℝ) < (m : ℝ) / 2 + j := by positivity
    have hG' := (Real.Gamma_pos_of_pos hG).ne'
    have e : ∫ x, x ^ (2 * (j + 1)) ∂(tLaw m)
        = (2 * j + 1) / (m + 2 * j) * ∫ x, x ^ (2 * j) ∂(tLaw m) := by
      rw [show 2 * (j + 1) = 2 * j + 2 by ring]
      push_cast at h
      field_simp
      linarith
    have hf : ((2 * j).factorial : ℝ) ≠ 0 := by positivity
    have e2 : ∫ x, x ^ (2 * j) ∂(tLaw m)
        = Real.Gamma (m / 2) / (4 ^ j * (j.factorial * Real.Gamma (m / 2 + j)))
          * (2 * j).factorial := by rw [← ih]; field_simp
    rw [e, e2, show 2 * (j + 1) = 2 * j + 1 + 1 by ring, Nat.factorial_succ, Nat.factorial_succ,
      Nat.factorial_succ, show ((m : ℝ) / 2 + ((j + 1 : ℕ) : ℝ)) = (m / 2 + j) + 1 by
        push_cast; ring, Real.Gamma_add_one hG.ne']
    push_cast
    field_simp
    ring

/-- The characteristic function of `T`, as a hypergeometric function. -/
theorem charFun_tLaw {m : ℕ} (hm : 0 < m) (t : ℝ) :
    charFun (tLaw m) t = Complex.Gamma (m / 2)
      * Complex.regularizedHGFun 0 {(m / 2 : ℂ)} (-(t / 2) ^ 2) := by
  have h1 := hasSum_charFun (tLaw m) (tLaw_ae m) t
  have hinj : Function.Injective fun j : ℕ => 2 * j := fun a b h => by
    simpa using h
  rw [← hinj.hasSum_iff (fun k hk => by
    rcases Nat.even_or_odd' k with ⟨j, hj | hj⟩
    · exact absurd ⟨j, hj.symm⟩ hk
    · rw [hj, tLaw_moment_odd hm]; simp)] at h1
  have h2 : HasSum (fun j : ℕ => (-((t : ℂ) / 2) ^ 2) ^ j
      * Complex.regularizedHGFunCoeff 0 {(m / 2 : ℂ)} j)
      (Complex.regularizedHGFun 0 {(m / 2 : ℂ)} (-((t : ℂ) / 2) ^ 2)) := by
    have h3 := (Complex.summable_pow_mul_regularizedHGFunCoeff_zero (b := {(m / 2 : ℂ)})
      (-((t : ℂ) / 2) ^ 2)).hasSum
    have h4 : Complex.regularizedHGFun 0 {(m / 2 : ℂ)} (-((t : ℂ) / 2) ^ 2)
        = ∑' j : ℕ, (-((t : ℂ) / 2) ^ 2) ^ j
          * Complex.regularizedHGFunCoeff 0 {(m / 2 : ℂ)} j := by
      rw [Complex.regularizedHGFun, Complex.regularizedHGFunSeries,
        ← FormalMultilinearSeries.ofScalarsSum, FormalMultilinearSeries.ofScalars_sum_eq]
      exact tsum_congr fun j => by rw [smul_eq_mul, mul_comm]
    rwa [h4]
  refine h1.unique ((h2.mul_left (Complex.Gamma (m / 2))).congr_fun fun j => ?_)
  have hev := tLaw_moment_even hm j
  have hf : ((2 * j).factorial : ℝ) ≠ 0 := by positivity
  have e2 : ∫ x, x ^ (2 * j) ∂(tLaw m)
      = Real.Gamma (m / 2) / (4 ^ j * (j.factorial * Real.Gamma (m / 2 + j)))
        * (2 * j).factorial := by rw [← hev]; field_simp
  have hG : Complex.Gamma ((m : ℂ) / 2 + j) = (Real.Gamma ((m : ℝ) / 2 + j) : ℂ) := by
    rw [← Complex.Gamma_ofReal]; push_cast; rfl
  have hG0 : Complex.Gamma ((m : ℂ) / 2) = (Real.Gamma ((m : ℝ) / 2) : ℂ) := by
    rw [← Complex.Gamma_ofReal]; push_cast; rfl
  have hne : (Real.Gamma ((m : ℝ) / 2 + j) : ℂ) ≠ 0 := by
    have hm' : (0 : ℝ) < m := by exact_mod_cast hm
    exact_mod_cast (Real.Gamma_pos_of_pos (by positivity : (0 : ℝ) < (m : ℝ) / 2 + j)).ne'
  have hI : ((t : ℂ) * Complex.I) ^ (2 * j) = (-((t : ℂ) / 2) ^ 2) ^ j * 4 ^ j := by
    rw [pow_mul, ← mul_pow, mul_pow (t : ℂ), Complex.I_sq]; congr 1; ring
  have hf2 : ((2 * j).factorial : ℂ) ≠ 0 := by exact_mod_cast hf
  have hf3 : (j.factorial : ℂ) ≠ 0 := by exact_mod_cast j.factorial_ne_zero
  simp only [Function.comp_apply, e2, hI, Complex.regularizedHGFunCoeff, Multiset.map_zero,
    Multiset.prod_zero, Multiset.map_singleton, Multiset.prod_singleton, hG, hG0]
  push_cast
  field_simp

/-- The characteristic function of `T` as a Bessel function,
`Γ(m/2) (2/t)^(m/2 - 1) J_{m/2 - 1}(t)`. -/
theorem charFun_tLaw_bessel {m : ℕ} (hm : 0 < m) {t : ℝ} (ht : 0 < t) :
    charFun (tLaw m) t = Complex.Gamma (m / 2) * (2 / t : ℂ) ^ ((m : ℂ) / 2 - 1)
      * Complex.besselJ ((m : ℂ) / 2 - 1) t := by
  have h1 : (2 / t : ℂ) ^ ((m : ℂ) / 2 - 1) * ((t : ℂ) / 2) ^ ((m : ℂ) / 2 - 1) = 1 := by
    have h2 : (2 / t : ℂ) = ((2 / t : ℝ) : ℂ) := by push_cast; rfl
    have h3 : ((t : ℂ) / 2) = ((t / 2 : ℝ) : ℂ) := by push_cast; rfl
    rw [h2, h3, ← Complex.ofReal_mul_cpow (by positivity),
      ← Complex.ofReal_mul, show 2 / t * (t / 2) = 1 by field_simp, Complex.ofReal_one,
      Complex.one_cpow]
  rw [charFun_tLaw hm, Complex.besselJ, sub_add_cancel]
  linear_combination (-(Complex.Gamma (m / 2)
    * Complex.regularizedHGFun 0 {(m / 2 : ℂ)} (-(t / 2) ^ 2))) * h1

/-- **Theorem 2, characteristic function.** A product over the groups, each factor evaluated at
`t |u_Λ| |w_Λ|`. -/
theorem charFun_null (u w : Vec n) (t : ℝ) :
    charFun ((rotLaw n).map fun R => ip (rot R u) w) t
      = ∏ j, charFun (tLaw (n j)) (len (u j) * len (w j) * t) := by
  have hm : Measurable fun T : κ → ℝ => ∑ j, len (u j) * len (w j) * T j :=
    Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).const_mul _
  rw [null_law, charFun_apply_real, integral_map hm.aemeasurable
    (Continuous.aestronglyMeasurable (by fun_prop))]
  simp only [charFun_apply_real]
  rw [← integral_fintype_prod_eq_prod]
  refine integral_congr_ae (Filter.Eventually.of_forall fun T => ?_)
  simp only [← Complex.exp_sum]
  congr 1
  push_cast
  rw [mul_sum, sum_mul]
  exact sum_congr rfl fun j _ => by ring

/-- **Theorem 2, characteristic function in Bessel form**, at any `t > 0` and with every group
present in both maps. -/
theorem charFun_null_bessel (hn : ∀ j, 0 < n j) (u w : Vec n)
    (hu : ∀ j, 0 < len (u j) * len (w j)) {t : ℝ} (ht : 0 < t) :
    charFun ((rotLaw n).map fun R => ip (rot R u) w) t
      = ∏ j, (Complex.Gamma (n j / 2)
        * (2 / (len (u j) * len (w j) * t : ℝ) : ℂ) ^ ((n j : ℂ) / 2 - 1)
        * Complex.besselJ ((n j : ℂ) / 2 - 1) (len (u j) * len (w j) * t : ℝ)) := by
  rw [charFun_null]
  exact prod_congr rfl fun j _ => charFun_tLaw_bessel (hn j) (mul_pos (hu j) ht)

end Null

end Eigenstrapping
