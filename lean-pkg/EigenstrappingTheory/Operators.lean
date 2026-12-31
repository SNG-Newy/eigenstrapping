import EigenstrappingTheory.HomogeneousMaps
import EigenstrappingTheory.Corollaries
import Mathlib.Data.Nat.Choose.Bounds
import Mathlib.Data.Nat.Choose.Sum

/-!
# Operators, exponents and group sizes

* `stiffness_conformal`, `stiffness_scale`, `mass_scale`, `resample_scale` : the statements about
  the metric `G` in Section 2.9. A metric that varies only in size leaves the stiffness matrix
  unchanged in two dimensions, and the overall scale of `G` has no effect on the resampling.
* `rescaling_exponent`, `rescaling_exponent_iff` : Section 2.10. The exponent that matches the
  decay of the spectrum makes a map homogeneous whatever the eigenvalues in a group.
* `spectral_exponent_unique` : Theorem 10, for the principal symbol of the covariance.
* `groupSize_one`, `groupSize_two`, `groupSize_three`, `sum_groupSize`, `spread_le` : Section 2.6.
  The spread of eigenvalues within a group of size `groupSize d ℓ` is of order `1 / ℓ` in every
  dimension, given Weyl's law with its remainder.
-/

open MeasureTheory Measure ProbabilityTheory Matrix Finset Filter
open scoped Topology

namespace Eigenstrapping

/-! ### The metric -/

section Metric

/-- The matrix `√|G| G⁻¹` that a metric contributes to the stiffness of each triangle. -/
noncomputable def stiffness (G : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  √G.det • G⁻¹

/-- If smoothness varies in size but not direction, the stiffness is that of the standard LBO. -/
theorem stiffness_conformal {g : ℝ} (hg : 0 < g) :
    stiffness (g • (1 : Matrix (Fin 2) (Fin 2) ℝ)) = 1 := by
  have h : (g • (1 : Matrix (Fin 2) (Fin 2) ℝ))⁻¹ = g⁻¹ • 1 := by
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, mul_one, mul_inv_cancel₀ hg.ne', one_smul]
  rw [stiffness, h, det_smul, det_one, Fintype.card_fin, mul_one, Real.sqrt_sq hg.le, smul_smul,
    mul_inv_cancel₀ hg.ne', one_smul]

/-- Multiplying the metric by a constant leaves the stiffness unchanged. -/
theorem stiffness_scale {c : ℝ} (hc : 0 < c) (G : Matrix (Fin 2) (Fin 2) ℝ) (hG : 0 < G.det) :
    stiffness (c • G) = stiffness G := by
  have h : (c • G)⁻¹ = c⁻¹ • G⁻¹ := by
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, mul_inv_cancel₀ hc.ne', one_smul,
      mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr hG.ne')]
  rw [stiffness, stiffness, h, det_smul, Fintype.card_fin, Real.sqrt_mul (by positivity),
    Real.sqrt_sq hc.le, smul_smul]
  congr 1
  field_simp

/-- Multiplying the metric by a constant multiplies the mass by that constant. -/
theorem mass_scale {c : ℝ} (hc : 0 < c) (G : Matrix (Fin 2) (Fin 2) ℝ) :
    √(c • G).det = c * √G.det := by
  rw [det_smul, Fintype.card_fin, Real.sqrt_mul (by positivity), Real.sqrt_sq hc.le]

/-- So the modes are unchanged and every eigenvalue is divided by the constant. -/
theorem modes_scale {ι : Type*} [Fintype ι] (K N : Matrix ι ι ℝ) {c μ : ℝ} (hc : c ≠ 0)
    (ψ : ι → ℝ) : K *ᵥ ψ = μ • (N *ᵥ ψ) ↔ K *ᵥ ψ = (μ / c) • ((c • N) *ᵥ ψ) := by
  rw [smul_mulVec, smul_smul, div_mul_cancel₀ _ hc]

/-- Multiplying all eigenvalues by a constant has no effect on the surrogates. -/
theorem resample_scale {κ : Type*} {n : κ → ℕ} (d : (j : κ) → Fin (n j) → ℝ) {k : ℝ} (hk : k ≠ 0)
    (R : Rotations n) (β : (j : κ) → Fin (n j) → ℝ) (j : κ) (i : Fin (n j)) :
    resample (d := fun j i => k * d j i) R β j i = resample (d := d) R β j i := by
  have h : (fun i => k * d j i * β j i) = k • fun i => d j i * β j i := by
    funext i; simp only [Pi.smul_apply, smul_eq_mul, mul_assoc]
  simp only [resample, h, mulVec_smul, Pi.smul_apply, smul_eq_mul]
  rw [mul_inv]
  field_simp

end Metric

/-! ### The rescaling exponent -/

section Exponent

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

/-- A Gaussian map with uncorrelated coefficients is homogeneous exactly when its scaled
coefficients have equal variance within each group. -/
theorem diagGaussian_homogeneous_iff {d v : (j : κ) → Fin (n j) → ℝ} [PosWeights d]
    (hv : ∀ j i, 0 ≤ v j i) :
    Homogeneous (Rotations n) (diagGaussian d v)
      ↔ ∀ j i i', d j i ^ 2 * v j i = d j i' ^ 2 * v j i' := by
  classical
  constructor
  · intro h j i i'
    have hm : Measurable fun (x : (j : κ) → Fin (n j) → ℝ) j i => √(v j i) * x j i := by fun_prop
    have hr := (homogeneous_iff_rotInvariant _).mp h
    have hs := secondMoment_of_rotInvariant hr
    have hd : ∀ k, secondMoment ((diagGaussian d v).map (scale d)) ⟨j, k⟩ ⟨j, k⟩
        = d j k ^ 2 * v j k := fun k => by
      have e1 : (diagGaussian d v).map (scale d)
          = (white n).map fun x j i => d j i * (√(v j i) * x j i) :=
        Measure.map_map (measurable_scale d) hm
      have e2 : secondMoment ((diagGaussian d v).map (scale d)) ⟨j, k⟩ ⟨j, k⟩
          = ∫ u : Vec n, u j k * u j k ∂((white n).map fun x j i => d j i * (√(v j i) * x j i)) := by
        rw [← e1]; rfl
      have e3 : (white n).map (fun x => x j k) = gaussianReal 0 1 := by
        have h1 := (measurePreserving_eval (fun j => Measure.pi fun _ : Fin (n j) =>
          gaussianReal 0 1) j).map_eq
        have h2 := (measurePreserving_eval (fun _ : Fin (n j) => gaussianReal 0 1) k).map_eq
        rw [← h2, ← h1, Measure.map_map (by fun_prop) (by fun_prop)]
        rfl
      have e4 : ∫ x, x j k ^ 2 ∂(white n) = 1 := by
        have hx : Measurable fun x : (j : κ) → Fin (n j) → ℝ => x j k := by fun_prop
        have h1 := integral_map (μ := white n) (φ := fun x => x j k) (f := fun t : ℝ => t ^ 2)
          hx.aemeasurable (by fun_prop)
        rw [← h1, e3]
        have h2 := variance_of_integral_eq_zero (μ := gaussianReal 0 1) (X := fun s : ℝ => s)
          (by fun_prop) (by simp)
        rw [← h2]; simp
      have hm' : Measurable fun (x : (j : κ) → Fin (n j) → ℝ) j i =>
          d j i * (√(v j i) * x j i) := by fun_prop
      have hm2 : Measurable fun u : Vec n => u j k * u j k := by fun_prop
      rw [e2, integral_map hm'.aemeasurable hm2.aestronglyMeasurable]
      calc ∫ x : (j : κ) → Fin (n j) → ℝ, d j k * (√(v j k) * x j k) * (d j k * (√(v j k) * x j k))
            ∂(white n)
          = ∫ x, (d j k ^ 2 * v j k) * x j k ^ 2 ∂(white n) := by
            refine integral_congr_ae (.of_forall fun x => ?_)
            have := Real.sq_sqrt (hv j k)
            simp only
            linear_combination (d j k ^ 2 * x j k ^ 2) * this
        _ = _ := by rw [integral_const_mul, e4, mul_one]
    rw [← hd i, ← hd i', hs]
    simp [homPart]
  · intro h
    let c : κ → ℝ := fun j => if h : 0 < n j then d j ⟨0, h⟩ * √(v j ⟨0, h⟩) else 0
    have e : diagGaussian d v = gaussianMap d c := by
      unfold diagGaussian gaussianMap
      congr 1
      funext x j i
      have hj : 0 < n j := i.pos
      have hd := PosWeights.pos (d := d)
      have h1 : d j ⟨0, hj⟩ * √(v j ⟨0, hj⟩) = d j i * √(v j i) := by
        have := congrArg Real.sqrt (h j ⟨0, hj⟩ i)
        rwa [Real.sqrt_mul (sq_nonneg _), Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (hd _ _).le,
          Real.sqrt_sq (hd _ _).le] at this
      have hne := (hd j i).ne'
      simp only [ofWhite, c, hj, dite_true, h1]
      field_simp
    rw [e]
    exact gaussian_homogeneous _

/-- **Section 2.10.** The variance of the coefficients falls as `λ ^ (-a)`. Scaling with the
exponent `s = a` makes the map homogeneous, whatever the eigenvalues in each group. -/
theorem rescaling_exponent {lam : (j : κ) → Fin (n j) → ℝ} (hl : ∀ j i, 0 < lam j i) (a c : ℝ)
    (hc : 0 ≤ c) [PosWeights fun j i => lam j i ^ (a / 2)] :
    Homogeneous (Rotations n)
      (diagGaussian (fun j i => lam j i ^ (a / 2)) fun j i => c * lam j i ^ (-a)) := by
  refine (diagGaussian_homogeneous_iff fun j i => by have := hl j i; positivity).mpr
    fun j i i' => ?_
  have h : ∀ i, (lam j i ^ (a / 2)) ^ 2 * (c * lam j i ^ (-a)) = c := fun i => by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (hl j i).le, mul_left_comm, ← Real.rpow_add (hl j i)]
    simp
  rw [h, h]

/-- With another exponent, the map is homogeneous only when the eigenvalues in each group are
equal. -/
theorem rescaling_exponent_iff {lam : (j : κ) → Fin (n j) → ℝ} (hl : ∀ j i, 0 < lam j i)
    {s a c : ℝ} (hc : 0 < c) (hs : s ≠ a) [PosWeights fun j i => lam j i ^ (s / 2)] :
    Homogeneous (Rotations n)
        (diagGaussian (fun j i => lam j i ^ (s / 2)) fun j i => c * lam j i ^ (-a))
      ↔ ∀ j i i', lam j i = lam j i' := by
  rw [diagGaussian_homogeneous_iff fun j i => by have := hl j i; positivity]
  have h : ∀ j i, (lam j i ^ (s / 2)) ^ 2 * (c * lam j i ^ (-a)) = c * lam j i ^ (s - a) :=
    fun j i => by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (hl j i).le, mul_left_comm, ← Real.rpow_add (hl j i)]
      congr 2; push_cast; ring
  simp only [h]
  refine forall_congr' fun j => forall_congr' fun i => forall_congr' fun i' => ⟨fun e => ?_, ?_⟩
  · exact (Real.rpow_left_inj (hl j i).le (hl j i').le (sub_ne_zero.mpr hs)).mp
      (mul_left_cancel₀ hc.ne' e)
  · intro e; rw [e]

end Exponent

/-! ### Theorem 10 -/

section Symbol

variable {ι X : Type*} [Fintype ι] [DecidableEq ι]

/-- The symbol of `f(-Δ_G)` at the point `x` and frequency `ξ`, to leading order. -/
noncomputable def symbol (f : ℝ → ℝ) (G : X → Matrix ι ι ℝ) (x : X) (ξ : ι → ℝ) : ℝ :=
  f (ξ ⬝ᵥ ((G x)⁻¹ *ᵥ ξ))

/-- `b` is the spectral exponent of `σ` at `x` in the direction `ξ`: along that direction the
spectrum decays as `t ^ (-b)`. -/
def HasExponent (σ : X → (ι → ℝ) → ℝ) (x : X) (ξ : ι → ℝ) (b : ℝ) : Prop :=
  ∃ k : ℝ, 0 < k ∧ Tendsto (fun t : ℝ => t ^ b * σ x (t • ξ)) atTop (𝓝 k)

omit [Fintype ι] [DecidableEq ι] in
lemma HasExponent.unique {σ : X → (ι → ℝ) → ℝ} {x : X} {ξ : ι → ℝ} {b b' : ℝ}
    (h : HasExponent σ x ξ b) (h' : HasExponent σ x ξ b') : b = b' := by
  obtain ⟨k, hk, ht⟩ := h
  obtain ⟨k', hk', ht'⟩ := h'
  have key : ∀ {b b' k k' : ℝ}, 0 < k → 0 < k' →
      Tendsto (fun t : ℝ => t ^ b * σ x (t • ξ)) atTop (𝓝 k) →
      Tendsto (fun t : ℝ => t ^ b' * σ x (t • ξ)) atTop (𝓝 k') → ¬ b < b' := by
    intro b b' k k' hk hk' ht ht' hlt
    have h0 := (tendsto_rpow_neg_atTop (sub_pos.mpr hlt)).mul ht'
    rw [zero_mul] at h0
    refine hk.ne (tendsto_nhds_unique (h0.congr' ?_) ht)
    filter_upwards [eventually_gt_atTop 0] with t h0
    rw [← mul_assoc, ← Real.rpow_add h0]
    congr 2; ring
  exact le_antisymm (not_lt.mp (key hk' hk ht' ht)) (not_lt.mp (key hk hk' ht ht'))

/-- **Theorem 10 (what a metric cannot represent).** If `f(μ) ~ c μ ^ (-a)`, the spectrum of
`f(-Δ_G)` has exponent `2a` at every point and in every direction, for every metric `G`. That the
local spectrum of `f(-Δ_G)` is `symbol f G` to leading order is the cited result on functions of an
elliptic operator (Strichartz, 1972), and is not proved here. -/
theorem hasExponent_symbol {f : ℝ → ℝ} {a c : ℝ} (hc : 0 < c)
    (hf : Tendsto (fun μ => μ ^ a * f μ) atTop (𝓝 c)) (G : X → Matrix ι ι ℝ) (x : X)
    (hG : (G x).PosDef) {ξ : ι → ℝ} (hξ : ξ ≠ 0) : HasExponent (symbol f G) x ξ (2 * a) := by
  set q := ξ ⬝ᵥ ((G x)⁻¹ *ᵥ ξ) with hq
  have hq0 : 0 < q := by simpa using hG.inv.dotProduct_mulVec_pos hξ
  refine ⟨q ^ (-a) * c, by positivity, ?_⟩
  have ht : Tendsto (fun t : ℝ => t ^ 2 * q) atTop atTop :=
    (tendsto_pow_atTop two_ne_zero).atTop_mul_const hq0
  refine ((hf.comp ht).const_mul (q ^ (-a))).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with t h0
  have e : (t • ξ) ⬝ᵥ ((G x)⁻¹ *ᵥ (t • ξ)) = t ^ 2 * q := by
    rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, hq]; ring
  simp only [Function.comp_apply, symbol, e]
  rw [Real.mul_rpow (by positivity) hq0.le, ← Real.rpow_natCast, ← Real.rpow_mul h0.le,
    ← mul_assoc, mul_left_comm, ← Real.rpow_add hq0]
  simp

/-- So no choice of metric gives a spectral exponent that varies over the surface. -/
theorem spectral_exponent_unique {f : ℝ → ℝ} {a c : ℝ} (hc : 0 < c)
    (hf : Tendsto (fun μ => μ ^ a * f μ) atTop (𝓝 c)) (G : X → Matrix ι ι ℝ)
    (hG : ∀ x, (G x).PosDef) (b : X → ℝ)
    (hb : ∀ x, ∃ ξ : ι → ℝ, ξ ≠ 0 ∧ HasExponent (symbol f G) x ξ (b x)) (x x' : X) :
    b x = b x' := by
  obtain ⟨ξ, h0, h⟩ := hb x
  obtain ⟨ξ', h0', h'⟩ := hb x'
  rw [h.unique (hasExponent_symbol hc hf G x (hG x) h0),
    h'.unique (hasExponent_symbol hc hf G x' (hG x') h0')]

end Symbol

/-! ### Group sizes in `d` dimensions -/

section GroupSize

/-- The number of eigenfunctions of degree `ℓ` on the sphere `S^d`. -/
def groupSize (d ℓ : ℕ) : ℕ := (d + ℓ).choose d - (d + ℓ - 2).choose d

/-- The number of eigenfunctions of degree at most `ℓ`. -/
def cumSize (d ℓ : ℕ) : ℕ := (d + ℓ).choose d + (d + ℓ - 1).choose d

lemma groupSize_succ (d : ℕ) {ℓ : ℕ} (h : 0 < ℓ) :
    groupSize (d + 1) ℓ = (d + ℓ).choose d + (d + ℓ - 1).choose d := by
  obtain ⟨k, rfl⟩ : ∃ k, ℓ = k + 1 := ⟨ℓ - 1, by omega⟩
  have h1 : (d + 1 + (k + 1)).choose (d + 1) = (d + k + 1).choose d + (d + k + 1).choose (d + 1) := by
    rw [show d + 1 + (k + 1) = (d + k + 1) + 1 by ring, Nat.choose_succ_succ]
  have h2 : (d + k + 1).choose (d + 1) = (d + k).choose d + (d + k).choose (d + 1) :=
    Nat.choose_succ_succ _ _
  have h3 : d + 1 + (k + 1) - 2 = d + k := by omega
  have h4 : d + (k + 1) - 1 = d + k := by omega
  have h5 : d + (k + 1) = d + k + 1 := by ring
  rw [groupSize, h1, h2, h3, h4, h5]
  omega

lemma groupSize_zero (d : ℕ) : groupSize (d + 1) 0 = 1 := by
  have h : (d + 1 + 0 - 2).choose (d + 1) = 0 := Nat.choose_eq_zero_of_lt (by omega)
  rw [groupSize, h, add_zero, Nat.choose_self]

/-- On a circle every group has two modes. -/
theorem groupSize_one {ℓ : ℕ} (h : 0 < ℓ) : groupSize 1 ℓ = 2 := by
  rw [groupSize_succ 0 h]; simp

/-- On a sphere group `ℓ` has `2ℓ + 1` modes. -/
theorem groupSize_two (ℓ : ℕ) : groupSize 2 ℓ = 2 * ℓ + 1 := by
  rcases Nat.eq_zero_or_pos ℓ with rfl | h
  · rfl
  · rw [groupSize_succ 1 h]; simp only [Nat.choose_one_right]; omega

/-- On the three-dimensional sphere group `ℓ` has `(ℓ + 1)²` modes. -/
theorem groupSize_three (ℓ : ℕ) : groupSize 3 ℓ = (ℓ + 1) ^ 2 := by
  rcases Nat.eq_zero_or_pos ℓ with rfl | h
  · rfl
  · obtain ⟨k, rfl⟩ : ∃ k, ℓ = k + 1 := ⟨ℓ - 1, by omega⟩
    rw [groupSize_succ 2 h, show 2 + (k + 1) = k + 2 + 1 by ring,
      show k + 2 + 1 - 1 = k + 1 + 1 by omega]
    have h1 := Nat.add_one_mul_choose_eq (k + 2) 1
    have h2 := Nat.add_one_mul_choose_eq (k + 1) 1
    simp only [Nat.choose_one_right] at h1 h2
    norm_num at h1 h2 ⊢
    nlinarith

lemma sum_groupSize (d L : ℕ) : ∑ ℓ ∈ range (L + 1), groupSize (d + 1) ℓ = cumSize (d + 1) L := by
  induction L with
  | zero => simp [groupSize_zero, cumSize]
  | succ L ih =>
    rw [sum_range_succ, ih, groupSize_succ d (Nat.succ_pos L), cumSize, cumSize]
    have h1 : (d + 1 + (L + 1)).choose (d + 1)
        = (d + (L + 1)).choose d + (d + (L + 1)).choose (d + 1) := by
      rw [show d + 1 + (L + 1) = (d + (L + 1)) + 1 by ring, Nat.choose_succ_succ]
    have h2 : (d + 1 + L).choose (d + 1) = (d + L).choose d + (d + L).choose (d + 1) := by
      rw [show d + 1 + L = (d + L) + 1 by ring, Nat.choose_succ_succ]
    have h3 : d + 1 + (L + 1) - 1 = d + 1 + L := by omega
    have h4 : d + 1 + L - 1 = d + L := by omega
    have h5 : d + (L + 1) - 1 = d + L := by omega
    have h6 : d + (L + 1) = d + 1 + L := by ring
    rw [h1, h3, h4, h5, h6, h2]
    omega

lemma groupSize_le (d : ℕ) {ℓ : ℕ} (h : 0 < ℓ) :
    groupSize (d + 1) ℓ ≤ 2 * (d + 1) ^ d * ℓ ^ d := by
  have h1 : d + ℓ ≤ (d + 1) * ℓ := by nlinarith
  have h2 : ∀ m ≤ (d + 1) * ℓ, m.choose d ≤ (d + 1) ^ d * ℓ ^ d := fun m hm => by
    rw [← mul_pow]
    exact (Nat.choose_le_pow m d).trans (Nat.pow_le_pow_left hm d)
  rw [groupSize_succ d h]
  have := h2 (d + ℓ) h1
  have := h2 (d + ℓ - 1) (by omega)
  linarith

lemma pow_le_cumSize (d ℓ : ℕ) :
    (ℓ + 1) ^ (d + 1) ≤ (d + 1).factorial * cumSize (d + 1) ℓ := by
  have h := Nat.pow_sub_le_descFactorial (d + 1 + ℓ) (d + 1)
  rw [show d + 1 + ℓ + 1 - (d + 1) = ℓ + 1 by omega,
    Nat.descFactorial_eq_factorial_mul_choose] at h
  exact h.trans (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))

/-- **Section 2.6.** Let `lam` list the eigenvalues in increasing order, and suppose they follow
Weyl's law in `d + 1` dimensions with its remainder (Hörmander, 1968): the number of eigenvalues
up to `s ^ 2` is `c * s ^ (d + 1)` with error at most `K * s ^ d`. Then the relative spread of the
eigenvalues within group `ℓ + 1` is at most `C / (ℓ + 1)`. -/
theorem spread_le (d : ℕ) {lam : ℕ → ℝ} (hmono : Monotone lam) (hinf : Tendsto lam atTop atTop)
    {c K s₀ : ℝ} (hc : 0 < c) (hs₀ : 0 < s₀)
    (weyl : ∀ s, s₀ ≤ s → |({j | lam j ≤ s ^ 2}.ncard : ℝ) - c * s ^ (d + 1)| ≤ K * s ^ d) :
    ∃ C : ℝ, ∀ᶠ ℓ : ℕ in atTop, ∀ i j, cumSize (d + 1) ℓ ≤ i → i ≤ j →
      j < cumSize (d + 1) (ℓ + 1) → lam j / lam i ≤ 1 + C / (ℓ + 1) := by
  have hfin : ∀ x, {j | lam j ≤ x}.Finite := fun x => by
    obtain ⟨N, hN⟩ := eventually_atTop.mp (hinf.eventually_gt_atTop x)
    exact (Set.finite_Iio N).subset fun j hj => not_le.mp fun h => (hN j h).not_ge hj
  have hK : 0 ≤ K := by
    have := (abs_nonneg _).trans (weyl s₀ le_rfl)
    exact nonneg_of_mul_nonneg_left this (by positivity)
  have hA : ∀ j, s₀ ^ 2 < lam j → (j : ℝ) + 1 ≤ c * √(lam j) ^ (d + 1) + K * √(lam j) ^ d := by
    intro j hj
    have hpos : 0 ≤ lam j := (sq_nonneg s₀).trans hj.le
    have hs : s₀ ≤ √(lam j) := Real.le_sqrt_of_sq_le hj.le
    have h1 := (abs_le.mp (weyl _ hs)).2
    rw [Real.sq_sqrt hpos] at h1
    have h2 : j + 1 ≤ {i | lam i ≤ lam j}.ncard := by
      have : (Set.Iic j).ncard = j + 1 := by
        rw [Set.ncard_eq_toFinset_card', Set.toFinset_Iic, Nat.card_Iic]
      rw [← this]
      exact Set.ncard_le_ncard (fun i hi => hmono hi) (hfin _)
    have h3 : (j : ℝ) + 1 ≤ ({i | lam i ≤ lam j}.ncard : ℝ) := by exact_mod_cast h2
    linarith
  have hB : ∀ j, s₀ ^ 2 < lam j → c * √(lam j) ^ (d + 1) - K * √(lam j) ^ d ≤ j := by
    intro j hj
    have hs : s₀ < √(lam j) := Real.lt_sqrt_of_sq_lt hj
    have hcont : Tendsto (fun s : ℝ => c * s ^ (d + 1) - K * s ^ d) (𝓝[<] √(lam j))
        (𝓝 (c * √(lam j) ^ (d + 1) - K * √(lam j) ^ d)) :=
      ((by fun_prop : Continuous fun s : ℝ => c * s ^ (d + 1) - K * s ^ d).tendsto _).mono_left
        nhdsWithin_le_nhds
    refine le_of_tendsto hcont ?_
    filter_upwards [Ioo_mem_nhdsLT hs] with s hs'
    have h1 := (abs_le.mp (weyl s hs'.1.le)).1
    have h2 : {i | lam i ≤ s ^ 2}.ncard ≤ j := by
      have : (Set.Iio j).ncard = j := by
        rw [Set.ncard_eq_toFinset_card', Set.toFinset_Iio, Nat.card_Iio]
      rw [← this]
      refine Set.ncard_le_ncard (fun i hi => Set.mem_Iio.mpr (not_le.mp fun h => ?_)) (Set.finite_Iio j)
      have h3 : s ^ 2 < lam j := (Real.lt_sqrt (hs₀.le.trans hs'.1.le)).mp hs'.2
      exact (h3.trans_le (hmono h)).not_ge hi
    have h3 : ({i | lam i ≤ s ^ 2}.ncard : ℝ) ≤ j := by exact_mod_cast h2
    linarith
  set F : ℝ := ((d + 1).factorial : ℝ) with hF
  have hF0 : 0 < F := by positivity
  set q : ℝ := c + K / s₀
  have hq : 0 < q := by positivity
  set k : ℝ := min (1 / (F * q)) 1
  have hk : 0 < k := lt_min (by positivity) one_pos
  set K' : ℝ := 2 * (d + 1) ^ d
  have hK' : 0 ≤ K' := by positivity
  set D : ℝ := (2 * K + K' / k ^ d) / c
  have hD : 0 ≤ D := by positivity
  refine ⟨2 * (D / k) + (D / k) ^ 2, ?_⟩
  obtain ⟨I, hI⟩ := eventually_atTop.mp (hinf.eventually_gt_atTop (s₀ ^ 2))
  filter_upwards [eventually_ge_atTop ((d + 1).factorial * I)] with ℓ hℓ i j hi hij hj
  have hpow := pow_le_cumSize d ℓ
  have hIi : I ≤ i := by
    have h1 : ℓ + 1 ≤ (ℓ + 1) ^ (d + 1) := Nat.le_self_pow (by omega) _
    have h2 : (d + 1).factorial * I ≤ (d + 1).factorial * cumSize (d + 1) ℓ := by omega
    exact (Nat.le_of_mul_le_mul_left h2 (Nat.factorial_pos _)).trans hi
  have li := hI i hIi
  have lj := hI j (hIi.trans hij)
  set a := √(lam i)
  set b := √(lam j)
  have ha0 : s₀ < a := Real.lt_sqrt_of_sq_lt li
  have ha : 0 < a := hs₀.trans ha0
  have hab : a ≤ b := Real.sqrt_le_sqrt (hmono hij)
  have hb : 0 < b := ha.trans_le hab
  set L : ℝ := (ℓ : ℝ) + 1 with hL
  have hL1 : 1 ≤ L := by have : (0 : ℝ) ≤ ℓ := by positivity
                         linarith
  have hai := hA i li
  have hbj := hB j lj
  have hji : (j : ℝ) ≤ i + K' * L ^ d := by
    have h1 : cumSize (d + 1) (ℓ + 1) = cumSize (d + 1) ℓ + groupSize (d + 1) (ℓ + 1) := by
      rw [← sum_groupSize, sum_range_succ, sum_groupSize]
    have h2 := groupSize_le d (Nat.succ_pos ℓ)
    have h3 : j ≤ i + 2 * (d + 1) ^ d * (ℓ + 1) ^ d := by
      simp only [Nat.succ_eq_add_one] at h2; omega
    have h4 : (j : ℝ) ≤ i + 2 * (d + 1) ^ d * (ℓ + 1) ^ d := by exact_mod_cast h3
    exact h4
  have hkL : k * L ≤ a := by
    have h1 : L ^ (d + 1) ≤ F * ((i : ℝ) + 1) := by
      have h2 : (ℓ + 1) ^ (d + 1) ≤ (d + 1).factorial * (i + 1) :=
        hpow.trans (Nat.mul_le_mul_left _ (hi.trans (Nat.le_succ i)))
      have h3 : ((ℓ : ℝ) + 1) ^ (d + 1) ≤ ((d + 1).factorial : ℝ) * ((i : ℝ) + 1) := by
        exact_mod_cast h2
      exact h3
    have h2 : c * a ^ (d + 1) + K * a ^ d ≤ q * a ^ (d + 1) := by
      have h3 : K * a ^ d ≤ K / s₀ * a ^ (d + 1) := by
        rw [pow_succ, div_mul_eq_mul_div, le_div_iff₀ hs₀]
        have : a ^ d * s₀ ≤ a ^ d * a := by gcongr
        nlinarith
      simp only [q]; linarith
    have h3 : (k * L) ^ (d + 1) ≤ a ^ (d + 1) := by
      have h4 : k ^ (d + 1) ≤ 1 / (F * q) :=
        (pow_le_of_le_one hk.le (min_le_right _ _) (by omega)).trans (min_le_left _ _)
      calc (k * L) ^ (d + 1) = k ^ (d + 1) * L ^ (d + 1) := mul_pow _ _ _
        _ ≤ 1 / (F * q) * (F * (q * a ^ (d + 1))) := by
            gcongr
            exact h1.trans (by gcongr; linarith)
        _ = a ^ (d + 1) := by field_simp
    exact (pow_le_pow_iff_left₀ (by positivity) ha.le (by omega)).mp h3
  have hdiff : b - a ≤ D := by
    have h1 : L ^ d ≤ b ^ d / k ^ d := by
      rw [le_div_iff₀ (by positivity), ← mul_pow, mul_comm L k]
      exact pow_le_pow_left₀ (by positivity) (hkL.trans hab) d
    have h2 : a ^ (d + 1) ≤ a * b ^ d := by
      rw [pow_succ, mul_comm]; gcongr
    have h3 : K * a ^ d ≤ K * b ^ d := by gcongr
    have h4 : K' * L ^ d ≤ K' * (b ^ d / k ^ d) := by gcongr
    have h5 : (b - a) * c * b ^ d ≤ (2 * K + K' / k ^ d) * b ^ d := by
      have e : K' * (b ^ d / k ^ d) = K' / k ^ d * b ^ d := by ring
      have e2 : b ^ (d + 1) = b * b ^ d := by ring
      rw [e2] at hbj
      have h6 : c * a ^ (d + 1) ≤ c * (a * b ^ d) := by gcongr
      linarith
    exact (le_div_iff₀ hc).mpr (le_of_mul_le_mul_right h5 (by positivity))
  have hr : b / a ≤ 1 + D / k / L := by
    have h1 : b / a = 1 + (b - a) / a := by field_simp; ring
    have h2 : (b - a) / a ≤ D / (k * L) := by gcongr
    rw [h1, div_div]; linarith
  have e : lam j / lam i = (b / a) ^ 2 := by
    rw [div_pow, Real.sq_sqrt ((sq_nonneg s₀).trans lj.le), Real.sq_sqrt ((sq_nonneg s₀).trans li.le)]
  rw [e]
  have hE : 0 ≤ D / k := by positivity
  calc (b / a) ^ 2 ≤ (1 + D / k / L) ^ 2 := by gcongr
    _ = 1 + (2 * (D / k) + (D / k) ^ 2 / L) / L := by field_simp; ring
    _ ≤ 1 + (2 * (D / k) + (D / k) ^ 2) / L := by
        gcongr
        exact div_le_self (by positivity) hL1

end GroupSize

end Eigenstrapping
