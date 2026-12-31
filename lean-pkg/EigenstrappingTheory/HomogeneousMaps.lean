import EigenstrappingTheory.Association

/-!
# What homogeneity means for the covariance

* `RotInvariant` : the law of a scaled coefficient vector is unchanged by any rotation.
  `homogeneous_iff_rotInvariant` links it to the action used in Theorem 1.
* `secondMoment_of_rotInvariant` : an invariant law has equal variance within each group and no
  correlation between modes. No normality is needed.
* `gaussian_rotInvariant_iff` : for zero-mean Gaussian maps the converse holds too. This is the
  description of homogeneous maps in Section 2.1.
-/

open MeasureTheory ProbabilityTheory Matrix Finset

namespace Eigenstrapping

variable {κ : Type*} {n : κ → ℕ}

/-- The law of the scaled coefficients is unchanged by rotation within groups. -/
def RotInvariant (P : Measure (Vec n)) : Prop := ∀ R : Rotations n, P.map (rot R) = P

/-- Rotation within groups, as a linear map. -/
noncomputable def rotL (R : Rotations n) : Vec n →L[ℝ] Vec n :=
  ContinuousLinearMap.pi fun j =>
    (LinearMap.toContinuousLinearMap (Matrix.mulVecLin (mat (R j).1))).comp
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun j : κ => Fin (n j) → ℝ) j)

lemma coe_rotL (R : Rotations n) : ⇑(rotL R) = rot R := by
  funext u j; rfl

lemma measurable_rot [Countable κ] (R : Rotations n) : Measurable (rot (n := n) R) := by
  rw [← coe_rotL]; exact (rotL R).continuous.measurable

/-- Coefficients multiplied by the weights. -/
def scale (d : (j : κ) → Fin (n j) → ℝ) (β : Coef d) : Vec n := fun j i => d j i * β j i

lemma measurable_scale (d : (j : κ) → Fin (n j) → ℝ) : Measurable (scale d) :=
  Measurable.of_eval fun j => Measurable.of_eval fun i =>
    ((measurable_pi_apply i).comp (measurable_pi_apply (X := fun j => Fin (n j) → ℝ) j)).const_mul _

/-- Homogeneity, as used in Theorem 1, is invariance of the law of the scaled coefficients. -/
theorem homogeneous_iff_rotInvariant [Countable κ] {d : (j : κ) → Fin (n j) → ℝ} [PosWeights d]
    (ν : Measure (Coef d)) : Homogeneous (Rotations n) ν ↔ RotInvariant (ν.map (scale d)) := by
  let back : Vec n → Coef d := fun u j i => (d j i)⁻¹ * u j i
  have hb : Measurable back := Measurable.of_eval fun j => Measurable.of_eval fun i =>
    ((measurable_pi_apply i).comp (measurable_pi_apply (X := fun j => Fin (n j) → ℝ) j)).const_mul _
  have h1 : ∀ β, back (scale d β) = β := fun β => by
    funext j i; exact inv_mul_cancel_left₀ (d_ne j i) _
  have h2 : ∀ (R : Rotations n) (β : Coef d), scale d (R • β) = rot R (scale d β) := fun R β => by
    funext j; exact scaled_resample R β j
  have hs := measurable_scale d
  constructor
  · intro h R
    rw [Measure.map_map (measurable_rot R) hs]
    have : rot R ∘ scale d = scale d ∘ fun β => R • β := by funext β; exact (h2 R β).symm
    rw [this, ← Measure.map_map hs (measurable_const_smul R), h R]
  · intro h R
    have e : (fun β : Coef d => R • β) = back ∘ rot R ∘ scale d := by
      funext β; rw [Function.comp_apply, Function.comp_apply, ← h2, h1]
    have e' : back ∘ scale d = id := by funext β; exact h1 β
    rw [e, ← Measure.map_map hb ((measurable_rot R).comp hs), ← Measure.map_map (measurable_rot R) hs,
      h R, Measure.map_map hb hs, e', Measure.map_id]

section Moments

variable [Fintype κ] [DecidableEq κ] {P : Measure (Vec n)}

omit [DecidableEq κ] in
lemma RotInvariant.integral_eq (h : RotInvariant P) (R : Rotations n) {F : Vec n → ℝ}
    (hF : Measurable F) : ∫ u, F (rot R u) ∂P = ∫ u, F u ∂P := by
  conv_rhs => rw [← h R]
  exact (integral_map (measurable_rot R).aemeasurable hF.aestronglyMeasurable).symm

/-- A rotation of one group only. -/
noncomputable def oneRot (j : κ) (Q : groupRot (n j)) : Rotations n := Pi.mulSingle j Q

omit [Fintype κ] in
lemma rot_oneRot_same (j : κ) (Q : groupRot (n j)) (u : Vec n) :
    rot (oneRot j Q) u j = mat Q.1 *ᵥ u j := by
  simp [rot, oneRot]

omit [Fintype κ] in
lemma rot_oneRot_ne {j k : κ} (h : k ≠ j) (Q : groupRot (n j)) (u : Vec n) :
    rot (oneRot j Q) u k = u k := by
  simp [rot, oneRot, Pi.mulSingle_eq_of_ne h]

/-- For every mode there is a rotation of its group that reverses the sign of the average of
anything linear in that mode. -/
lemma RotInvariant.integral_eq_zero (h : RotInvariant P) (a : Idx n) {F : Vec n → ℝ}
    (hF : Measurable F)
    (hc : ∀ Q : groupRot (n a.1), ∀ u, F (rot (oneRot a.1 Q) u) = F u) :
    ∫ u, u a.1 a.2 * F u ∂P = 0 := by
  obtain ⟨j, i⟩ := a
  simp only at hc ⊢
  have hm : ∀ k : Fin (n j), Measurable fun u : Vec n => u j k * F u := fun k =>
    ((measurable_pi_apply k).comp (measurable_pi_apply (X := fun j => Fin (n j) → ℝ) j)).mul hF
  by_cases hk : ∃ k, i ≠ k
  · obtain ⟨k, hk⟩ := hk
    have h1 := h.integral_eq (oneRot j (turn hk)) (hm i)
    have h2 := h.integral_eq (oneRot j (turn hk)) (hm k)
    simp only [rot_oneRot_same, hc, turn_fst, turn_snd, neg_mul, integral_neg] at h1 h2
    linarith
  · push Not at hk
    have hs : Subsingleton (Fin (n j)) := ⟨fun a b => (hk a).symm.trans (hk b)⟩
    have hn : n j = 1 := by
      have h1 : n j ≤ 1 := Fin.subsingleton_iff_le_one.mp hs
      have h2 := i.pos
      omega
    let Q : groupRot (n j) := ⟨-1, by simp [groupRot, hn]⟩
    have hQ : ∀ v : Fin (n j) → ℝ, (mat Q.1 *ᵥ v) i = -v i := by
      intro v
      change ((-1 : Matrix (Fin (n j)) (Fin (n j)) ℝ) *ᵥ v) i = _
      simp [Matrix.neg_mulVec]
    have h1 := h.integral_eq (oneRot j Q) (hm i)
    simp only [rot_oneRot_same, hc, hQ, neg_mul, integral_neg] at h1
    linarith

/-- An invariant law has mean zero. -/
theorem RotInvariant.mean (h : RotInvariant P) (a : Idx n) : ∫ u, u a.1 a.2 ∂P = 0 := by
  simpa using h.integral_eq_zero a (F := fun _ => 1) measurable_const fun _ _ => rfl

/-- **An invariant law has equal variance within each group and no correlation between modes.** -/
theorem secondMoment_of_rotInvariant (h : RotInvariant P) :
    secondMoment P = homPart (secondMoment P) := by
  have hm : ∀ a : Idx n, Measurable fun u : Vec n => u a.1 a.2 := fun a =>
    (measurable_pi_apply a.2).comp (measurable_pi_apply (X := fun j => Fin (n j) → ℝ) a.1)
  have hdiag : ∀ (j : κ) (i k : Fin (n j)),
      secondMoment P ⟨j, i⟩ ⟨j, i⟩ = secondMoment P ⟨j, k⟩ ⟨j, k⟩ := by
    intro j i k
    by_cases hk : i = k
    · rw [hk]
    · have h1 := h.integral_eq (oneRot j (turn hk)) ((hm ⟨j, i⟩).mul (hm ⟨j, i⟩))
      simp only [Pi.mul_apply, rot_oneRot_same, turn_fst] at h1
      exact h1.symm
  ext ⟨j, i⟩ ⟨j', i'⟩
  by_cases hab : (⟨j, i⟩ : Idx n) = ⟨j', i'⟩
  · obtain ⟨rfl, hi⟩ := Sigma.mk.inj_iff.mp hab
    obtain rfl := eq_of_heq hi
    have hn : (n j : ℝ) ≠ 0 := by exact_mod_cast i.pos.ne'
    rw [homPart, Matrix.diagonal_apply_eq, eq_div_iff hn, groupTrace,
      sum_congr rfl fun k _ => hdiag j k i]
    simp [mul_comm]
  · rw [homPart, Matrix.diagonal_apply_ne _ hab]
    by_cases hj : j' = j
    · subst hj
      have hii : i ≠ i' := fun e => hab (by rw [e])
      have h1 := h.integral_eq (oneRot j' (turn hii)) ((hm ⟨j', i⟩).mul (hm ⟨j', i'⟩))
      simp only [Pi.mul_apply, rot_oneRot_same, turn_fst, turn_snd] at h1
      have h2 : ∀ u : Vec n, u j' i' * -u j' i = -(u j' i * u j' i') := fun u => by ring
      simp only [h2, integral_neg] at h1
      change ∫ u : Vec n, u j' i * u j' i' ∂P = 0
      linarith
    · exact h.integral_eq_zero ⟨j, i⟩ (hm ⟨j', i'⟩) fun Q u => by
        simp only [rot_oneRot_ne hj]

/-- **Homogeneous maps have no heterogeneous part**, so the shared heterogeneity with any other map
is zero. -/
theorem RotInvariant.perp (h : RotInvariant P) : secondMoment P - homPart (secondMoment P) = 0 :=
  sub_eq_zero.mpr (secondMoment_of_rotInvariant h)

end Moments

section Gaussian

variable [Fintype κ] {P Q : Measure (Vec n)}

lemma dual_eq (L : StrongDual ℝ (Vec n)) (u : Vec n) [DecidableEq κ] :
    L u = ∑ a : Idx n, u a.1 a.2 * L (Pi.single a.1 (Pi.single a.2 1)) := by
  conv_lhs => rw [← Finset.univ_sum_single u, map_sum]
  rw [Fintype.sum_sigma]
  refine sum_congr rfl fun j _ => ?_
  have : u j = ∑ i, u j i • (Pi.single i (1 : ℝ) : Fin (n j) → ℝ) := by
    funext k; simp [Finset.sum_apply, Pi.single_apply]
  conv_lhs => rw [this]
  have hl : ∀ v : Fin (n j) → ℝ, (Pi.single j v : Vec n) = ContinuousLinearMap.single ℝ _ j v :=
    fun v => rfl
  rw [hl, map_sum, map_sum]
  exact sum_congr rfl fun i _ => by rw [map_smul, map_smul, smul_eq_mul]; rfl

lemma integrable_coord_mul (P : Measure (Vec n)) [IsGaussian P] : FiniteSecond P := fun a b => by
  simpa using integrable_prod_dual P Finset.univ ![coordL a, coordL b]

/-- A zero-mean Gaussian law is determined by its second moments. -/
theorem gaussian_ext [IsGaussian P] [IsGaussian Q] (hP : ∫ u, u ∂P = 0) (hQ : ∫ u, u ∂Q = 0)
    (h : secondMoment P = secondMoment Q) : P = Q := by
  classical
  refine IsGaussian.ext_covarianceBilinDual (by simpa using hP.trans hQ.symm) ?_
  have key : ∀ (S : Measure (Vec n)) [IsGaussian S], ∫ u, u ∂S = 0 →
      ∀ L₁ L₂ : StrongDual ℝ (Vec n), covarianceBilinDual S L₁ L₂
        = ∑ a : Idx n, ∑ b : Idx n, secondMoment S a b
          * (L₁ (Pi.single a.1 (Pi.single a.2 1)) * L₂ (Pi.single b.1 (Pi.single b.2 1))) := by
    intro S _ hS L₁ L₂
    rw [covarianceBilinDual_apply (IsGaussian.memLp_id S 2 (by simp))]
    simp only [IsGaussian.integral_dual, hS, map_zero, sub_zero]
    have e : ∀ u : Vec n, L₁ u * L₂ u = ∑ a : Idx n, ∑ b : Idx n, (u a.1 a.2 * u b.1 b.2)
        * (L₁ (Pi.single a.1 (Pi.single a.2 1)) * L₂ (Pi.single b.1 (Pi.single b.2 1))) := by
      intro u
      rw [dual_eq L₁ u, dual_eq L₂ u, sum_mul_sum]
      exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring
    have hi := integrable_coord_mul S
    simp only [e]
    rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (hi a b).mul_const _]
    refine sum_congr rfl fun a _ => ?_
    rw [integral_finsetSum _ fun b _ => (hi a b).mul_const _]
    exact sum_congr rfl fun b _ => integral_mul_const _ _
  ext L₁ L₂
  rw [key P hP, key Q hQ, h]

variable [DecidableEq κ]

omit [DecidableEq κ] in
instance (R : Rotations n) [IsGaussian P] : IsGaussian (P.map (rot R)) := by
  rw [← coe_rotL]; infer_instance

/-- A covariance that is constant within groups is unchanged by rotation. -/
lemma secondMoment_map_rot (hP : FiniteSecond P) (h : secondMoment P = homPart (secondMoment P))
    (R : Rotations n) : secondMoment (P.map (rot R)) = secondMoment P := by
  set c : κ → ℝ := fun j => groupTrace (secondMoment P) j / n j with hc
  have hA : ∀ a b : Idx n, ∫ u, u a.1 a.2 * u b.1 b.2 ∂P = if a = b then c a.1 else 0 := by
    intro a b
    change secondMoment P a b = _
    rw [h, homPart, Matrix.diagonal_apply]
  have hm : ∀ a b : Idx n, Measurable fun u : Vec n => u a.1 a.2 * u b.1 b.2 := by
    intro a b; fun_prop
  ext ⟨j, i⟩ ⟨j', i'⟩
  have h1 : secondMoment (P.map (rot R)) ⟨j, i⟩ ⟨j', i'⟩
      = ∫ u, rot R u j i * rot R u j' i' ∂P :=
    integral_map (measurable_rot R).aemeasurable (hm ⟨j, i⟩ ⟨j', i'⟩).aestronglyMeasurable
  have e : ∀ u : Vec n, rot R u j i * rot R u j' i'
      = ∑ k, ∑ k', (u j k * u j' k') * (mat (R j).1 i k * mat (R j').1 i' k') := by
    intro u
    simp only [rot, Matrix.mulVec, dotProduct, sum_mul_sum]
    exact sum_congr rfl fun k _ => sum_congr rfl fun k' _ => by ring
  have hi : ∀ k k', Integrable (fun u : Vec n =>
      (u j k * u j' k') * (mat (R j).1 i k * mat (R j').1 i' k')) P := fun k k' =>
    (hP ⟨j, k⟩ ⟨j', k'⟩).mul_const _
  have h2 : secondMoment P ⟨j, i⟩ ⟨j', i'⟩ = if (⟨j, i⟩ : Idx n) = ⟨j', i'⟩ then c j else 0 :=
    hA ⟨j, i⟩ ⟨j', i'⟩
  rw [h1, h2]
  simp only [e]
  rw [integral_finsetSum _ fun k _ => integrable_finsetSum _ fun k' _ => hi k k']
  have h3 : ∀ k k', ∫ u : Vec n, (u j k * u j' k') * (mat (R j).1 i k * mat (R j').1 i' k') ∂P
      = (if (⟨j, k⟩ : Idx n) = ⟨j', k'⟩ then c j else 0) * (mat (R j).1 i k * mat (R j').1 i' k') :=
    fun k k' => by rw [integral_mul_const, hA ⟨j, k⟩ ⟨j', k'⟩]
  rw [sum_congr rfl fun k _ => (integral_finsetSum _ fun k' _ => hi k k').trans
    (sum_congr rfl fun k' _ => h3 k k')]
  by_cases hj : j = j'
  · subst hj
    have ho : ∑ k, mat (R j).1 i k * mat (R j).1 i' k = if i = i' then 1 else 0 := by
      have := congrFun (congrFun ((Matrix.mem_orthogonalGroup_iff (A := mat (R j).1)).mp
        (R j).1.2) i) i'
      simpa [Matrix.mul_apply, Matrix.star_eq_conjTranspose, Matrix.one_apply] using this
    simp only [Sigma.mk.injEq, heq_eq_eq, true_and, ite_mul, zero_mul, sum_ite_eq, mem_univ,
      ite_true]
    rw [← mul_sum, ho]
    simp
  · simp [hj]

/-- **Section 2.1.** A zero-mean Gaussian map is homogeneous exactly when its scaled coefficients
have equal variance within each group and are uncorrelated. -/
theorem gaussian_rotInvariant_iff [IsGaussian P] (h0 : ∫ u, u ∂P = 0) :
    RotInvariant P ↔ secondMoment P = homPart (secondMoment P) := by
  refine ⟨secondMoment_of_rotInvariant, fun h R => ?_⟩
  refine gaussian_ext ?_ h0 (secondMoment_map_rot (integrable_coord_mul P) h R)
  have hi := integral_map (μ := P) (f := fun u : Vec n => u) (measurable_rot R).aemeasurable
    aestronglyMeasurable_id
  rw [hi, ← coe_rotL]
  have := (rotL R).integral_comp_comm (μ := P) (φ := fun u => u)
    (IsGaussian.integrable_id (μ := P))
  simpa [h0] using this

end Gaussian

end Eigenstrapping
