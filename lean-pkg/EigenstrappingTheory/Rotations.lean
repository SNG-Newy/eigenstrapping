import EigenstrappingTheory.Exactness
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.MeasureTheory.Measure.Haar.Unique
import Mathlib.Probability.Distributions.Gaussian.Multivariate

/-!
# The published resampling step

Modes are split into eigengroups `j : κ` of size `n j`. A map is its modal coefficients
`β j i`, with positive weights `d j i` (the square root of the eigenvalue, or any power of it).
A surrogate is

  `β' j = D j ⁻¹ * R j * D j * β j`,

with `R j` Haar-distributed on `SO(n j)`, independently across groups. One-mode groups use `±1`.

* `eigenstrapping_exact` : Theorem 1 for this method.
* `eigenstrapping_exchangeable_iff` : exchangeable if and only if the scaled coefficients are
  rotationally invariant within each eigengroup.
* `energy_conserved`, `power_ratio_le` : Proposition 1.
* `inner_rotate_left` : Corollary 1.
* `gaussian_homogeneous`, `adapted_modes_exact` : Corollary 2.
-/

open MeasureTheory Measure Matrix Finset
open scoped ENNReal NNReal

namespace Eigenstrapping

/-! ### Rotation groups -/

/-- `n × n` orthogonal matrices. -/
abbrev Orth (n : ℕ) := Matrix.orthogonalGroup (Fin n) ℝ

/-- The underlying matrix. -/
abbrev mat {n : ℕ} (R : Orth n) : Matrix (Fin n) (Fin n) ℝ := R.1

/-- `SO(n)`, as a subgroup of the orthogonal matrices. -/
def specialOrth (n : ℕ) : Subgroup (Orth n) :=
  (Matrix.detMonoidHom.comp (Matrix.orthogonalGroup (Fin n) ℝ).subtype).ker

lemma mem_specialOrth {n : ℕ} (R : Orth n) : R ∈ specialOrth n ↔ (mat R).det = 1 := Iff.rfl

/-- The rotations used by eigenstrapping: `SO(n)`, or `±1` when the group holds one mode. -/
def groupRot (n : ℕ) : Subgroup (Orth n) := if n = 1 then ⊤ else specialOrth n

lemma isClosed_groupRot (n : ℕ) : IsClosed (groupRot n : Set (Orth n)) := by
  unfold groupRot
  split_ifs
  · exact isClosed_univ
  · have : (specialOrth n : Set (Orth n)) = (fun R : Orth n => (mat R).det) ⁻¹' {1} := by
      ext R; exact mem_specialOrth R
    rw [this]
    exact isClosed_singleton.preimage continuous_subtypeVal.matrix_det

instance (n : ℕ) : SecondCountableTopology (Matrix (Fin n) (Fin n) ℝ) :=
  inferInstanceAs (SecondCountableTopology (Fin n → Fin n → ℝ))

instance (n : ℕ) : CompactSpace (Orth n) :=
  isCompact_iff_compactSpace.mp (Matrix.isCompact_unitary (𝕜 := ℝ) (n := Fin n))

instance (n : ℕ) : CompactSpace (groupRot n) :=
  isCompact_iff_compactSpace.mp (isClosed_groupRot n).isCompact

instance (n : ℕ) : SecondCountableTopology (Orth n) :=
  TopologicalSpace.Subtype.secondCountableTopology _

instance (n : ℕ) : SecondCountableTopology (groupRot n) :=
  TopologicalSpace.Subtype.secondCountableTopology _

instance (n : ℕ) : MeasurableMul₂ (groupRot n) := ContinuousMul.measurableMul₂

/-! ### Haar measure on a compact group -/

section Haar

variable (K : Type*) [Group K] [TopologicalSpace K] [IsTopologicalGroup K] [CompactSpace K]
  [MeasurableSpace K] [BorelSpace K]

/-- The uniform distribution on a compact group. -/
noncomputable def haarProb : Measure K := haarMeasure ⊤

instance : IsHaarMeasure (haarProb K) := by unfold haarProb; infer_instance

instance : IsProbabilityMeasure (haarProb K) :=
  ⟨by simpa [haarProb] using haarMeasure_self (K₀ := (⊤ : TopologicalSpace.PositiveCompacts K))⟩

instance : IsMulRightInvariant (haarProb K) := by
  refine ⟨fun g => ?_⟩
  have hm : Measurable fun x : K => x * g := (continuous_id.mul continuous_const).measurable
  have : IsProbabilityMeasure ((haarProb K).map (· * g)) :=
    ⟨by rw [map_apply hm MeasurableSet.univ]; simp⟩
  have : IsHaarMeasure ((haarProb K).map (· * g)) := isHaarMeasure_map_mul_right _ g
  exact isHaarMeasure_eq_of_isProbabilityMeasure _ _

end Haar

/-! ### Modal coefficients and the resampling step -/

section Coefficients

variable {κ : Type*} {n : κ → ℕ}

/-- Modal coefficients of a map, grouped by eigengroup, together with the weights `d`. -/
def Coef (_d : (j : κ) → Fin (n j) → ℝ) := (j : κ) → Fin (n j) → ℝ

variable {d : (j : κ) → Fin (n j) → ℝ}

instance : MeasurableSpace (Coef d) := inferInstanceAs (MeasurableSpace ((j : κ) → Fin (n j) → ℝ))

/-- One rotation per eigengroup. -/
abbrev Rotations (n : κ → ℕ) := (j : κ) → groupRot (n j)

/-- The resampling step: scale by `d`, rotate within each group, scale back. -/
noncomputable def resample (R : Rotations n) (β : Coef d) : Coef d := fun j i =>
  (d j i)⁻¹ * (mat (R j).1 *ᵥ fun i' => d j i' * β j i') i

/-- The weights are positive. -/
class PosWeights (d : (j : κ) → Fin (n j) → ℝ) : Prop where
  pos : ∀ j i, 0 < d j i

variable [PosWeights d]

lemma d_ne (j : κ) (i : Fin (n j)) : d j i ≠ 0 := (PosWeights.pos j i).ne'

/-- Scaled coefficients are simply rotated. -/
lemma scaled_resample (R : Rotations n) (β : Coef d) (j : κ) :
    (fun i => d j i * resample R β j i) = mat (R j).1 *ᵥ fun i => d j i * β j i := by
  funext i
  rw [resample, mul_inv_cancel_left₀ (d_ne j i)]

/-- Resampling is an action of the group of rotations. -/
noncomputable instance : MulAction (Rotations n) (Coef d) where
  smul := resample
  one_smul β := by
    funext j i
    change resample 1 β j i = β j i
    simp [resample, inv_mul_cancel_left₀ (d_ne j i)]
  mul_smul R Q β := by
    funext j i
    change resample (R * Q) β j i = resample R (resample Q β) j i
    conv_rhs => rw [resample, scaled_resample]
    simp [resample, Matrix.mulVec_mulVec]

lemma measurable_mat {m : ℕ} : Measurable fun R : groupRot m => mat R.1 :=
  measurable_subtypeVal.comp measurable_subtypeVal

instance [Countable κ] : MeasurableSMul₂ (Rotations n) (Coef d) where
  measurable_smul := by
    refine Measurable.of_eval fun j => Measurable.of_eval fun i => ?_
    have h : Measurable fun p : Rotations n × Coef d =>
        ∑ i', mat (p.1 j).1 i i' * (d j i' * p.2 j i') := by
      refine Finset.measurable_fun_sum univ fun i' _ => ?_
      refine Measurable.mul ?_ (measurable_const.mul ?_)
      · exact (measurable_mat.comp ((measurable_pi_apply j).comp measurable_fst)).eval_matrix
      · exact (measurable_pi_apply i').comp ((measurable_pi_apply j).comp measurable_snd)
    exact h.const_mul (d j i)⁻¹

/-! ### Theorem 1 for eigenstrapping -/

variable [Fintype κ]

/-- Uniform rotations, independent across eigengroups. -/
noncomputable def rotLaw (n : κ → ℕ) : Measure (Rotations n) :=
  Measure.pi fun j => haarProb (groupRot (n j))

instance : IsProbabilityMeasure (rotLaw n) := by unfold rotLaw; infer_instance
instance : IsMulLeftInvariant (rotLaw n) := by unfold rotLaw; infer_instance
instance : IsMulRightInvariant (rotLaw n) := by unfold rotLaw; infer_instance

/-- **Theorem 1.** If the scaled coefficients are rotationally invariant within each eigengroup,
the eigenstrapping test has level `α` for every statistic `T` and every number of surrogates. No
normality, no equality of eigenvalues, and nothing about the second map is assumed. -/
theorem eigenstrapping_exact (ν : Measure (Coef d)) [IsProbabilityMeasure ν]
    (hν : Homogeneous (Rotations n) ν) (M : ℕ) {T : Coef d → ℝ} (hT : Measurable T)
    {α : ℝ} (hα : 0 ≤ α) :
    (ν.prod (Measure.pi fun _ : Fin M => rotLaw n))
      {ω | pval (fun i => T (collect ω.1 ω.2 i)) 0 ≤ α} ≤ ENNReal.ofReal α :=
  exact_of_homogeneous (rotLaw n) ν hν M hT hα

/-- **Theorem 1 with its converse.** The observed map is exchangeable with its eigenstrapped
surrogates if and only if its scaled coefficients are rotationally invariant within each
eigengroup. -/
theorem eigenstrapping_exchangeable_iff (ν : Measure (Coef d)) [IsProbabilityMeasure ν]
    {M : ℕ} (hM : 0 < M) :
    Exchangeable (joint (rotLaw n) ν M) ↔ Homogeneous (Rotations n) ν :=
  exchangeable_iff_homogeneous (rotLaw n) ν hM

end Coefficients

/-! ### Conservation -/

section Conservation

lemma orth_transpose_mul {m : ℕ} (R : Orth m) : (mat R)ᵀ * mat R = 1 :=
  (Matrix.mem_orthogonalGroup_iff' (A := mat R)).mp R.2

lemma orth_dotProduct {m : ℕ} (R : Orth m) (x y : Fin m → ℝ) :
    (mat R *ᵥ x) ⬝ᵥ (mat R *ᵥ y) = x ⬝ᵥ y := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec,
    orth_transpose_mul, Matrix.one_mulVec]

variable {κ : Type*} {n : κ → ℕ} {d : (j : κ) → Fin (n j) → ℝ} [PosWeights d]

/-- **Proposition 1.** With `d² = λ`, every surrogate has the same gradient energy as the map, in
every eigengroup. -/
theorem energy_conserved (R : Rotations n) (β : Coef d) (j : κ) :
    ∑ i, (d j i) ^ 2 * (resample R β j i) ^ 2 = ∑ i, (d j i) ^ 2 * (β j i) ^ 2 := by
  have h := orth_dotProduct (R j).1 (fun i => d j i * β j i) fun i => d j i * β j i
  rw [← scaled_resample] at h
  simp only [dotProduct] at h
  calc _ = ∑ i, d j i * resample R β j i * (d j i * resample R β j i) :=
        sum_congr rfl fun i _ => by ring
    _ = _ := h
    _ = _ := sum_congr rfl fun i _ => by ring

/-- **Proposition 1, second part.** The power in a group changes by at most the ratio of the
largest to the smallest eigenvalue in that group. -/
theorem power_ratio_le (R : Rotations n) (β : Coef d) (j : κ) {lo hi : ℝ} (hlo : 0 < lo)
    (h : ∀ i, lo ≤ (d j i) ^ 2 ∧ (d j i) ^ 2 ≤ hi) :
    ∑ i, (resample R β j i) ^ 2 ≤ hi / lo * ∑ i, (β j i) ^ 2 := by
  have h1 : lo * ∑ i, (resample R β j i) ^ 2 ≤ hi * ∑ i, (β j i) ^ 2 := by
    calc lo * ∑ i, (resample R β j i) ^ 2
        ≤ ∑ i, (d j i) ^ 2 * (resample R β j i) ^ 2 := by
          rw [mul_sum]
          exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (h i).1 (sq_nonneg _)
      _ = ∑ i, (d j i) ^ 2 * (β j i) ^ 2 := energy_conserved R β j
      _ ≤ _ := by
          rw [mul_sum]
          exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (h i).2 (sq_nonneg _)
  rw [div_mul_eq_mul_div, le_div_iff₀ hlo, mul_comm]
  exact h1

/-- **Corollary 1.** Rotating one map is the same as rotating the other by the inverse. -/
theorem inner_rotate_left {m : ℕ} (R : Orth m) (x y : Fin m → ℝ) :
    (mat R *ᵥ x) ⬝ᵥ y = x ⬝ᵥ (mat R⁻¹ *ᵥ y) := by
  have h := orth_dotProduct R x (mat R⁻¹ *ᵥ y)
  have e : mat R * mat R⁻¹ = 1 := congrArg Subtype.val (mul_inv_cancel R)
  rwa [Matrix.mulVec_mulVec, e, Matrix.one_mulVec] at h

end Conservation

/-! ### Gaussian maps in adapted modes -/

section Gaussian

open ProbabilityTheory WithLp

/-- Independent standard normal coefficients are rotationally invariant. -/
lemma gaussian_orth {m : ℕ} (R : Orth m) :
    (Measure.pi fun _ : Fin m => gaussianReal 0 1).map (fun x => mat R *ᵥ x)
      = Measure.pi fun _ : Fin m => gaussianReal 0 1 := by
  let L : EuclideanSpace ℝ (Fin m) →ₗᵢ[ℝ] EuclideanSpace ℝ (Fin m) :=
    { toLinearMap := Matrix.toEuclideanLin (mat R)
      norm_map' := fun x => by
        rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
        congr 1
        have h := orth_dotProduct R (ofLp x) (ofLp x)
        simpa [dotProduct, sq] using h }
  let e := L.toLinearIsometryEquiv rfl
  have h := stdGaussian_map (E := EuclideanSpace ℝ (Fin m)) e
  have hto : Measurable (toLp 2 : (Fin m → ℝ) → EuclideanSpace ℝ (Fin m)) := by fun_prop
  have hof : Measurable (ofLp : EuclideanSpace ℝ (Fin m) → (Fin m → ℝ)) := by fun_prop
  have he : Measurable e := e.continuous.measurable
  rw [← map_pi_eq_stdGaussian, map_map he hto] at h
  have h2 := congrArg (Measure.map (ofLp : EuclideanSpace ℝ (Fin m) → (Fin m → ℝ))) h
  rw [map_map hof (he.comp hto), map_map hof hto] at h2
  have i1 : (ofLp : EuclideanSpace ℝ (Fin m) → (Fin m → ℝ)) ∘ (e ∘ toLp 2)
      = fun x => mat R *ᵥ x := by funext x; rfl
  have i2 : (ofLp : EuclideanSpace ℝ (Fin m) → (Fin m → ℝ)) ∘ toLp 2 = id := by funext x; rfl
  rw [i1, i2, Measure.map_id] at h2
  exact h2

variable {κ : Type*} [Fintype κ] {n : κ → ℕ} {d : (j : κ) → Fin (n j) → ℝ}

/-- Coefficients with scaled amplitude `c j` in group `j`, built from unit-variance ones. -/
noncomputable def ofWhite (d : (j : κ) → Fin (n j) → ℝ) (c : κ → ℝ)
    (x : (j : κ) → Fin (n j) → ℝ) : Coef d := fun j i => (d j i)⁻¹ * (c j * x j i)

omit [Fintype κ] in
lemma measurable_ofWhite (c : κ → ℝ) : Measurable (ofWhite d c) :=
  Measurable.of_eval fun j => Measurable.of_eval fun i => by
    have h : Measurable fun x : (j : κ) → Fin (n j) → ℝ => x j i :=
      (measurable_pi_apply i).comp (measurable_pi_apply j)
    exact (h.const_mul (c j)).const_mul (d j i)⁻¹

/-- Independent standard normal coefficients. -/
noncomputable def white (n : κ → ℕ) : Measure ((j : κ) → Fin (n j) → ℝ) :=
  Measure.pi fun j => Measure.pi fun _ : Fin (n j) => gaussianReal 0 1

instance : IsProbabilityMeasure (white n) := by unfold white; infer_instance

/-- The law of a map whose coefficients are independent `N(0, (c j / d j i)²)`: equal variance
within each group once scaled by `d`. The amplitudes `c` may differ between groups. -/
noncomputable def gaussianMap (d : (j : κ) → Fin (n j) → ℝ) (c : κ → ℝ) : Measure (Coef d) :=
  (white n).map (ofWhite d c)

instance (c : κ → ℝ) : IsProbabilityMeasure (gaussianMap d c) :=
  ⟨by rw [gaussianMap, map_apply (measurable_ofWhite c) MeasurableSet.univ]; simp⟩

variable [PosWeights d]

/-- **Gaussian maps are homogeneous when the scaled variance is constant within groups.** The
hypothesis of Theorem 1 therefore holds for a large class of maps, with any power per group. -/
theorem gaussian_homogeneous (c : κ → ℝ) : Homogeneous (Rotations n) (gaussianMap d c) := by
  intro R
  have hR : ∀ j, MeasurePreserving (fun x : Fin (n j) → ℝ => mat (R j).1 *ᵥ x)
      (Measure.pi fun _ => gaussianReal 0 1) (Measure.pi fun _ => gaussianReal 0 1) := fun j =>
    ⟨(Continuous.matrix_mulVec continuous_const continuous_id).measurable, gaussian_orth _⟩
  have hall : MeasurePreserving
      (fun (x : (j : κ) → Fin (n j) → ℝ) j => mat (R j).1 *ᵥ x j) (white n) (white n) :=
    measurePreserving_pi _ _ hR
  have hc : (fun β : Coef d => R • β) ∘ ofWhite d c
      = ofWhite d c ∘ fun x j => mat (R j).1 *ᵥ x j := by
    funext x j i
    change resample R (ofWhite d c x) j i = _
    have e : (fun i' => d j i' * ofWhite d c x j i') = c j • x j := by
      funext i'
      rw [ofWhite, mul_inv_cancel_left₀ (d_ne j i')]; rfl
    rw [resample, e, Matrix.mulVec_smul]
    rfl
  unfold gaussianMap
  rw [map_map (measurable_const_smul R) (measurable_ofWhite c), hc]
  conv_rhs => rw [← hall.map_eq, map_map (measurable_ofWhite c) hall.measurable]

/-- **Corollary 2 (operator-adapted modes).** If the coefficients of a Gaussian map in the modes
of its own operator have variance `μ⁻ˢ`, and the weights are `d = μ^(s/2)`, the test is exact for
any grouping of the modes. -/
theorem adapted_modes_exact (M : ℕ) {T : Coef d → ℝ} (hT : Measurable T) {α : ℝ} (hα : 0 ≤ α) :
    ((gaussianMap d fun _ => 1).prod (Measure.pi fun _ : Fin M => rotLaw n))
      {ω | pval (fun i => T (collect ω.1 ω.2 i)) 0 ≤ α} ≤ ENNReal.ofReal α :=
  eigenstrapping_exact _ (gaussian_homogeneous _) M hT hα

end Gaussian

end Eigenstrapping
