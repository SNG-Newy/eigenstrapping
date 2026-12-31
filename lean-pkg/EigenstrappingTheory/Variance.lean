import EigenstrappingTheory.Rotations
import Mathlib.LinearAlgebra.Matrix.Permutation
import Mathlib.Probability.Moments.Variance

/-!
# Variance of the null, and the effect of shared heterogeneity

* `null_mean`, `null_variance` : the mean and variance in Theorem 2.
* `variance_gap` : Theorem 3. For independent maps, the variance of the observed statistic minus
  the mean variance of the surrogates is the inner product of the heterogeneous parts of the two
  covariances. `variance_gap_sq_le` is the bound, and `variance_gap_eq_zero` the case where one
  map has equal variance and no correlation within groups.
* `truncation_margin` : the inequality in Theorem 5.
-/

open MeasureTheory Measure Matrix Finset ProbabilityTheory

namespace Eigenstrapping

/-! ### Quarter turns -/

section QuarterTurn

variable {m : ℕ}

/-- Rotation by 90° in the plane of coordinates `i` and `k`. -/
noncomputable def turnMat (i k : Fin m) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.diagonal (Function.update 1 k (-1)) * (Equiv.swap i k).permMatrix ℝ

lemma turnMat_mulVec (i k : Fin m) (v : Fin m → ℝ) (a : Fin m) :
    (turnMat i k *ᵥ v) a = Function.update (1 : Fin m → ℝ) k (-1) a * v (Equiv.swap i k a) := by
  rw [turnMat, ← Matrix.mulVec_mulVec, Matrix.permMatrix_mulVec, Matrix.mulVec_diagonal]
  rfl

lemma turnMat_mem (i k : Fin m) : turnMat i k ∈ Matrix.orthogonalGroup (Fin m) ℝ := by
  rw [Matrix.mem_orthogonalGroup_iff, turnMat, Matrix.transpose_mul, Matrix.transpose_permMatrix,
    Matrix.diagonal_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc _ _ (Matrix.diagonal _),
    ← Matrix.permMatrix_mul, inv_mul_cancel, Matrix.permMatrix_one, Matrix.one_mul,
    Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext a
  by_cases h : a = k
  · subst h; simp
  · simp [Function.update_of_ne h]

lemma turnMat_det {i k : Fin m} (h : i ≠ k) : (turnMat i k).det = 1 := by
  rw [turnMat, Matrix.det_mul, Matrix.det_diagonal, Matrix.det_permutation, Equiv.Perm.sign_swap h,
    prod_update_of_mem (mem_univ k)]
  simp

/-- The quarter turn as an element of the group used by eigenstrapping. -/
noncomputable def turn {i k : Fin m} (h : i ≠ k) : groupRot m :=
  ⟨⟨turnMat i k, turnMat_mem i k⟩, by
    have hm : m ≠ 1 := by
      rintro rfl; exact h (Subsingleton.elim _ _)
    rw [groupRot, ite_eq_right hm]
    exact turnMat_det h⟩

lemma turn_fst {i k : Fin m} (h : i ≠ k) (v : Fin m → ℝ) : (mat (turn h).1 *ᵥ v) i = v k := by
  change (turnMat i k *ᵥ v) i = _
  rw [turnMat_mulVec]; simp [Function.update_of_ne h]

lemma turn_snd {i k : Fin m} (h : i ≠ k) (v : Fin m → ℝ) : (mat (turn h).1 *ᵥ v) k = -v i := by
  change (turnMat i k *ᵥ v) k = _
  rw [turnMat_mulVec]; simp

end QuarterTurn

/-! ### Moments of one rotated group -/

section OneGroup

variable {m : ℕ}

lemma continuous_rot (x : Fin m → ℝ) (i : Fin m) :
    Continuous fun R : groupRot m => (mat R.1 *ᵥ x) i := by
  have h : Continuous fun R : groupRot m => mat R.1 *ᵥ x :=
    (continuous_subtypeVal.comp continuous_subtypeVal).matrix_mulVec continuous_const
  exact (continuous_apply i).comp h

lemma integrable_of_continuous {f : groupRot m → ℝ} (hf : Continuous f) :
    Integrable f (haarProb (groupRot m)) :=
  hf.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace f)

lemma mat_mul_mulVec (Q R : groupRot m) (x : Fin m → ℝ) :
    mat (Q * R).1 *ᵥ x = mat Q.1 *ᵥ (mat R.1 *ᵥ x) := by
  rw [Matrix.mulVec_mulVec]; rfl

/-- Replacing `R` by `Q * R` does not change an average over rotations. -/
lemma integral_rot (Q : groupRot m) (x : Fin m → ℝ) (F : (Fin m → ℝ) → ℝ) :
    ∫ R, F (mat Q.1 *ᵥ (mat R.1 *ᵥ x)) ∂(haarProb (groupRot m))
      = ∫ R, F (mat R.1 *ᵥ x) ∂(haarProb (groupRot m)) := by
  rw [← integral_mul_left_eq_self (fun R => F (mat R.1 *ᵥ x)) Q]
  simp only [mat_mul_mulVec]

lemma mean_rot (x : Fin m → ℝ) (i : Fin m) :
    ∫ R, (mat R.1 *ᵥ x) i ∂(haarProb (groupRot m)) = 0 := by
  by_cases h : ∃ k, i ≠ k
  · obtain ⟨k, hk⟩ := h
    have h1 := integral_rot (turn hk) x fun v => v i
    have h2 := integral_rot (turn hk) x fun v => v k
    simp only [turn_fst, turn_snd, integral_neg] at h1 h2
    linarith
  · push Not at h
    have hm : m = 1 := by
      have hs : Subsingleton (Fin m) := ⟨fun a b => (h a).symm.trans (h b)⟩
      have h1 : m ≤ 1 := Fin.subsingleton_iff_le_one.mp hs
      have h2 := i.pos
      omega
    subst hm
    let Q : groupRot 1 := ⟨-1, by simp [groupRot]⟩
    have h1 := integral_rot Q x fun v => v i
    have hQ : ∀ v : Fin 1 → ℝ, (mat Q.1 *ᵥ v) i = -v i := by
      intro v
      change ((-1 : Matrix (Fin 1) (Fin 1) ℝ) *ᵥ v) i = _
      simp [Matrix.neg_mulVec]
    simp only [hQ, integral_neg] at h1
    linarith

lemma cross_rot (x : Fin m → ℝ) {i k : Fin m} (h : i ≠ k) :
    ∫ R, (mat R.1 *ᵥ x) i * (mat R.1 *ᵥ x) k ∂(haarProb (groupRot m)) = 0 := by
  have h1 := integral_rot (turn h) x fun v => v i * v k
  simp only [turn_fst, turn_snd] at h1
  have h2 : ∀ R : groupRot m, (mat R.1 *ᵥ x) k * -(mat R.1 *ᵥ x) i
      = -((mat R.1 *ᵥ x) i * (mat R.1 *ᵥ x) k) := fun R => by ring
  simp only [h2, integral_neg] at h1
  linarith

lemma sq_rot (x : Fin m → ℝ) (i : Fin m) :
    ∫ R, (mat R.1 *ᵥ x) i * (mat R.1 *ᵥ x) i ∂(haarProb (groupRot m)) = x ⬝ᵥ x / m := by
  have hsame : ∀ k, ∫ R, (mat R.1 *ᵥ x) k * (mat R.1 *ᵥ x) k ∂(haarProb (groupRot m))
      = ∫ R, (mat R.1 *ᵥ x) i * (mat R.1 *ᵥ x) i ∂(haarProb (groupRot m)) := by
    intro k
    by_cases h : i = k
    · rw [h]
    · have h1 := integral_rot (turn h) x fun v => v i * v i
      simpa only [turn_fst] using h1
  have hsum : ∑ k, ∫ R, (mat R.1 *ᵥ x) k * (mat R.1 *ᵥ x) k ∂(haarProb (groupRot m))
      = x ⬝ᵥ x := by
    have hi : ∀ k, Integrable (fun R : groupRot m => (mat R.1 *ᵥ x) k * (mat R.1 *ᵥ x) k)
        (haarProb (groupRot m)) := fun k =>
      integrable_of_continuous ((continuous_rot x k).mul (continuous_rot x k))
    rw [← integral_finsetSum _ fun k _ => hi k]
    have : ∀ R : groupRot m, ∑ k, (mat R.1 *ᵥ x) k * (mat R.1 *ᵥ x) k = x ⬝ᵥ x :=
      fun R => orth_dotProduct R.1 x x
    simp [this]
  have hm : (m : ℝ) ≠ 0 := by exact_mod_cast i.pos.ne'
  rw [eq_div_iff hm, ← hsum, sum_congr rfl fun k _ => hsame k]
  simp [mul_comm]

lemma mean_dot (x y : Fin m → ℝ) :
    ∫ R, (mat R.1 *ᵥ x) ⬝ᵥ y ∂(haarProb (groupRot m)) = 0 := by
  have hi : ∀ i, Integrable (fun R : groupRot m => (mat R.1 *ᵥ x) i * y i)
      (haarProb (groupRot m)) := fun i =>
    integrable_of_continuous ((continuous_rot x i).mul continuous_const)
  simp only [dotProduct]
  rw [integral_finsetSum _ fun i _ => hi i]
  simp [integral_mul_const, mean_rot]

lemma second_dot (x y : Fin m → ℝ) :
    ∫ R, ((mat R.1 *ᵥ x) ⬝ᵥ y) ^ 2 ∂(haarProb (groupRot m)) = (x ⬝ᵥ x) * (y ⬝ᵥ y) / m := by
  have e : ∀ R : groupRot m, ((mat R.1 *ᵥ x) ⬝ᵥ y) ^ 2
      = ∑ i, ∑ k, (mat R.1 *ᵥ x) i * (mat R.1 *ᵥ x) k * (y i * y k) := by
    intro R
    rw [sq, dotProduct, sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun k _ => by ring
  have hc : ∀ i k, Integrable (fun R : groupRot m =>
      (mat R.1 *ᵥ x) i * (mat R.1 *ᵥ x) k * (y i * y k)) (haarProb (groupRot m)) := fun i k =>
    integrable_of_continuous (((continuous_rot x i).mul (continuous_rot x k)).mul continuous_const)
  simp only [e]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun k _ => hc i k]
  calc _ = ∑ i, (x ⬝ᵥ x / m) * (y i * y i) := by
        refine sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun k _ => hc i k, sum_eq_single i]
        · rw [integral_mul_const, sq_rot]
        · intro k _ hk
          rw [integral_mul_const, cross_rot x hk.symm, zero_mul]
        · simp
    _ = _ := by rw [← mul_sum]; simp only [dotProduct]; ring

end OneGroup

/-! ### Theorem 2: mean and variance of the null -/

section Null

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

/-- Coefficients in all groups. -/
abbrev Vec (n : κ → ℕ) := (j : κ) → Fin (n j) → ℝ

/-- The inner product of two maps, from their (scaled) coefficients. -/
def ip (u w : Vec n) : ℝ := ∑ j, u j ⬝ᵥ w j

/-- Independent rotation of every group. -/
def rot (R : Rotations n) (u : Vec n) : Vec n := fun j => mat (R j).1 *ᵥ u j

/-- **Theorem 2, mean.** The surrogate null is centred on zero, for any pair of maps. -/
theorem null_mean (u w : Vec n) : ∫ R, ip (rot R u) w ∂(rotLaw n) = 0 := by
  unfold ip rot rotLaw
  have hi : ∀ j, Integrable (fun R : Rotations n => (mat (R j).1 *ᵥ u j) ⬝ᵥ w j)
      (Measure.pi fun j => haarProb (groupRot (n j))) := fun j =>
    integrable_comp_eval (X := fun j => groupRot (n j)) (i := j)
      (f := fun R : groupRot (n j) => (mat R.1 *ᵥ u j) ⬝ᵥ w j)
      (integrable_of_continuous (continuous_finsetSum _ fun i _ =>
        (continuous_rot (u j) i).mul continuous_const))
  rw [integral_finsetSum _ fun j _ => hi j]
  refine sum_eq_zero fun j _ => ?_
  have := integral_comp_eval (X := fun j => groupRot (n j)) (μ := fun j => haarProb (groupRot (n j))) (i := j)
    (f := fun R : groupRot (n j) => (mat R.1 *ᵥ u j) ⬝ᵥ w j)
    (integrable_of_continuous (continuous_finsetSum _ fun i _ =>
        (continuous_rot (u j) i).mul continuous_const)).aestronglyMeasurable
  rw [this, mean_dot]

/-- **Theorem 2, variance.** Given both maps, the surrogate null has variance
`∑ |u_Λ|² |w_Λ|² / n_Λ`. -/
theorem null_variance (u w : Vec n) :
    ∫ R, (ip (rot R u) w) ^ 2 ∂(rotLaw n) = ∑ j, (u j ⬝ᵥ u j) * (w j ⬝ᵥ w j) / n j := by
  have hc : ∀ j, Continuous fun R : groupRot (n j) => (mat R.1 *ᵥ u j) ⬝ᵥ w j := fun j =>
    continuous_finsetSum _ fun i _ => (continuous_rot (u j) i).mul continuous_const
  have hL : ∀ j, MemLp (fun R : groupRot (n j) => (mat R.1 *ᵥ u j) ⬝ᵥ w j) 2
      (haarProb (groupRot (n j))) := fun j =>
    (hc j).memLp_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hv := variance_sum_pi (μ := fun j => haarProb (groupRot (n j))) hL
  have hone : ∀ j, Var[fun R : groupRot (n j) => (mat R.1 *ᵥ u j) ⬝ᵥ w j;
      haarProb (groupRot (n j))] = (u j ⬝ᵥ u j) * (w j ⬝ᵥ w j) / n j := by
    intro j
    rw [variance_of_integral_eq_zero (hc j).measurable.aemeasurable (mean_dot _ _), second_dot]
  have hfun : (∑ j, fun R : Rotations n => (mat (R j).1 *ᵥ u j) ⬝ᵥ w j)
      = fun R => ip (rot R u) w := by
    funext R; simp [ip, rot]
  have hm : Measurable fun R : Rotations n => ip (rot R u) w := by
    unfold ip rot
    exact Finset.measurable_fun_sum _ fun j _ => (hc j).measurable.comp (measurable_pi_apply j)
  rw [hfun, sum_congr rfl fun j _ => hone j] at hv
  rw [← hv]
  exact (variance_of_integral_eq_zero hm.aemeasurable (null_mean u w)).symm

end Null

/-! ### Theorem 3: the variance gap -/

section Gap

variable {κ : Type*} [Fintype κ] [DecidableEq κ] {n : κ → ℕ}

/-- One index per coefficient: a group and a position within it. -/
abbrev Idx (n : κ → ℕ) := (j : κ) × Fin (n j)

/-- The inner product of two symmetric matrices, `tr(Aᵀ B)`. -/
def frob (A B : Matrix (Idx n) (Idx n) ℝ) : ℝ := ∑ a, ∑ b, A a b * B a b

/-- Total variance in group `j`. -/
def groupTrace (A : Matrix (Idx n) (Idx n) ℝ) (j : κ) : ℝ := ∑ i, A ⟨j, i⟩ ⟨j, i⟩

/-- The homogeneous part of a covariance: average variance within each group, no correlation. -/
noncomputable def homPart (A : Matrix (Idx n) (Idx n) ℝ) : Matrix (Idx n) (Idx n) ℝ :=
  Matrix.diagonal fun a => groupTrace A a.1 / n a.1

lemma frob_diagonal (d : Idx n → ℝ) (B : Matrix (Idx n) (Idx n) ℝ) :
    frob (Matrix.diagonal d) B = ∑ a, d a * B a a := by
  unfold frob
  refine sum_congr rfl fun a _ => ?_
  rw [sum_eq_single a]
  · simp
  · intro b _ hb; simp [Matrix.diagonal_apply_ne _ hb.symm]
  · simp

omit [DecidableEq κ] in
lemma frob_comm (A B : Matrix (Idx n) (Idx n) ℝ) : frob A B = frob B A := by
  simp [frob, mul_comm]

omit [DecidableEq κ] in
lemma frob_sub_left (A B C : Matrix (Idx n) (Idx n) ℝ) :
    frob (A - B) C = frob A C - frob B C := by
  simp [frob, sub_mul, sum_sub_distrib]

omit [DecidableEq κ] in
lemma frob_sub_right (A B C : Matrix (Idx n) (Idx n) ℝ) :
    frob A (B - C) = frob A B - frob A C := by
  rw [frob_comm, frob_sub_left, frob_comm B, frob_comm C]

lemma frob_homPart (A B : Matrix (Idx n) (Idx n) ℝ) :
    frob (homPart A) B = ∑ j, groupTrace A j * groupTrace B j / n j := by
  rw [homPart, frob_diagonal, Fintype.sum_sigma]
  refine sum_congr rfl fun j _ => ?_
  simp only
  rw [← mul_sum]
  simp only [groupTrace]; ring

omit [Fintype κ] in
lemma groupTrace_homPart (A : Matrix (Idx n) (Idx n) ℝ) (j : κ) :
    groupTrace (homPart A) j = groupTrace A j := by
  rcases Nat.eq_zero_or_pos (n j) with h | h
  · have : IsEmpty (Fin (n j)) := by rw [h]; infer_instance
    simp [groupTrace]
  · have h' : (n j : ℝ) ≠ 0 := by exact_mod_cast h.ne'
    conv_lhs => rw [groupTrace]
    simp only [homPart, Matrix.diagonal_apply_eq, sum_const, card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp

/-- The gap is carried entirely by the heterogeneous parts of the two covariances. -/
lemma frob_gap (A B : Matrix (Idx n) (Idx n) ℝ) :
    frob A B - ∑ j, groupTrace A j * groupTrace B j / n j
      = frob (A - homPart A) (B - homPart B) := by
  have h1 : frob (homPart A) B = ∑ j, groupTrace A j * groupTrace B j / n j := frob_homPart A B
  have h2 : frob A (homPart B) = ∑ j, groupTrace A j * groupTrace B j / n j := by
    rw [frob_comm, frob_homPart]
    exact sum_congr rfl fun j _ => by ring
  have h3 : frob (homPart A) (homPart B) = ∑ j, groupTrace A j * groupTrace B j / n j := by
    rw [frob_homPart]
    exact sum_congr rfl fun j _ => by rw [groupTrace_homPart]
  rw [frob_sub_left, frob_sub_right, frob_sub_right, h1, h2, h3]
  ring

omit [DecidableEq κ] in
lemma frob_sq_le (A B : Matrix (Idx n) (Idx n) ℝ) : frob A B ^ 2 ≤ frob A A * frob B B := by
  have h := sum_mul_sq_le_sq_mul_sq (univ : Finset (Idx n × Idx n))
    (fun p => A p.1 p.2) (fun p => B p.1 p.2)
  simp only [Fintype.sum_prod_type] at h
  simpa only [frob, sq] using h

/-- The matrix of second moments of a random coefficient vector. -/
noncomputable def secondMoment (P : Measure (Vec n)) : Matrix (Idx n) (Idx n) ℝ :=
  Matrix.of fun a b => ∫ u, u a.1 a.2 * u b.1 b.2 ∂P

/-- Every product of two coefficients has a finite mean. -/
def FiniteSecond (P : Measure (Vec n)) : Prop :=
  ∀ a b : Idx n, Integrable (fun u : Vec n => u a.1 a.2 * u b.1 b.2) P

omit [DecidableEq κ] in
lemma ip_eq (u w : Vec n) : ip u w = ∑ a : Idx n, u a.1 a.2 * w a.1 a.2 := by
  rw [Fintype.sum_sigma]; rfl

variable {P Q : Measure (Vec n)} [SFinite P] [SFinite Q]

omit [DecidableEq κ] in
/-- Variance of the observed statistic, for independent maps. -/
lemma observed_variance (hP : FiniteSecond P) (hQ : FiniteSecond Q) :
    ∫ p, ip p.1 p.2 ^ 2 ∂(P.prod Q) = frob (secondMoment P) (secondMoment Q) := by
  have e : ∀ p : Vec n × Vec n, ip p.1 p.2 ^ 2 = ∑ a : Idx n, ∑ b : Idx n,
      (p.1 a.1 a.2 * p.1 b.1 b.2) * (p.2 a.1 a.2 * p.2 b.1 b.2) := by
    intro p
    rw [ip_eq, sq, sum_mul_sum]
    exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring
  have hi : ∀ a b : Idx n, Integrable (fun p : Vec n × Vec n =>
      (p.1 a.1 a.2 * p.1 b.1 b.2) * (p.2 a.1 a.2 * p.2 b.1 b.2)) (P.prod Q) := fun a b =>
    (hP a b).mul_prod (hQ a b)
  simp only [e]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hi a b]
  refine sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => hi a b]
  refine sum_congr rfl fun b _ => ?_
  exact integral_prod_mul (fun u : Vec n => u a.1 a.2 * u b.1 b.2)
    (fun w : Vec n => w a.1 a.2 * w b.1 b.2)

omit [DecidableEq κ] in
/-- Mean variance of the surrogates, for independent maps. -/
lemma surrogate_variance (hP : FiniteSecond P) (hQ : FiniteSecond Q) :
    ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) ∂(P.prod Q)
      = ∑ j, groupTrace (secondMoment P) j * groupTrace (secondMoment Q) j / n j := by
  simp only [null_variance]
  have hP' : ∀ j, Integrable (fun u : Vec n => u j ⬝ᵥ u j) P := fun j =>
    integrable_finsetSum _ fun i _ => hP ⟨j, i⟩ ⟨j, i⟩
  have hQ' : ∀ j, Integrable (fun u : Vec n => u j ⬝ᵥ u j) Q := fun j =>
    integrable_finsetSum _ fun i _ => hQ ⟨j, i⟩ ⟨j, i⟩
  have hi : ∀ j, Integrable (fun p : Vec n × Vec n =>
      (p.1 j ⬝ᵥ p.1 j) * (p.2 j ⬝ᵥ p.2 j) / n j) (P.prod Q) := fun j =>
    ((hP' j).mul_prod (hQ' j)).div_const _
  rw [integral_finsetSum _ fun j _ => hi j]
  refine sum_congr rfl fun j _ => ?_
  rw [integral_div]
  congr 1
  have h := integral_prod_mul (μ := P) (ν := Q) (fun u : Vec n => u j ⬝ᵥ u j)
    (fun w : Vec n => w j ⬝ᵥ w j)
  rw [h]
  congr 1
  · exact integral_finsetSum _ fun i _ => hP ⟨j, i⟩ ⟨j, i⟩
  · exact integral_finsetSum _ fun i _ => hQ ⟨j, i⟩ ⟨j, i⟩

/-- **Theorem 3.** For two independent maps, the observed variance minus the mean surrogate
variance is the inner product of the two heterogeneous parts. -/
theorem variance_gap (hP : FiniteSecond P) (hQ : FiniteSecond Q) :
    ∫ p, ip p.1 p.2 ^ 2 ∂(P.prod Q) - ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) ∂(P.prod Q)
      = frob (secondMoment P - homPart (secondMoment P))
          (secondMoment Q - homPart (secondMoment Q)) := by
  rw [observed_variance hP hQ, surrogate_variance hP hQ, frob_gap]

/-- **Theorem 3, bound.** The gap is at most the product of the two amounts of heterogeneity. -/
theorem variance_gap_sq_le (hP : FiniteSecond P) (hQ : FiniteSecond Q) :
    (∫ p, ip p.1 p.2 ^ 2 ∂(P.prod Q)
        - ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) ∂(P.prod Q)) ^ 2
      ≤ frob (secondMoment P - homPart (secondMoment P))
            (secondMoment P - homPart (secondMoment P))
        * frob (secondMoment Q - homPart (secondMoment Q))
            (secondMoment Q - homPart (secondMoment Q)) := by
  rw [variance_gap hP hQ]
  exact frob_sq_le _ _

/-- **Theorem 3, one homogeneous map.** If either map has equal variance and no correlation
within groups, the surrogates have the right variance whatever the other map is. -/
theorem variance_gap_eq_zero (hP : FiniteSecond P) (hQ : FiniteSecond Q)
    (h : secondMoment P = homPart (secondMoment P)
      ∨ secondMoment Q = homPart (secondMoment Q)) :
    ∫ p, ip p.1 p.2 ^ 2 ∂(P.prod Q)
      = ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) ∂(P.prod Q) := by
  rw [← sub_eq_zero, variance_gap hP hQ]
  rcases h with h | h
  · rw [← h, sub_self]; simp [frob]
  · rw [← h, sub_self]; simp [frob]

end Gap

/-! ### Theorem 5: keeping too few modes -/

section Truncation

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Theorem 5, inequality.** Give group `j` the weight `p j`, and let `q j` be the second map's
variance per mode. If the kept groups `S` have the larger values of `q`, then the null built from
`S` alone, scaled to the same total, is at least as wide as the full one. -/
theorem truncation_margin (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (S : Finset ι)
    (hq : ∀ i ∈ S, ∀ j ∉ S, q j ≤ q i) :
    (∑ i, p i * q i) * ∑ i ∈ S, p i ≤ (∑ i ∈ S, p i * q i) * ∑ i, p i := by
  have e1 : ∑ i, p i * q i = ∑ i ∈ S, p i * q i + ∑ i ∈ Sᶜ, p i * q i :=
    (Finset.sum_add_sum_compl S _).symm
  have e2 : ∑ i, p i = ∑ i ∈ S, p i + ∑ i ∈ Sᶜ, p i := (Finset.sum_add_sum_compl S _).symm
  have h : (∑ j ∈ Sᶜ, p j * q j) * ∑ i ∈ S, p i ≤ (∑ i ∈ S, p i * q i) * ∑ j ∈ Sᶜ, p j := by
    rw [mul_comm, sum_mul_sum, sum_mul_sum]
    refine sum_le_sum fun i hi => sum_le_sum fun j hj => ?_
    have := mul_le_mul_of_nonneg_left (hq i hi j (mem_compl.mp hj)) (mul_nonneg (hp i) (hp j))
    nlinarith
  rw [e1, e2]
  nlinarith

end Truncation

end Eigenstrapping
