import EigenstrappingTheory.Beta
import EigenstrappingTheory.Division
import EigenstrappingTheory.GaussianFamily
import EigenstrappingTheory.Size

/-!
# The false positive rate near homogeneity (Theorem 4)

* `corr_no_atoms` : if both maps have a component in a group with two or more modes, no value of
  the rotated correlation has positive probability, so ties have probability zero. With groups of
  one mode only, rotations are sign flips and ties do occur.
* `fpr` : the false positive rate for two independent zero-mean Gaussian maps.
* `fpr_eq_of_homogeneous` : it is `α` if either covariance is homogeneous.
* `second_order_onset` : **Theorem 4.** It is `α + ε_y ε_z h(ε_y, ε_z)` with `h` analytic.
* `onset_isBigO` : there is no first-order term.
-/

open MeasureTheory Measure ProbabilityTheory Matrix Finset
open scoped Topology ENNReal

namespace Eigenstrapping

/-! ### No atoms -/

section NoAtoms

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

lemma tLaw_singleton {m : ℕ} (hm : 2 ≤ m) (c : ℝ) : tLaw m {c} = 0 := by
  have h1 : ¬ m ≤ 1 := by omega
  have e : (fun b : ℝ => 2 * b - 1) ⁻¹' {c} = {(c + 1) / 2} := by
    ext b
    simp only [Set.mem_preimage, Set.mem_singleton_iff]
    constructor <;> intro h <;> linarith
  rw [tLaw, map_apply (by fun_prop) (measurableSet_singleton c), e, halfLaw, ite_eq_right h1,
    betaMeasure]
  exact measure_singleton _

lemma sum_no_atoms (a : κ → ℝ) {j : κ} (hj : 2 ≤ n j) (ha : a j ≠ 0) (c : ℝ) :
    (Measure.pi fun j => tLaw (n j)) {T | ∑ j, a j * T j = c} = 0 := by
  classical
  set P := Measure.pi fun j => tLaw (n j) with hP
  let V : κ → (κ → ℝ) → ℝ := fun i T => a i * T i
  have hV : ∀ i, Measurable (V i) := fun i => (measurable_pi_apply i).const_mul _
  have hind : iIndepFun V P :=
    iIndepFun_pi (μ := fun j => tLaw (n j)) (X := fun i x => a i * x) fun i => by fun_prop
  have h1 := hind.indepFun_finsetSum_of_notMem hV (s := univ.erase j) (i := j) (by simp)
  set Y := ∑ i ∈ univ.erase j, V i with hYdef
  have hY : Measurable Y := by
    have : Y = fun T => ∑ i ∈ univ.erase j, V i T := by
      funext T; rw [hYdef, Finset.sum_apply]
    rw [this]; exact Finset.measurable_sum _ fun i _ => hV i
  have h2 := (indepFun_iff_map_prod_eq_prod_map_map hY.aemeasurable (hV j).aemeasurable).mp h1
  have hs : MeasurableSet {p : ℝ × ℝ | p.1 + p.2 = c} :=
    measurableSet_eq_fun (by fun_prop) (by fun_prop)
  have hj' : P.map (V j) = (tLaw (n j)).map fun x => a j * x := by
    have h4 := (measurePreserving_eval (fun j => tLaw (n j)) j).map_eq
    have h5 : Measurable fun x : ℝ => a j * x := by fun_prop
    have h6 : Measurable (Function.eval j : (κ → ℝ) → ℝ) := measurable_pi_apply j
    rw [← h4, Measure.map_map h5 h6]; rfl
  have h3 : ((P.map Y).prod (P.map (V j))) {p | p.1 + p.2 = c} = 0 := by
    rw [measure_prod_null hs]
    refine Filter.Eventually.of_forall fun y => ?_
    change P.map (V j) (Prod.mk y ⁻¹' {p : ℝ × ℝ | p.1 + p.2 = c}) = 0
    rw [hj', map_apply (by fun_prop) (measurable_prodMk_left hs)]
    have e : (fun x => a j * x) ⁻¹' (Prod.mk y ⁻¹' {p : ℝ × ℝ | p.1 + p.2 = c})
        = {(c - y) / a j} := by
      ext x
      change y + a j * x = c ↔ x = (c - y) / a j
      rw [eq_div_iff ha]
      constructor <;> intro h <;> linarith
    rw [e]; exact tLaw_singleton hj _
  rw [← h2, map_apply (hY.prodMk (hV j)) hs] at h3
  convert h3 using 2
  ext T
  change ∑ i, a i * T i = c ↔ Y T + V j T = c
  rw [hYdef, Finset.sum_apply, ← Finset.sum_erase_add _ _ (mem_univ j)]

lemma len_ne_zero {m : ℕ} {x : Fin m → ℝ} (hx : x ≠ 0) : len x ≠ 0 := by
  have h : 0 < x ⬝ᵥ x :=
    lt_of_le_of_ne (dot_nonneg' x) fun h => hx (dotProduct_self_eq_zero.mp h.symm)
  exact (Real.sqrt_pos.mpr h).ne'

lemma measurable_ip_rot (u w : Vec n) : Measurable fun R : Rotations n => ip (rot R u) w := by
  have h : Measurable fun R : Rotations n => ∑ j, (mat (R j).1 *ᵥ u j) ⬝ᵥ w j := by
    refine Finset.measurable_sum _ fun j _ => ?_
    have h1 : Continuous fun R : groupRot (n j) => (mat R.1 *ᵥ u j) ⬝ᵥ w j := by
      simp only [dotProduct]
      exact continuous_finsetSum _ fun k _ => (continuous_rot (u j) k).mul continuous_const
    exact h1.measurable.comp (measurable_pi_apply j)
  exact h

/-- No value of the rotated inner product has positive probability. -/
theorem ip_no_atoms (u w : Vec n) {j : κ} (hj : 2 ≤ n j) (hu : u j ≠ 0) (hw : w j ≠ 0) (c : ℝ) :
    rotLaw n {R | ip (rot R u) w = c} = 0 := by
  have hs : Measurable fun T : κ → ℝ => ∑ j, len (u j) * len (w j) * T j :=
    Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).const_mul _
  have h : (rotLaw n).map (fun R => ip (rot R u) w) {c}
      = (Measure.pi fun j => tLaw (n j)).map (fun T => ∑ j, len (u j) * len (w j) * T j) {c} := by
    rw [null_law u w]
  rw [map_apply (measurable_ip_rot u w) (measurableSet_singleton c),
    map_apply hs (measurableSet_singleton c)] at h
  exact h.trans (sum_no_atoms (fun j => len (u j) * len (w j)) hj
    (mul_ne_zero (len_ne_zero hu) (len_ne_zero hw)) c)

lemma ip_self_pos {u : Vec n} {j : κ} (hu : u j ≠ 0) : 0 < ip u u :=
  sum_pos' (fun j _ => dot_nonneg' (u j)) ⟨j, mem_univ j,
    lt_of_le_of_ne (dot_nonneg' _) fun h => hu (dotProduct_self_eq_zero.mp h.symm)⟩

/-- No value of the rotated correlation has positive probability. -/
theorem corr_no_atoms (u w : Vec n) {j : κ} (hj : 2 ≤ n j) (hu : u j ≠ 0) (hw : w j ≠ 0) (c : ℝ) :
    rotLaw n {R | corr (rot R u) w = c} = 0 := by
  have hd : √(ip u u * ip w w) ≠ 0 :=
    (Real.sqrt_pos.mpr (mul_pos (ip_self_pos hu) (ip_self_pos hw))).ne'
  have e : {R : Rotations n | corr (rot R u) w = c}
      = {R | ip (rot R u) w = c * √(ip u u * ip w w)} := by
    ext R
    change corr (rot R u) w = c ↔ ip (rot R u) w = _
    rw [corr, ip_rot_rot, div_eq_iff hd]
  rw [e]; exact ip_no_atoms u w hj hu hw _

/-- **Corollary 1 for the correlation, with equality.** -/
theorem corr_either_map_size (P Q : Measure (Plain n)) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (h : Homogeneous (Rotations n) P ∨ Homogeneous (Rotations n) Q)
    (M : ℕ) (hna : ∀ᵐ p ∂P.prod Q, ∀ c,
      rotLaw n {R : Rotations n | corrStat (R • p.1) p.2 = c} = 0) {α : ℝ} {k : ℕ}
    (hα : α * (M + 1) = k) (hk : k ≤ M + 1) :
    ((P.prod (Measure.pi fun _ : Fin M => rotLaw n)).prod Q)
      {ω | pval (fun i => corrStat (collect ω.1.1 ω.1.2 i) ω.2) 0 ≤ α} = ENNReal.ofReal α :=
  either_map_size (G := Rotations n) (X := Plain n) (Z := Plain n) (rotLaw n) P Q h M
    (T := corrStat) measurable_corrStat corr_smul hna hα hk

end NoAtoms

/-! ### Gaussian maps -/

section Gaussian

variable {κ : Type*} [Fintype κ] [DecidableEq κ] {n : κ → ℕ}

/-- Coefficients arranged by group. -/
def byGroup (n : κ → ℕ) : (Idx n → ℝ) →L[ℝ] Vec n :=
  ContinuousLinearMap.pi fun j => ContinuousLinearMap.pi fun i =>
    ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Idx n => ℝ) ⟨j, i⟩

omit [Fintype κ] [DecidableEq κ] in
lemma byGroup_apply (x : Idx n → ℝ) (j : κ) (i : Fin (n j)) : byGroup n x j i = x ⟨j, i⟩ := rfl

omit [DecidableEq κ] in
lemma measurable_byGroup : Measurable (byGroup n) := (byGroup n).continuous.measurable

/-- The same, as coefficients with weights equal to one. -/
def toPlain (x : Idx n → ℝ) : Plain n := byGroup n x

omit [DecidableEq κ] in
lemma measurable_toPlain : Measurable (toPlain (n := n)) := measurable_byGroup

/-- The law of a zero-mean Gaussian map with covariance `A` between its coefficients. -/
noncomputable def gaussVec (A : Matrix (Idx n) (Idx n) ℝ) : Measure (Plain n) :=
  (gaussCov A).map toPlain

instance (A : Matrix (Idx n) (Idx n) ℝ) : IsProbabilityMeasure (gaussVec A) := by
  unfold gaussVec; infer_instance

lemma gaussVec_homogeneous {A : Matrix (Idx n) (Idx n) ℝ} (hA : A.PosDef) (h : A = homPart A) :
    Homogeneous (Rotations n) (gaussVec A) := by
  let P : Measure (Vec n) := (gaussCov A).map (byGroup n)
  have hg : IsGaussian P := by infer_instance
  obtain ⟨h0, h2⟩ := gaussCov_moments hA
  have hm0 : ∫ u, u ∂P = 0 := by
    have h3 := integral_map (μ := gaussCov A) (φ := byGroup n) (f := fun u : Vec n => u)
      measurable_byGroup.aemeasurable aestronglyMeasurable_id
    have h4 := (byGroup n).integral_comp_comm (μ := gaussCov A) (φ := fun x => x)
      IsGaussian.integrable_id
    rw [h3, h4, h0, map_zero]
  have hsm : secondMoment P = A := by
    ext a b
    have hc : ∀ a : Idx n, Measurable fun u : Vec n => u a.1 a.2 := fun a =>
      (measurable_pi_apply a.2).comp (measurable_pi_apply a.1)
    have hm : Measurable fun u : Vec n => u a.1 a.2 * u b.1 b.2 := (hc a).mul (hc b)
    have h3 := integral_map (μ := gaussCov A) (φ := byGroup n)
      (f := fun u : Vec n => u a.1 a.2 * u b.1 b.2) measurable_byGroup.aemeasurable
      hm.aestronglyMeasurable
    change ∫ u, u a.1 a.2 * u b.1 b.2 ∂P = A a b
    rw [h3]; exact h2 a b
  have hr : RotInvariant P := (gaussian_rotInvariant_iff hm0).mpr (by rw [hsm]; exact h)
  intro R
  have e : (fun β : Plain n => R • β) = rot R := funext fun β => smul_plain R β
  rw [e]; exact hr R

/-- No coefficient of a Gaussian map with a positive definite covariance is exactly zero. -/
lemma gaussVec_ne_zero {A : Matrix (Idx n) (Idx n) ℝ} (hA : A.PosDef) {j : κ} (hj : 0 < n j) :
    ∀ᵐ β ∂gaussVec A, (β : Vec n) j ≠ 0 := by
  let i : Fin (n j) := ⟨0, hj⟩
  have hm : MeasurableSet {β : Vec n | β j i ≠ 0} :=
    (measurableSet_eq_fun ((measurable_pi_apply i).comp (measurable_pi_apply j))
      measurable_const).compl
  have h : ∀ᵐ β ∂(gaussCov A).map (byGroup n), (β : Vec n) j i ≠ 0 := by
    rw [ae_map_iff measurable_byGroup.aemeasurable hm]
    obtain ⟨c, -, e⟩ := gaussCov_density hA
    have h1 : ∀ᵐ x : Idx n → ℝ, x ⟨j, i⟩ ≠ 0 := by
      have h3 := Measure.ae_eval_ne (μ := fun _ : Idx n => (volume : Measure ℝ)) ⟨j, i⟩ 0
      rw [← volume_pi] at h3; exact h3
    have h2 : gaussCov A ≪ volume := by rw [e]; exact withDensity_absolutelyContinuous _ _
    exact h2.ae_le h1
  exact h.mono fun β hβ h0 => hβ (by rw [h0]; rfl)

/-- The rotated correlation of two Gaussian maps has no atoms, once a group has two or more
modes. -/
theorem gauss_no_atoms {A B : Matrix (Idx n) (Idx n) ℝ} (hA : A.PosDef) (hB : B.PosDef)
    (hn : ∃ j, 2 ≤ n j) :
    ∀ᵐ p ∂(gaussVec A).prod (gaussVec B), ∀ c,
      rotLaw n {R : Rotations n | corrStat (R • p.1) p.2 = c} = 0 := by
  obtain ⟨j, hj⟩ := hn
  have h1 := (quasiMeasurePreserving_fst (μ := gaussVec A) (ν := gaussVec B)).ae
    (gaussVec_ne_zero hA (j := j) (by omega))
  have h2 := (quasiMeasurePreserving_snd (μ := gaussVec A) (ν := gaussVec B)).ae
    (gaussVec_ne_zero hB (j := j) (by omega))
  filter_upwards [h1, h2] with p h3 h4 c
  simp only [smul_plain]
  exact corr_no_atoms _ _ hj h3 h4 c

/-! ### The false positive rate -/

/-- The event of rejection at level `α`, for maps `β` and `γ` and rotations `r`. -/
def rejects (M : ℕ) (α : ℝ) : Set ((Plain n × (Fin M → Rotations n)) × Plain n) :=
  {ω | pval (fun i => corrStat (collect ω.1.1 ω.1.2 i) ω.2) 0 ≤ α}

/-- The false positive rate at level `α` with `M` surrogates, for independent zero-mean Gaussian
maps with covariances `A` and `B`. -/
noncomputable def fpr (M : ℕ) (α : ℝ) (A B : Matrix (Idx n) (Idx n) ℝ) : ℝ :=
  (((gaussVec A).prod (Measure.pi fun _ : Fin M => rotLaw n)).prod (gaussVec B)).real
    (rejects M α)

/-- **Corollary 1 for Gaussian maps, with equality.** -/
theorem fpr_eq_of_homogeneous {A B : Matrix (Idx n) (Idx n) ℝ} (hA : A.PosDef) (hB : B.PosDef)
    (h : A = homPart A ∨ B = homPart B) (hn : ∃ j, 2 ≤ n j) (M : ℕ) {α : ℝ} {k : ℕ}
    (hα : α * (M + 1) = k) (hk : k ≤ M + 1) : fpr M α A B = α := by
  have hor : Homogeneous (Rotations n) (gaussVec A) ∨ Homogeneous (Rotations n) (gaussVec B) :=
    h.imp (gaussVec_homogeneous hA) (gaussVec_homogeneous hB)
  have hna := gauss_no_atoms hA hB hn
  have h' := corr_either_map_size (gaussVec A) (gaussVec B) hor M hna hα hk
  have hα0 : 0 ≤ α := by
    have h1 : α = k / (M + 1) := by rw [← hα]; field_simp
    rw [h1]; positivity
  have h2 := congrArg ENNReal.toReal h'
  rw [ENNReal.toReal_ofReal hα0] at h2
  exact h2

omit [DecidableEq κ] in
lemma measurableSet_rejects (M : ℕ) {α : ℝ} (hα : 0 ≤ α) :
    MeasurableSet (rejects (n := n) M α) :=
  measurableSet_pval_pair (G := Rotations n) (X := Plain n) (Z := Plain n) (T := corrStat)
    measurable_corrStat hα

/-- The probability of rejection given the two maps. -/
noncomputable def rejectProb (M : ℕ) (α : ℝ) (p : Plain n × Plain n) : ℝ≥0∞ :=
  (Measure.pi fun _ : Fin M => rotLaw n) {r | ((p.1, r), p.2) ∈ rejects M α}

omit [DecidableEq κ] in
lemma measurable_rejectProb (M : ℕ) {α : ℝ} (hα : 0 ≤ α) :
    Measurable (rejectProb (n := n) M α) := by
  have hf : Measurable fun q : (Plain n × Plain n) × (Fin M → Rotations n) =>
      ((q.1.1, q.2), q.1.2) := by fun_prop
  exact measurable_measure_prodMk_left (hf (measurableSet_rejects M hα))

lemma fpr_eq_integral (M : ℕ) {α : ℝ} (hα : 0 ≤ α) (A B : Matrix (Idx n) (Idx n) ℝ) :
    fpr M α A B = ∫ x, (rejectProb M α (toPlain x.1, toPlain x.2)).toReal
      ∂(gaussCov A).prod (gaussCov B) := by
  have hm := measurable_rejectProb (n := n) M hα
  have hS := measurableSet_rejects (n := n) M hα
  have h1 : ((gaussVec A).prod (Measure.pi fun _ : Fin M => rotLaw n)).prod (gaussVec B)
      (rejects M α) = ∫⁻ p, rejectProb M α p ∂(gaussVec A).prod (gaussVec B) := by
    rw [prod_apply_symm hS, lintegral_prod_symm _ hm.aemeasurable]
    refine lintegral_congr fun z => ?_
    rw [prod_apply (measurable_prodMk_right hS)]
    rfl
  have h2 : (gaussVec A).prod (gaussVec B)
      = ((gaussCov A).prod (gaussCov B)).map (Prod.map toPlain toPlain) :=
    Measure.map_prod_map _ _ measurable_toPlain measurable_toPlain
  have hg : Measurable (Prod.map (toPlain (n := n)) (toPlain (n := n))) :=
    measurable_toPlain.prodMap measurable_toPlain
  rw [fpr, Measure.real, h1, h2, lintegral_map hm hg, integral_toReal]
  · rfl
  · exact (hm.comp hg).aemeasurable
  · exact Filter.Eventually.of_forall fun x => (measure_lt_top _ _)

/-- **Theorem 4 (second-order onset).** Let two independent Gaussian maps have covariances
`A₀ + ε_y E` and `B₀ + ε_z E'`, with `A₀` and `B₀` homogeneous and positive definite, and let
`α (M + 1)` be an integer. If some group has two or more modes, the false positive rate is
`α + ε_y ε_z h(ε_y, ε_z)` near zero, with `h` analytic. -/
theorem second_order_onset {A₀ B₀ E E' : Matrix (Idx n) (Idx n) ℝ} (hA₀ : A₀.PosDef)
    (hB₀ : B₀.PosDef) (hA : A₀ = homPart A₀) (hB : B₀ = homPart B₀) (hE : E.IsSymm)
    (hE' : E'.IsSymm) (hn : ∃ j, 2 ≤ n j) (M : ℕ) {α : ℝ} {k : ℕ} (hα : α * (M + 1) = k)
    (hk : k ≤ M + 1) :
    ∃ h : ℝ × ℝ → ℝ, AnalyticAt ℝ h (0, 0) ∧ ∀ᶠ ε in 𝓝 ((0, 0) : ℝ × ℝ),
      fpr M α (A₀ + ε.1 • E) (B₀ + ε.2 • E') = α + ε.1 * ε.2 * h ε := by
  have hα0 : 0 ≤ α := by
    have h1 : α = k / (M + 1) := by rw [← hα]; field_simp
    rw [h1]; positivity
  have ha : AnalyticAt ℝ (fun ε : ℝ × ℝ => fpr M α (A₀ + ε.1 • E) (B₀ + ε.2 • E') - α) (0, 0) := by
    simp only [fpr_eq_integral M hα0]
    refine AnalyticAt.sub (pair_analytic hA₀ hB₀ hE hE'
      (g := fun x => (rejectProb M α (toPlain x.1, toPlain x.2)).toReal) ?_ fun x => ?_)
      analyticAt_const
    · exact ((measurable_rejectProb M hα0).comp
        (measurable_toPlain.prodMap measurable_toPlain)).ennreal_toReal
    · rw [abs_of_nonneg ENNReal.toReal_nonneg]
      refine ENNReal.toReal_le_of_le_ofReal zero_le_one ?_
      rw [ENNReal.ofReal_one]; exact prob_le_one
  obtain ⟨h, hh, he⟩ := divisible_of_zero_on_axes ha
    (by
      filter_upwards [posDef_perturb hA₀ hE] with ε hε
      simp only [zero_smul, add_zero]
      rw [fpr_eq_of_homogeneous hε hB₀ (Or.inr hB) hn M hα hk, sub_self])
    (by
      filter_upwards [posDef_perturb hB₀ hE'] with ε hε
      simp only [zero_smul, add_zero]
      rw [fpr_eq_of_homogeneous hA₀ hε (Or.inl hA) hn M hα hk, sub_self])
  exact ⟨h, hh, he.mono fun ε hε => by linarith⟩

/-- **No first-order term.** If both maps are heterogeneous to degree `ε`, the error is
`O(ε²)`. -/
theorem onset_isBigO {A₀ B₀ E E' : Matrix (Idx n) (Idx n) ℝ} (hA₀ : A₀.PosDef)
    (hB₀ : B₀.PosDef) (hA : A₀ = homPart A₀) (hB : B₀ = homPart B₀) (hE : E.IsSymm)
    (hE' : E'.IsSymm) (hn : ∃ j, 2 ≤ n j) (M : ℕ) {α : ℝ} {k : ℕ} (hα : α * (M + 1) = k)
    (hk : k ≤ M + 1) :
    (fun ε : ℝ => fpr M α (A₀ + ε • E) (B₀ + ε • E') - α) =O[𝓝 0] fun ε => ε ^ 2 := by
  obtain ⟨h, hh, he⟩ := second_order_onset hA₀ hB₀ hA hB hE hE' hn M hα hk
  have hd : Filter.Tendsto (fun ε : ℝ => (ε, ε)) (𝓝 0) (𝓝 (0, 0)) :=
    (continuous_id.prodMk continuous_id).tendsto' _ _ rfl
  have hb : (fun ε : ℝ => h (ε, ε)) =O[𝓝 0] fun _ => (1 : ℝ) :=
    (hh.continuousAt.tendsto.comp hd).isBigO_one ℝ
  have h1 := (Asymptotics.isBigO_refl (fun ε : ℝ => ε ^ 2) (𝓝 0)).mul hb
  simp only [mul_one] at h1
  refine h1.congr' ?_ Filter.EventuallyEq.rfl
  filter_upwards [hd.eventually he] with ε hε
  rw [hε]; ring

end Gaussian

end Eigenstrapping
