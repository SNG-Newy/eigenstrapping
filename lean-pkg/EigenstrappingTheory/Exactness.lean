import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Group.Measure
import Mathlib.MeasureTheory.Group.Arithmetic
import Mathlib.MeasureTheory.Integral.Lebesgue.Markov
import Mathlib.Tactic

/-!
# Exactness of eigenstrapping, in general form

`X` is the space of (scaled) modal coefficients of a brain map, `G` the group of within-eigengroup
rotations acting on it, `μ` Haar probability measure on `G`, and `ν` the law of the observed map.
Surrogates are `R m • y` with `R 1, …, R M` independent draws from `μ`.

* `exact_of_homogeneous` : Theorem 1. If `ν` is invariant under `G`, then `P(p ≤ α) ≤ α`,
  for any statistic, any number of surrogates and any law of the second map.
* `exchangeable_iff_homogeneous` : the converse. The observed map is exchangeable with its
  surrogates if and only if `ν` is invariant under `G`.
* `max_exact` : Theorem 11. The larger of the two p-values is valid if either law is invariant.
-/

open MeasureTheory Measure Finset
open scoped ENNReal

namespace Eigenstrapping

/-! ### Ranks -/

section Rank

variable {ι : Type*} [Fintype ι]

/-- The number of maps whose statistic is at least as large as that of map `j`, counting `j`. -/
noncomputable def rank (f : ι → ℝ) (j : ι) : ℕ := by
  classical exact (univ.filter fun i => f j ≤ f i).card

/-- The permutation p-value of map `j`. With `M` surrogates and one observed map this is
`(1 + #{surrogates at least as large}) / (M + 1)`. -/
noncomputable def pval (f : ι → ℝ) (j : ι) : ℝ := rank f j / Fintype.card ι

lemma card_rank_le (f : ι → ℝ) (k : ℕ) [DecidablePred fun j => rank f j ≤ k] :
    (univ.filter fun j => rank f j ≤ k).card ≤ k := by
  classical
  rcases (univ.filter fun j => rank f j ≤ k).eq_empty_or_nonempty with h | h
  · simp [h]
  · obtain ⟨j, hj, hmin⟩ := exists_min_image _ f h
    refine le_trans ?_ (mem_filter.mp hj).2
    unfold rank
    refine card_le_card fun i hi => ?_
    simpa using hmin i hi

lemma rank_comp_perm (f : ι → ℝ) (σ : Equiv.Perm ι) (j : ι) :
    rank (f ∘ σ) j = rank f (σ j) := by
  classical
  unfold rank
  refine card_bij (fun i _ => σ i) ?_ ?_ ?_
  · intro i hi; simpa using hi
  · intro a _ b _ h; exact σ.injective h
  · intro b hb; exact ⟨σ.symm b, by simpa using hb, by simp⟩

lemma measurable_rank {Ω : Type*} [MeasurableSpace Ω] {f : Ω → ι → ℝ}
    (hf : ∀ i, Measurable fun ω => f ω i) (j : ι) : Measurable fun ω => rank (f ω) j := by
  classical
  have : (fun ω => rank (f ω) j) = fun ω => ∑ i, if f ω j ≤ f ω i then 1 else 0 := by
    funext ω
    unfold rank
    exact card_filter _ _
  rw [this]
  refine Finset.measurable_sum _ fun i _ => ?_
  exact Measurable.ite (measurableSet_le (hf j) (hf i)) measurable_const measurable_const

lemma pval_le_iff [Nonempty ι] (f : ι → ℝ) (j : ι) {α : ℝ} (hα : 0 ≤ α) :
    pval f j ≤ α ↔ rank f j ≤ ⌊α * Fintype.card ι⌋₊ := by
  have hc : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  rw [pval, div_le_iff₀ hc, Nat.le_floor_iff (by positivity)]

end Rank

/-! ### Exchangeable collections of maps -/

section Exchangeable

variable {ι X : Type*} [Fintype ι] [MeasurableSpace X]

/-- The joint law of a finite collection of maps does not depend on their order. -/
def Exchangeable (S : Measure (ι → X)) : Prop :=
  ∀ σ : Equiv.Perm ι, S.map (fun s => s ∘ σ) = S

/-- A statistic computed for every map, possibly using the whole collection (as z-scoring does),
that does not depend on the order in which the maps are listed. -/
def Equivariant (f : (ι → X) → ι → ℝ) : Prop :=
  ∀ (σ : Equiv.Perm ι) (s : ι → X), f (s ∘ σ) = f s ∘ σ

omit [Fintype ι] in
lemma measurable_comp_perm (σ : Equiv.Perm ι) : Measurable fun s : ι → X => s ∘ σ :=
  Measurable.of_eval fun i => measurable_pi_apply (σ i)

lemma rank_prob_le {S : Measure (ι → X)} [IsProbabilityMeasure S] (hS : Exchangeable S)
    {f : (ι → X) → ι → ℝ} (hf : ∀ i, Measurable fun s => f s i) (he : Equivariant f)
    (j : ι) (k : ℕ) : Fintype.card ι * S {s | rank (f s) j ≤ k} ≤ k := by
  classical
  have hm : ∀ i, MeasurableSet {s | rank (f s) i ≤ k} := fun i =>
    measurableSet_le (measurable_rank hf i) measurable_const
  have hsame : ∀ i, S {s | rank (f s) i ≤ k} = S {s | rank (f s) j ≤ k} := by
    intro i
    conv_rhs => rw [← hS (Equiv.swap i j), map_apply (measurable_comp_perm _) (hm j)]
    congr 1
    ext s
    have e : rank (f (s ∘ Equiv.swap i j)) j = rank (f s) i := by
      rw [he, rank_comp_perm, Equiv.swap_apply_right]
    change rank (f s) i ≤ k ↔ rank (f (s ∘ Equiv.swap i j)) j ≤ k
    rw [e]
  calc (Fintype.card ι : ℝ≥0∞) * S {s | rank (f s) j ≤ k}
      = ∑ i, S {s | rank (f s) i ≤ k} := by simp [hsame]
    _ = ∑ i, ∫⁻ s, Set.indicator {s | rank (f s) i ≤ k} 1 s ∂S := by
        refine sum_congr rfl fun i _ => ?_
        rw [lintegral_indicator_one (hm i)]
    _ = ∫⁻ s, ∑ i, Set.indicator {s | rank (f s) i ≤ k} 1 s ∂S := by
        rw [lintegral_finsetSum]
        exact fun i _ => measurable_one.indicator (hm i)
    _ ≤ ∫⁻ _, (k : ℝ≥0∞) ∂S := by
        refine lintegral_mono fun s => ?_
        have : (∑ i, Set.indicator {s | rank (f s) i ≤ k} (1 : (ι → X) → ℝ≥0∞) s)
            = ((univ.filter fun i => rank (f s) i ≤ k).card : ℝ≥0∞) := by
          rw [card_filter]
          push_cast
          exact sum_congr rfl fun i _ => by simp [Set.indicator_apply]
        rw [this]
        exact_mod_cast card_rank_le (f s) k
    _ = k := by simp

/-- A rank test on an exchangeable collection has level `α`. -/
theorem exact_of_exchangeable [Nonempty ι] {S : Measure (ι → X)} [IsProbabilityMeasure S]
    (hS : Exchangeable S) {f : (ι → X) → ι → ℝ} (hf : ∀ i, Measurable fun s => f s i)
    (he : Equivariant f) (j : ι) {α : ℝ} (hα : 0 ≤ α) :
    S {s | pval (f s) j ≤ α} ≤ ENNReal.ofReal α := by
  have hc : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have h := rank_prob_le hS hf he j ⌊α * Fintype.card ι⌋₊
  simp only [pval_le_iff _ _ hα]
  set q := S {s | rank (f s) j ≤ ⌊α * Fintype.card ι⌋₊}
  have h2 : (Fintype.card ι : ℝ≥0∞) * q ≤ Fintype.card ι * ENNReal.ofReal α := by
    refine h.trans ?_
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul hc.le]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [mul_comm (Fintype.card ι : ℝ)]
    exact Nat.floor_le (by positivity)
  exact (ENNReal.mul_le_mul_iff_right (by simp) (by simp)).mp h2

end Exchangeable

/-! ### Surrogates -/

section Surrogates

variable {G X : Type*} [Group G] [MeasurableSpace G] [MeasurableSpace X] [MulAction G X]

/-- A map is homogeneous if its law is unchanged by every within-eigengroup rotation. -/
def Homogeneous (G : Type*) [Group G] [MulAction G X] (ν : Measure X) : Prop :=
  ∀ g : G, ν.map (fun x => g • x) = ν

/-- The observed map in position `0`, followed by its `M` surrogates. -/
def collect {M : ℕ} (y : X) (r : Fin M → G) : Fin (M + 1) → X :=
  Fin.cons y fun m => r m • y

/-- The joint law of an observed map drawn from `ν` and `M` surrogates. -/
noncomputable def joint (μ : Measure G) (ν : Measure X) (M : ℕ) : Measure (Fin (M + 1) → X) :=
  (ν.prod (Measure.pi fun _ : Fin M => μ)).map fun p => collect p.1 p.2

variable [MeasurableSMul₂ G X]

lemma measurable_collect {M : ℕ} :
    Measurable fun p : X × (Fin M → G) => (collect p.1 p.2 : Fin (M + 1) → X) := by
  refine Measurable.of_eval fun i => ?_
  refine Fin.cases ?_ (fun m => ?_) i
  · simpa [collect] using measurable_fst
  · have h := ((measurable_pi_apply m).comp (measurable_snd (α := X) (β := Fin M → G))).smul
      (measurable_fst (α := X) (β := Fin M → G))
    exact h

instance (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (M : ℕ) : IsProbabilityMeasure (joint μ ν M) :=
  ⟨by rw [joint, map_apply measurable_collect MeasurableSet.univ]; simp⟩

/-- `M + 1` independent rotations of one map. -/
noncomputable def allRotated (μ : Measure G) (ν : Measure X) (ι : Type*) [Fintype ι] :
    Measure (ι → X) :=
  ((Measure.pi fun _ : ι => μ).prod ν).map fun p i => p.1 i • p.2

lemma measurable_allRotated {ι : Type*} :
    Measurable fun p : (ι → G) × X => fun i => p.1 i • p.2 :=
  Measurable.of_eval fun i => ((measurable_pi_apply i).comp measurable_fst).smul measurable_snd

lemma exchangeable_allRotated {ι : Type*} [Fintype ι] (μ : Measure G) (ν : Measure X)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] : Exchangeable (allRotated μ ν ι) := by
  intro σ
  have hσ : MeasurePreserving (fun r : ι → G => r ∘ σ)
      (Measure.pi fun _ : ι => μ) (Measure.pi fun _ : ι => μ) := by
    have h := measurePreserving_piCongrLeft (fun _ : ι => μ) σ.symm
    convert h using 1
    funext r i
    simp [MeasurableEquiv.piCongrLeft, Equiv.piCongrLeft, Equiv.piCongrLeft']
  have h2 := hσ.prod (MeasurePreserving.id ν)
  unfold allRotated
  rw [map_map (measurable_comp_perm σ) measurable_allRotated]
  conv_rhs => rw [← h2.map_eq, map_map measurable_allRotated h2.measurable]
  rfl

variable [MeasurableMul₂ G]

/-- For a homogeneous map, the observed map and its surrogates have the same joint law as
`M + 1` independent rotations of one map. This is the step `(R₀, R₁R₀, …)` in Theorem 1. -/
lemma joint_eq_allRotated [MeasurableInv G] (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ]
    [μ.IsMulRightInvariant] [IsProbabilityMeasure ν] (hν : Homogeneous G ν) (M : ℕ) :
    joint μ ν M = allRotated μ ν (Fin (M + 1)) := by
  set P := Measure.pi fun _ : Fin M => μ
  have hskew : MeasurePreserving
      (fun p : G × (X × (Fin M → G)) => (p.1, (p.1 • p.2.1, fun m => p.2.2 m * p.1⁻¹)))
      (μ.prod (ν.prod P)) (μ.prod (ν.prod P)) := by
    refine MeasurePreserving.skew_product (MeasurePreserving.id μ)
      (g := fun a (q : X × (Fin M → G)) => (a • q.1, fun m => q.2 m * a⁻¹)) ?_ ?_
    · refine Measurable.prodMk ?_ (Measurable.of_eval fun m => ?_)
      · exact measurable_fst.smul (measurable_fst.comp measurable_snd)
      · exact ((measurable_pi_apply m).comp (measurable_snd.comp measurable_snd)).mul
          measurable_fst.inv
    · refine Filter.Eventually.of_forall fun a => ?_
      have h1 : MeasurePreserving (fun x : X => a • x) ν ν := ⟨measurable_const_smul a, hν a⟩
      have h2 : MeasurePreserving (fun r : Fin M → G => fun m => r m * a⁻¹) P P :=
        measurePreserving_mul_right P (fun _ => a⁻¹)
      exact (h1.prod h2).map_eq
  have hshuf : MeasurePreserving
      (fun p : (Fin (M + 1) → G) × X => (p.1 0, (p.2, fun m : Fin M => p.1 m.succ)))
      ((Measure.pi fun _ : Fin (M + 1) => μ).prod ν) (μ.prod (ν.prod P)) := by
    have a := (measurePreserving_piFinSuccAbove (fun _ : Fin (M + 1) => μ) 0).prod
      (MeasurePreserving.id ν)
    have b := measurePreserving_prodAssoc μ P ν
    have c := (MeasurePreserving.id μ).prod (measurePreserving_swap (μ := P) (ν := ν))
    exact c.comp (b.comp a)
  have hsnd := measurePreserving_snd (μ := μ) (ν := ν.prod P)
  have hall := hsnd.comp (hskew.comp hshuf)
  unfold joint allRotated
  rw [← hall.map_eq, map_map measurable_collect hall.measurable]
  congr 1
  funext p i
  refine Fin.cases ?_ (fun m => ?_) i
  · simp [collect]
  · simp [collect, smul_smul]

/-- A homogeneous map is exchangeable with its surrogates. -/
theorem exchangeable_of_homogeneous [MeasurableInv G] (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ]
    [μ.IsMulRightInvariant] [IsProbabilityMeasure ν] (hν : Homogeneous G ν) (M : ℕ) :
    Exchangeable (joint μ ν M) := by
  rw [joint_eq_allRotated μ ν hν M]
  exact exchangeable_allRotated μ ν

/-- The law of one randomly rotated map. -/
noncomputable def rotated (μ : Measure G) (ν : Measure X) : Measure X :=
  (μ.prod ν).map fun p => p.1 • p.2

/-- A randomly rotated map is homogeneous, whatever the law of the original. -/
theorem homogeneous_rotated (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ]
    [μ.IsMulLeftInvariant] [IsProbabilityMeasure ν] : Homogeneous G (rotated μ ν) := by
  intro g
  have h := (measurePreserving_mul_left μ g).prod (MeasurePreserving.id ν)
  have hs : Measurable fun p : G × X => p.1 • p.2 := measurable_fst.smul measurable_snd
  unfold rotated
  rw [map_map (measurable_const_smul g) hs]
  conv_rhs => rw [← h.map_eq, map_map hs h.measurable]
  congr 1
  funext p
  simp [mul_smul]

/-- **Converse of Theorem 1.** With at least one surrogate, the observed map is exchangeable with
its surrogates only if it is homogeneous. -/
theorem homogeneous_of_exchangeable (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ]
    [μ.IsMulLeftInvariant] [IsProbabilityMeasure ν] {M : ℕ} (hM : 0 < M)
    (h : Exchangeable (joint μ ν M)) : Homogeneous G ν := by
  obtain ⟨N, rfl⟩ : ∃ N, M = N + 1 := ⟨M - 1, by omega⟩
  have h0 : (joint μ ν (N + 1)).map (fun s => s 0) = ν := by
    unfold joint
    rw [map_map (measurable_pi_apply 0) measurable_collect]
    exact measurePreserving_fst.map_eq
  have h1 : (joint μ ν (N + 1)).map (fun s => s 1) = rotated μ ν := by
    have e := (measurePreserving_eval (fun _ : Fin (N + 1) => μ) 0).prod (MeasurePreserving.id ν)
    have e2 := e.comp (measurePreserving_swap (μ := ν) (ν := Measure.pi fun _ : Fin (N + 1) => μ))
    have hs : Measurable fun p : G × X => p.1 • p.2 := measurable_fst.smul measurable_snd
    unfold joint rotated
    rw [map_map (measurable_pi_apply 1) measurable_collect, ← e2.map_eq,
      map_map hs e2.measurable]
    rfl
  have h2 : ν = rotated μ ν := by
    rw [← h1, ← h0]
    conv_lhs => rw [← h (Equiv.swap 0 1)]
    rw [map_map (measurable_pi_apply 0) (measurable_comp_perm _), h0]
    have : (fun s : Fin (N + 1 + 1) → X => s 0) ∘ (fun s => s ∘ Equiv.swap 0 1)
        = fun s => s 1 := by
      funext s; simp
    rw [this]
  rw [h2]
  exact homogeneous_rotated μ ν

/-- **Theorem 1 and its converse.** -/
theorem exchangeable_iff_homogeneous [MeasurableInv G] (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ]
    [μ.IsMulLeftInvariant] [μ.IsMulRightInvariant] [IsProbabilityMeasure ν] {M : ℕ} (hM : 0 < M) :
    Exchangeable (joint μ ν M) ↔ Homogeneous G ν :=
  ⟨homogeneous_of_exchangeable μ ν hM, fun h => exchangeable_of_homogeneous μ ν h M⟩

/-! ### Tests -/

omit [MeasurableSpace X] in
lemma equivariant_apply {ι : Type*} [Fintype ι] (T : X → ℝ) :
    Equivariant fun (s : ι → X) i => T (s i) := fun _ _ => rfl

/-- **Theorem 1, general form.** The test is exact for any statistic that treats all `M + 1` maps
alike. The statistic may use the whole collection, for example to z-score or rank-remap. -/
theorem exact_of_homogeneous' [MeasurableInv G] (μ : Measure G) (ν : Measure X)
    [IsProbabilityMeasure μ] [μ.IsMulRightInvariant] [IsProbabilityMeasure ν]
    (hν : Homogeneous G ν) (M : ℕ) {f : (Fin (M + 1) → X) → Fin (M + 1) → ℝ}
    (hf : ∀ i, Measurable fun s => f s i) (he : Equivariant f) {α : ℝ} (hα : 0 ≤ α) :
    joint μ ν M {s | pval (f s) 0 ≤ α} ≤ ENNReal.ofReal α :=
  exact_of_exchangeable (exchangeable_of_homogeneous μ ν hν M) hf he 0 hα

/-- **Theorem 1.** For a fixed second map `z`, take `T = T(·, z)`. -/
theorem exact_of_homogeneous [MeasurableInv G] (μ : Measure G) (ν : Measure X)
    [IsProbabilityMeasure μ] [μ.IsMulRightInvariant] [IsProbabilityMeasure ν]
    (hν : Homogeneous G ν) (M : ℕ) {T : X → ℝ} (hT : Measurable T) {α : ℝ} (hα : 0 ≤ α) :
    (ν.prod (Measure.pi fun _ : Fin M => μ))
      {ω | pval (fun i => T (collect ω.1 ω.2 i)) 0 ≤ α} ≤ ENNReal.ofReal α := by
  have h := exact_of_homogeneous' μ ν hν M (f := fun s i => T (s i))
    (fun i => hT.comp (measurable_pi_apply i)) (equivariant_apply T) hα
  have hm : MeasurableSet {s : Fin (M + 1) → X | pval (fun i => T (s i)) 0 ≤ α} := by
    simp only [pval_le_iff _ _ hα]
    exact measurableSet_le (measurable_rank (fun i => hT.comp (measurable_pi_apply i)) 0)
      measurable_const
  rwa [joint, map_apply measurable_collect hm] at h

end Surrogates

/-! ### Two maps -/

section TwoMaps

lemma prod_le_of_fiber {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] (P : Measure Ω)
    (Q : Measure Ω') [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {A : Set (Ω × Ω')}
    (hA : MeasurableSet A) {c : ℝ≥0∞} (h : ∀ b, P {a | (a, b) ∈ A} ≤ c) : (P.prod Q) A ≤ c := by
  rw [prod_apply_symm hA]
  calc ∫⁻ b, P ((fun a => (a, b)) ⁻¹' A) ∂Q ≤ ∫⁻ _, c ∂Q := lintegral_mono fun b => h b
    _ = c := by simp

lemma prod_le_of_fiber' {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] (P : Measure Ω)
    (Q : Measure Ω') [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {A : Set (Ω × Ω')}
    (hA : MeasurableSet A) {c : ℝ≥0∞} (h : ∀ a, Q {b | (a, b) ∈ A} ≤ c) : (P.prod Q) A ≤ c := by
  rw [prod_apply hA]
  calc ∫⁻ a, Q (Prod.mk a ⁻¹' A) ∂P ≤ ∫⁻ _, c ∂P := lintegral_mono fun a => h a
    _ = c := by simp

variable {G X H Z : Type*}
  [Group G] [MeasurableSpace G] [MeasurableMul₂ G] [MeasurableInv G]
  [MeasurableSpace X] [MulAction G X] [MeasurableSMul₂ G X]
  [Group H] [MeasurableSpace H] [MeasurableMul₂ H] [MeasurableInv H]
  [MeasurableSpace Z] [MulAction H Z] [MeasurableSMul₂ H Z]

omit [MeasurableMul₂ G] [MeasurableInv G] in
lemma measurableSet_pval_left {M : ℕ} {W : Type*} [MeasurableSpace W] {T : X → Z → ℝ}
    (hT : Measurable (Function.uncurry T)) {α : ℝ} (hα : 0 ≤ α) :
    MeasurableSet {ω : (X × (Fin M → G)) × (Z × W) |
      pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2.1) 0 ≤ α} := by
  simp only [pval_le_iff _ _ hα]
  refine measurableSet_le (measurable_rank (fun i => ?_) 0) measurable_const
  exact hT.comp (((measurable_pi_apply i).comp (measurable_collect.comp measurable_fst)).prodMk
    (measurable_fst.comp measurable_snd))

omit [MeasurableMul₂ H] [MeasurableInv H] in
lemma measurableSet_pval_right {M : ℕ} {W : Type*} [MeasurableSpace W] {T : X → Z → ℝ}
    (hT : Measurable (Function.uncurry T)) {α : ℝ} (hα : 0 ≤ α) :
    MeasurableSet {ω : (X × W) × (Z × (Fin M → H)) |
      pval (fun i => T ω.1.1 (collect ω.2.1 ω.2.2 i)) 0 ≤ α} := by
  simp only [pval_le_iff _ _ hα]
  refine measurableSet_le (measurable_rank (fun i => ?_) 0) measurable_const
  exact hT.comp ((measurable_fst.comp measurable_fst).prodMk
    ((measurable_pi_apply i).comp (measurable_collect.comp measurable_snd)))

/-- **Theorem 1 with a random second map.** Nothing is assumed about the law of `z`, except that
it is independent of `y`. `W` carries any further randomness attached to `z`. -/
theorem exact_random {W : Type*} [MeasurableSpace W] (μ : Measure G) (ν : Measure X)
    (κ : Measure (Z × W)) [IsProbabilityMeasure μ] [μ.IsMulRightInvariant]
    [IsProbabilityMeasure ν] [IsProbabilityMeasure κ] (hν : Homogeneous G ν) (M : ℕ)
    {T : X → Z → ℝ} (hT : Measurable (Function.uncurry T)) {α : ℝ} (hα : 0 ≤ α) :
    ((ν.prod (Measure.pi fun _ : Fin M => μ)).prod κ)
      {ω | pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2.1) 0 ≤ α} ≤ ENNReal.ofReal α :=
  prod_le_of_fiber _ _ (measurableSet_pval_left hT hα) fun b =>
    exact_of_homogeneous μ ν hν M (T := fun x => T x b.1)
      (hT.comp (measurable_id.prodMk measurable_const)) hα

/-- The same test with the second map rotated. -/
theorem exact_random' {W : Type*} [MeasurableSpace W] (μ : Measure H) (ν : Measure Z)
    (κ : Measure (X × W)) [IsProbabilityMeasure μ] [μ.IsMulRightInvariant]
    [IsProbabilityMeasure ν] [IsProbabilityMeasure κ] (hν : Homogeneous H ν) (M : ℕ)
    {T : X → Z → ℝ} (hT : Measurable (Function.uncurry T)) {α : ℝ} (hα : 0 ≤ α) :
    (κ.prod (ν.prod (Measure.pi fun _ : Fin M => μ)))
      {ω | pval (fun i => T ω.1.1 (collect ω.2.1 ω.2.2 i)) 0 ≤ α} ≤ ENNReal.ofReal α :=
  prod_le_of_fiber' _ _ (measurableSet_pval_right hT hα) fun b =>
    exact_of_homogeneous μ ν hν M (T := fun z => T b.1 z)
      (hT.comp (measurable_const.prodMk measurable_id)) hα

/-- **Theorem 11 (one right model is enough).** Rotate `y` in one model and `z` in another, and
report the larger p-value. For independent maps the test has level `α` if *either* model is right.
The two groups, statistics and numbers of surrogates may differ. -/
theorem max_exact (μ : Measure G) (ν : Measure X) (μ' : Measure H) (ν' : Measure Z)
    [IsProbabilityMeasure μ] [μ.IsMulRightInvariant] [IsProbabilityMeasure ν]
    [IsProbabilityMeasure μ'] [μ'.IsMulRightInvariant] [IsProbabilityMeasure ν']
    (h : Homogeneous G ν ∨ Homogeneous H ν') (M M' : ℕ) {T T' : X → Z → ℝ}
    (hT : Measurable (Function.uncurry T)) (hT' : Measurable (Function.uncurry T'))
    {α : ℝ} (hα : 0 ≤ α) :
    ((ν.prod (Measure.pi fun _ : Fin M => μ)).prod (ν'.prod (Measure.pi fun _ : Fin M' => μ')))
      {ω | max (pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2.1) 0)
               (pval (fun i => T' ω.1.1 (collect ω.2.1 ω.2.2 i)) 0) ≤ α} ≤ ENNReal.ofReal α := by
  rcases h with h | h
  · exact (measure_mono (Set.ofPred_subset_ofPred.mpr fun ω hω => (max_le_iff.mp hω).1)).trans
      (exact_random μ ν (ν'.prod (Measure.pi fun _ : Fin M' => μ')) h M hT hα)
  · exact (measure_mono (Set.ofPred_subset_ofPred.mpr fun ω hω => (max_le_iff.mp hω).2)).trans
      (exact_random' μ' ν' (ν.prod (Measure.pi fun _ : Fin M => μ)) h M' hT' hα)

/-- **The gate.** Adding any further condition for rejection, such as passing a homogeneity check,
cannot raise the false positive rate. -/
theorem gate {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (p : Ω → ℝ) (pass : Ω → Prop)
    {α : ℝ} (h : P {ω | p ω ≤ α} ≤ ENNReal.ofReal α) :
    P {ω | p ω ≤ α ∧ pass ω} ≤ ENNReal.ofReal α :=
  (measure_mono (Set.ofPred_subset_ofPred.mpr fun _ hω => hω.1)).trans h

end TwoMaps

/-! ### Average power -/

section Power

variable {G X : Type*} [Group G] [MeasurableSpace G] [MeasurableMul₂ G] [MeasurableInv G]
  [MeasurableSpace X] [MulAction G X] [MeasurableSMul₂ G X]

/-- **Proposition 5.** Averaged over all rotated versions of the law of `y`, the probability of
rejection is at most `α`. High power against one law is paid for against its rotations. -/
theorem average_power_le (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ]
    [μ.IsMulLeftInvariant] [μ.IsMulRightInvariant] [IsProbabilityMeasure ν] (M : ℕ)
    {T : X → ℝ} (hT : Measurable T) {α : ℝ} (hα : 0 ≤ α) :
    ∫⁻ g, ((ν.map fun x => g • x).prod (Measure.pi fun _ : Fin M => μ))
      {ω | pval (fun i => T (collect ω.1 ω.2 i)) 0 ≤ α} ∂μ ≤ ENNReal.ofReal α := by
  set P := Measure.pi fun _ : Fin M => μ
  set A : Set (X × (Fin M → G)) := {ω | pval (fun i => T (collect ω.1 ω.2 i)) 0 ≤ α}
  have hA : MeasurableSet A := by
    simp only [A, pval_le_iff _ _ hα]
    exact measurableSet_le (measurable_rank
      (fun i => hT.comp ((measurable_pi_apply i).comp measurable_collect)) 0) measurable_const
  have hs : Measurable fun p : G × X => p.1 • p.2 := measurable_fst.smul measurable_snd
  have : IsProbabilityMeasure (rotated μ ν) :=
    ⟨by rw [rotated, map_apply hs MeasurableSet.univ]; simp⟩
  have key : ((rotated μ ν).prod P) A
      = ∫⁻ g, ((ν.map fun x => g • x).prod P) A ∂μ := by
    have h1 : MeasurePreserving (fun p : G × X => p.1 • p.2) (μ.prod ν) (rotated μ ν) := ⟨hs, rfl⟩
    have h2 := h1.prod (MeasurePreserving.id P)
    have h3 := h2.comp ((measurePreserving_prodAssoc μ ν P).symm MeasurableEquiv.prodAssoc)
    rw [← h3.map_eq, map_apply h3.measurable hA, prod_apply (h3.measurable hA)]
    refine lintegral_congr fun g => ?_
    have h4 : MeasurePreserving (fun x : X => g • x) ν (ν.map fun x => g • x) :=
      ⟨measurable_const_smul g, rfl⟩
    have : SFinite (ν.map fun x => g • x) := inferInstance
    have h5 := h4.prod (MeasurePreserving.id P)
    rw [← h5.map_eq, map_apply h5.measurable hA]
    rfl
  rw [← key]
  exact exact_of_homogeneous μ (rotated μ ν) (homogeneous_rotated μ ν) M hT hα

end Power

/-! ### Replicates -/

section Replicates

variable {ι X Y : Type*} [Fintype ι] [MeasurableSpace X] [MeasurableSpace Y]

lemma exchangeable_pi (ν : Measure X) [IsProbabilityMeasure ν] :
    Exchangeable (Measure.pi fun _ : ι => ν) := by
  intro σ
  have h := measurePreserving_piCongrLeft (fun _ : ι => ν) σ.symm
  convert h.map_eq using 2
  funext r i
  simp [MeasurableEquiv.piCongrLeft, Equiv.piCongrLeft, Equiv.piCongrLeft']

/-- **Theorem 9, part 3.** With independent copies `z j` of the second map, ranking `T(y, z i)`
among the `T(y, z j)` is exact for any statistic and any heterogeneity of either map. -/
theorem replicates_exact [Nonempty ι] (κ : Measure Y) (ν : Measure X) [IsProbabilityMeasure κ]
    [IsProbabilityMeasure ν] {T : Y → X → ℝ} (hT : Measurable (Function.uncurry T)) (i : ι)
    {α : ℝ} (hα : 0 ≤ α) :
    (κ.prod (Measure.pi fun _ : ι => ν)) {ω | pval (fun j => T ω.1 (ω.2 j)) i ≤ α}
      ≤ ENNReal.ofReal α := by
  refine prod_le_of_fiber' _ _ ?_ fun y => ?_
  · simp only [pval_le_iff _ _ hα]
    refine measurableSet_le (measurable_rank (fun j => ?_) i) measurable_const
    exact hT.comp (measurable_fst.prodMk ((measurable_pi_apply j).comp measurable_snd))
  · exact exact_of_exchangeable (exchangeable_pi ν) (f := fun s j => T y (s j))
      (fun j => (hT.comp (measurable_const.prodMk measurable_id)).comp (measurable_pi_apply j))
      (fun _ _ => rfl) i hα

end Replicates

end Eigenstrapping
