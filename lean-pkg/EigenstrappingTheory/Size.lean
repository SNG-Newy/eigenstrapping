import EigenstrappingTheory.Corollaries

/-!
# Exact size

Theorem 1 and Corollary 1 bound the false positive rate by `α`. Here it equals `α`, when
`α (M + 1)` is an integer and ties have probability zero.

* `size_of_exchangeable` : any rank test on an exchangeable collection.
* `size_of_homogeneous` : Theorem 1.
* `either_map_size` : Corollary 1.
-/

open MeasureTheory Measure ProbabilityTheory Finset
open scoped ENNReal

namespace Eigenstrapping

section Rank

variable {ι : Type*} [Fintype ι]

lemma rank_injective {f : ι → ℝ} (hf : Function.Injective f) : Function.Injective (rank f) := by
  classical
  have hlt : ∀ i j, f i < f j → rank f j < rank f i := fun i j h => by
    unfold rank
    refine card_lt_card ⟨fun a ha => ?_, fun hsub => ?_⟩
    · simp only [mem_filter, mem_univ, true_and] at ha ⊢
      exact h.le.trans ha
    · have := hsub (mem_filter.mpr ⟨mem_univ i, le_rfl⟩)
      exact absurd (mem_filter.mp this).2 (not_le.mpr h)
  intro i j h
  by_contra hne
  rcases lt_or_gt_of_ne (hf.ne hne) with h1 | h1
  · exact absurd h (hlt i j h1).ne'
  · exact absurd h (hlt j i h1).ne

lemma card_rank_eq {f : ι → ℝ} (hf : Function.Injective f) {k : ℕ} (hk : k ≤ Fintype.card ι)
    [DecidablePred fun j => rank f j ≤ k] : (univ.filter fun j => rank f j ≤ k).card = k := by
  classical
  have h1 : univ.image (rank f) ⊆ Icc 1 (Fintype.card ι) := fun m hm => by
    obtain ⟨j, -, rfl⟩ := mem_image.mp hm
    refine mem_Icc.mpr ⟨card_pos.mpr ⟨j, by simp⟩, ?_⟩
    exact card_le_univ _
  have h2 : univ.image (rank f) = Icc 1 (Fintype.card ι) := by
    refine eq_of_subset_of_card_le h1 ?_
    rw [card_image_of_injective _ (rank_injective hf), Nat.card_Icc, card_univ]; omega
  have h3 : (univ.filter fun j => rank f j ≤ k).image (rank f) = Icc 1 k := by
    ext m
    simp only [mem_image, mem_filter, mem_univ, true_and, mem_Icc]
    constructor
    · rintro ⟨j, hj, rfl⟩
      exact ⟨(mem_Icc.mp (h1 (mem_image_of_mem _ (mem_univ j)))).1, hj⟩
    · rintro ⟨h4, h5⟩
      have : m ∈ univ.image (rank f) := h2 ▸ mem_Icc.mpr ⟨h4, h5.trans hk⟩
      obtain ⟨j, -, rfl⟩ := mem_image.mp this
      exact ⟨j, h5, rfl⟩
  rw [← card_image_of_injective _ (rank_injective hf), h3, Nat.card_Icc]; omega

end Rank

section Exact

variable {ι X : Type*} [Fintype ι] [MeasurableSpace X]

/-- Without ties, the rank of any one map is uniform. -/
lemma rank_prob_eq {S : Measure (ι → X)} [IsProbabilityMeasure S] (hS : Exchangeable S)
    {f : (ι → X) → ι → ℝ} (hf : ∀ i, Measurable fun s => f s i) (he : Equivariant f)
    (ht : ∀ᵐ s ∂S, Function.Injective (f s)) (j : ι) {k : ℕ} (hk : k ≤ Fintype.card ι) :
    Fintype.card ι * S {s | rank (f s) j ≤ k} = k := by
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
    _ = ∫⁻ _, (k : ℝ≥0∞) ∂S := by
        refine lintegral_congr_ae (ht.mono fun s hs => ?_)
        have : (∑ i, Set.indicator {s | rank (f s) i ≤ k} (1 : (ι → X) → ℝ≥0∞) s)
            = ((univ.filter fun i => rank (f s) i ≤ k).card : ℝ≥0∞) := by
          rw [card_filter]
          push_cast
          exact sum_congr rfl fun i _ => by simp [Set.indicator_apply]
        change (∑ i, Set.indicator {s | rank (f s) i ≤ k} (1 : (ι → X) → ℝ≥0∞) s) = _
        rw [this, card_rank_eq hs hk]
    _ = k := by simp

/-- Without ties, a rank test on an exchangeable collection has size exactly `α` when `α` times
the number of maps is an integer. -/
theorem size_of_exchangeable [Nonempty ι] {S : Measure (ι → X)} [IsProbabilityMeasure S]
    (hS : Exchangeable S) {f : (ι → X) → ι → ℝ} (hf : ∀ i, Measurable fun s => f s i)
    (he : Equivariant f) (ht : ∀ᵐ s ∂S, Function.Injective (f s)) (j : ι) {α : ℝ} {k : ℕ}
    (hα : α * Fintype.card ι = k) (hk : k ≤ Fintype.card ι) :
    S {s | pval (f s) j ≤ α} = ENNReal.ofReal α := by
  have hc : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hα0 : 0 ≤ α := by
    have : α = k / Fintype.card ι := by rw [← hα]; field_simp
    rw [this]; positivity
  have h := rank_prob_eq hS hf he ht j hk
  simp only [pval_le_iff _ _ hα0, hα, Nat.floor_natCast]
  refine (ENNReal.mul_right_inj (a := (Fintype.card ι : ℝ≥0∞)) (by simp) (by simp)).mp ?_
  rw [h, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul hc.le, mul_comm,
    hα]

end Exact

section Surrogates

variable {G X Z : Type*} [Group G] [MeasurableSpace G] [MeasurableSpace X] [MeasurableSpace Z]
  [MulAction G X] [MulAction G Z] [MeasurableSMul₂ G X] [MeasurableSMul₂ G Z] [MeasurableMul₂ G]
  [MeasurableInv G]

omit [Group G] [MeasurableMul₂ G] [MeasurableInv G] in
/-- Two independent draws of a variable without atoms are different. -/
lemma tie_null {ι : Type*} [Fintype ι] (μ : Measure G) [IsProbabilityMeasure μ] {φ : G → ℝ}
    (hφ : Measurable φ) (h : ∀ c, μ {g | φ g = c} = 0) {i j : ι} (hij : i ≠ j) :
    (Measure.pi fun _ : ι => μ) {r | φ (r i) = φ (r j)} = 0 := by
  have hind := (iIndepFun_pi (μ := fun _ : ι => μ) (X := fun _ : ι => (id : G → G))
    fun _ => aemeasurable_id).indepFun hij
  have hmap := (indepFun_iff_map_prod_eq_prod_map_map (measurable_pi_apply i).aemeasurable
    (measurable_pi_apply j).aemeasurable).mp hind
  have e : ∀ l : ι, (Measure.pi fun _ : ι => μ).map (fun r => r l) = μ := fun l =>
    (measurePreserving_eval (fun _ : ι => μ) l).map_eq
  rw [e, e] at hmap
  have hs : MeasurableSet {p : G × G | φ p.1 = φ p.2} :=
    measurableSet_eq_fun (hφ.comp measurable_fst) (hφ.comp measurable_snd)
  have h1 : (μ.prod μ) {p : G × G | φ p.1 = φ p.2} = 0 := by
    rw [Measure.measure_prod_null hs]
    refine Filter.Eventually.of_forall fun a => ?_
    have : Prod.mk a ⁻¹' {p : G × G | φ p.1 = φ p.2} = {g | φ g = φ a} := by
      ext g; exact eq_comm
    change μ (Prod.mk a ⁻¹' {p : G × G | φ p.1 = φ p.2}) = 0
    rw [this]; exact h _
  rw [← hmap, map_apply ((measurable_pi_apply i).prodMk (measurable_pi_apply j)) hs] at h1
  exact h1

omit [MeasurableSpace Z] [MulAction G Z] [MeasurableSMul₂ G Z] in
/-- **Theorem 1 with equality.** -/
theorem size_of_homogeneous (μ : Measure G) (ν : Measure X) [IsProbabilityMeasure μ]
    [μ.IsMulRightInvariant] [IsProbabilityMeasure ν] (hν : Homogeneous G ν) (M : ℕ) {T : X → ℝ}
    (hT : Measurable T) (hna : ∀ᵐ x ∂ν, ∀ c, μ {g | T (g • x) = c} = 0) {α : ℝ} {k : ℕ}
    (hα : α * (M + 1) = k) (hk : k ≤ M + 1) :
    (ν.prod (Measure.pi fun _ : Fin M => μ))
      {ω | pval (fun i => T (collect ω.1 ω.2 i)) 0 ≤ α} = ENNReal.ofReal α := by
  have hf : ∀ i, Measurable fun s : Fin (M + 1) → X => T (s i) := fun i =>
    hT.comp (measurable_pi_apply i)
  have ht : ∀ᵐ s ∂joint μ ν M, Function.Injective fun i => T (s i) := by
    have key : ∀ i j : Fin (M + 1), i ≠ j → ∀ᵐ s ∂joint μ ν M, T (s i) ≠ T (s j) := by
      intro i j hij
      have hs : MeasurableSet {s : Fin (M + 1) → X | T (s i) ≠ T (s j)} :=
        (measurableSet_eq_fun (hf i) (hf j)).compl
      rw [joint_eq_allRotated μ ν hν M, allRotated,
        ae_map_iff measurable_allRotated.aemeasurable hs]
      have hs' : MeasurableSet {p : (Fin (M + 1) → G) × X | T (p.1 i • p.2) = T (p.1 j • p.2)} :=
        measurableSet_eq_fun ((hf i).comp measurable_allRotated) ((hf j).comp measurable_allRotated)
      have h0 : ((Measure.pi fun _ : Fin (M + 1) => μ).prod ν)
          {p | T (p.1 i • p.2) = T (p.1 j • p.2)} = 0 := by
        rw [Measure.prod_apply_symm hs', lintegral_eq_zero_iff (measurable_measure_prodMk_right hs')]
        filter_upwards [hna] with x hx
        exact tie_null μ (φ := fun g => T (g • x)) (hT.comp (measurable_smul_const x)) hx hij
      rw [ae_iff]
      simpa using h0
    have hall : ∀ᵐ s ∂joint μ ν M, ∀ i j : Fin (M + 1), i ≠ j → T (s i) ≠ T (s j) := by
      rw [ae_all_iff]; intro i
      rw [ae_all_iff]; intro j
      by_cases hij : i = j
      · exact Filter.Eventually.of_forall fun _ h => absurd hij h
      · exact (key i j hij).mono fun _ h _ => h
    exact hall.mono fun s hs i j h => by
      by_contra hij
      exact hs i j hij h
  have hc : (Fintype.card (Fin (M + 1)) : ℝ) = M + 1 := by simp
  have h := size_of_exchangeable (exchangeable_of_homogeneous μ ν hν M)
    (f := fun s i => T (s i)) hf (equivariant_apply T) ht 0 (α := α) (k := k)
    (by rw [hc]; exact hα) (by simpa using hk)
  have hα0 : 0 ≤ α := by
    have h1 : α = k / (M + 1) := by rw [← hα]; field_simp
    rw [h1]; positivity
  have hm : MeasurableSet {s : Fin (M + 1) → X | pval (fun i => T (s i)) 0 ≤ α} := by
    simp only [pval_le_iff _ _ hα0]
    exact measurableSet_le (measurable_rank hf 0) measurable_const
  rw [joint, map_apply measurable_collect hm] at h
  exact h

lemma prod_eq_of_fiber {A B : Type*} [MeasurableSpace A] [MeasurableSpace B] (μ : Measure A)
    (ν : Measure B) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] {s : Set (A × B)}
    (hs : MeasurableSet s) {c : ℝ≥0∞} (h : ∀ᵐ b ∂ν, μ ((fun a => (a, b)) ⁻¹' s) = c) :
    (μ.prod ν) s = c := by
  rw [Measure.prod_apply_symm hs, lintegral_congr_ae h]; simp

lemma prod_eq_of_fiber' {A B : Type*} [MeasurableSpace A] [MeasurableSpace B] (μ : Measure A)
    (ν : Measure B) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] {s : Set (A × B)}
    (hs : MeasurableSet s) {c : ℝ≥0∞} (h : ∀ᵐ a ∂μ, ν (Prod.mk a ⁻¹' s) = c) :
    (μ.prod ν) s = c := by
  rw [Measure.prod_apply hs, lintegral_congr_ae h]; simp

omit [MeasurableMul₂ G] [MeasurableInv G] [MulAction G Z] [MeasurableSMul₂ G Z] in
lemma measurableSet_pval_pair {M : ℕ} {T : X → Z → ℝ} (hT : Measurable (Function.uncurry T))
    {α : ℝ} (hα : 0 ≤ α) : MeasurableSet {ω : (X × (Fin M → G)) × Z |
      pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2) 0 ≤ α} := by
  simp only [pval_le_iff _ _ hα]
  refine measurableSet_le (measurable_rank (fun i => ?_) 0) measurable_const
  exact hT.comp (((measurable_pi_apply i).comp (measurable_collect.comp measurable_fst)).prodMk
    measurable_snd)

/-- **Corollary 1 with equality.** If either map is homogeneous and the rotated statistic has no
atoms, the test has size exactly `α`. -/
theorem either_map_size (μ : Measure G) (κ : Measure X) (ν : Measure Z) [IsProbabilityMeasure μ]
    [μ.IsMulRightInvariant] [μ.IsInvInvariant] [IsProbabilityMeasure κ] [IsProbabilityMeasure ν]
    (h : Homogeneous G κ ∨ Homogeneous G ν) (M : ℕ) {T : X → Z → ℝ}
    (hT : Measurable (Function.uncurry T))
    (hswap : ∀ (g : G) (y : X) (z : Z), T (g • y) z = T y (g⁻¹ • z))
    (hna : ∀ᵐ p ∂κ.prod ν, ∀ c, μ {g | T (g • p.1) p.2 = c} = 0) {α : ℝ} {k : ℕ}
    (hα : α * (M + 1) = k) (hk : k ≤ M + 1) :
    ((κ.prod (Measure.pi fun _ : Fin M => μ)).prod ν)
      {ω | pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2) 0 ≤ α} = ENNReal.ofReal α := by
  set P := Measure.pi fun _ : Fin M => μ
  have hα0 : 0 ≤ α := by
    have h1 : α = k / (M + 1) := by rw [← hα]; field_simp
    rw [h1]; positivity
  have hz : ∀ y : X, Measurable fun z : Z => T y z := fun y =>
    hT.comp (measurable_const.prodMk measurable_id)
  have hA := measurableSet_pval_pair (G := G) (M := M) hT hα0
  rcases h with h | h
  · refine prod_eq_of_fiber _ _ hA ?_
    have h1 : ∀ᵐ p ∂ν.prod κ, ∀ c, μ {g | T (g • p.2) p.1 = c} = 0 := by
      have := (measurePreserving_swap (μ := ν) (ν := κ)).quasiMeasurePreserving.ae hna
      exact this
    filter_upwards [ae_ae_of_ae_prod h1] with z hz'
    exact size_of_homogeneous μ κ h M (T := fun x => T x z)
      (hT.comp (measurable_id.prodMk measurable_const)) hz' hα hk
  · have a := measurePreserving_prodAssoc κ P ν
    have b := (MeasurePreserving.id κ).prod (measurePreserving_swap (μ := P) (ν := ν))
    have c := (MeasurePreserving.id κ).prod ((MeasurePreserving.id ν).prod
      (measurePreserving_pi (fun _ : Fin M => μ) (fun _ : Fin M => μ)
        fun _ => measurePreserving_inv μ))
    have e := c.comp (b.comp a)
    let B : Set (X × (Z × (Fin M → G))) :=
      {ω | pval (fun i => T ω.1 (collect ω.2.1 ω.2.2 i)) 0 ≤ α}
    have hB : MeasurableSet B := by
      simp only [B, pval_le_iff _ _ hα0]
      refine measurableSet_le (measurable_rank (fun i => ?_) 0) measurable_const
      exact hT.comp (measurable_fst.prodMk
        ((measurable_pi_apply i).comp (measurable_collect.comp measurable_snd)))
    have hle : (κ.prod (ν.prod P)) B = ENNReal.ofReal α := by
      refine prod_eq_of_fiber' _ _ hB ?_
      filter_upwards [ae_ae_of_ae_prod hna] with y hy
      refine size_of_homogeneous μ ν h M (hz y) ?_ hα hk
      filter_upwards [hy] with z hz' c
      have h2 : {g : G | T y (g • z) = c} = Inv.inv ⁻¹' {g : G | T (g • y) z = c} := by
        ext g; simp [hswap]
      have hm : MeasurableSet {g : G | T (g • y) z = c} :=
        measurableSet_eq_fun (hT.comp ((measurable_smul_const y).prodMk measurable_const))
          measurable_const
      rw [h2, (measurePreserving_inv μ).measure_preimage hm.nullMeasurableSet]
      exact hz' c
    rw [← e.map_eq, map_apply e.measurable hB] at hle
    convert hle using 2
    ext ω
    have hs : (fun i => T (collect ω.1.1 ω.1.2 i) ω.2)
        = fun i => T ω.1.1 (collect ω.2 (fun m => (ω.1.2 m)⁻¹) i) := by
      funext i
      refine Fin.cases ?_ (fun m => ?_) i
      · simp [collect]
      · simp [collect, hswap]
    change pval _ 0 ≤ α ↔ _
    rw [hs]
    rfl

end Surrogates

end Eigenstrapping
