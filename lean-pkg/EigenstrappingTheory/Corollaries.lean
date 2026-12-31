import EigenstrappingTheory.Variance

/-!
# Consequences of Theorem 1, and the truncation ratio

* `same_null`, `either_map_exact` : Corollary 1. Rotating either map gives the same null, so the
  test is exact if either map is homogeneous.
* `power_ratio_ge` : the lower bound in Proposition 1.
* `metric_modes_exact`, `metric_modes_gap` : Corollary 3, with equal eigenvalues within groups and
  with a spread.
* `null_variance_corr` : Theorem 2 for the correlation at `s = 0`.
* `truncation_ratio`, `one_le_truncation_ratio`, `one_le_truncation_ratio_of_antitone` : Theorem 5
  in full. `truncation_covers` is equation (2).
* `max_exact_family` : Theorem 11 for any number of models.
* `remap_perm`, `remap_mono`, `remap_moments`, `remap_exact` : Proposition 3. A surrogate remapped
  to the histogram of `y` has the sample mean and variance of `y`, and remapping every map to a
  fixed histogram keeps the test exact.
-/

open MeasureTheory Measure Matrix Finset
open scoped ENNReal

namespace Eigenstrapping

/-! ### Corollary 1 -/

section Inverse

variable (K : Type*) [Group K] [TopologicalSpace K] [IsTopologicalGroup K] [CompactSpace K]
  [MeasurableSpace K] [BorelSpace K]

/-- The inverse of a uniform rotation is a uniform rotation. -/
instance : IsInvInvariant (haarProb K) := by
  refine ⟨?_⟩
  have hm : Measurable fun x : K => x⁻¹ := continuous_inv.measurable
  have hl : ∀ g : K, ((haarProb K).inv).map (g * ·) = (haarProb K).inv := by
    intro g
    unfold Measure.inv
    rw [map_map (measurable_const_mul g) hm]
    have h : (fun x : K => g * x) ∘ Inv.inv = Inv.inv ∘ fun x => x * g⁻¹ := by
      funext x; simp
    rw [h, ← map_map hm (measurable_mul_const g⁻¹), map_mul_right_eq_self]
  have : IsMulLeftInvariant (haarProb K).inv := ⟨hl⟩
  have hp : IsProbabilityMeasure (haarProb K).inv := by
    unfold Measure.inv
    exact ⟨by rw [map_apply hm MeasurableSet.univ]; simp⟩
  have : IsHaarMeasure (haarProb K).inv :=
    isHaarMeasure_of_isCompact_nonempty_interior _ Set.univ isCompact_univ
      (by simp) (by simp) (by simp)
  exact isHaarMeasure_eq_of_isProbabilityMeasure _ _

end Inverse

section EitherMap

variable {G X Z : Type*} [Group G] [MeasurableSpace G] [MeasurableMul₂ G] [MeasurableInv G]
  [MeasurableSpace X] [MulAction G X] [MeasurableSMul₂ G X]
  [MeasurableSpace Z] [MulAction G Z] [MeasurableSMul₂ G Z]

omit [MeasurableMul₂ G] [MeasurableSMul₂ G X] in
/-- **Corollary 1, first part.** If rotating `y` changes the statistic exactly as the inverse
rotation of `z` does, then rotating `y` and rotating `z` give the same null distribution. -/
theorem same_null (μ : Measure G) [μ.IsInvInvariant] {T : X → Z → ℝ}
    (hT : Measurable (Function.uncurry T))
    (hswap : ∀ (g : G) (y : X) (z : Z), T (g • y) z = T y (g⁻¹ • z)) (y : X) (z : Z) :
    μ.map (fun g : G => T (g • y) z) = μ.map fun g : G => T y (g • z) := by
  have hm : Measurable fun g : G => T y (g • z) :=
    hT.comp (measurable_const.prodMk (measurable_smul_const z))
  have h : (fun g : G => T (g • y) z) = (fun g : G => T y (g • z)) ∘ Inv.inv := by
    funext g; exact hswap g y z
  rw [h, ← map_map hm measurable_inv, map_inv_eq_self]

/-- **Corollary 1.** With such a statistic, rotating `y` gives an exact test when `z` is
homogeneous, whatever the law of `y`. -/
theorem either_map_exact (μ : Measure G) (κ : Measure X) (ν : Measure Z) [IsProbabilityMeasure μ]
    [μ.IsMulRightInvariant] [μ.IsInvInvariant] [IsProbabilityMeasure κ] [IsProbabilityMeasure ν]
    (h : Homogeneous G κ ∨ Homogeneous G ν) (M : ℕ) {T : X → Z → ℝ}
    (hT : Measurable (Function.uncurry T))
    (hswap : ∀ (g : G) (y : X) (z : Z), T (g • y) z = T y (g⁻¹ • z)) {α : ℝ} (hα : 0 ≤ α) :
    ((κ.prod (Measure.pi fun _ : Fin M => μ)).prod ν)
      {ω | pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2) 0 ≤ α} ≤ ENNReal.ofReal α := by
  set P := Measure.pi fun _ : Fin M => μ
  have hz : ∀ y : X, Measurable fun z : Z => T y z := fun y =>
    hT.comp (measurable_const.prodMk measurable_id)
  have hA : MeasurableSet {ω : (X × (Fin M → G)) × Z |
      pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2) 0 ≤ α} := by
    simp only [pval_le_iff _ _ hα]
    refine measurableSet_le (measurable_rank (fun i => ?_) 0) measurable_const
    exact hT.comp (((measurable_pi_apply i).comp (measurable_collect.comp measurable_fst)).prodMk
      measurable_snd)
  rcases h with h | h
  · refine prod_le_of_fiber _ _ hA fun z => ?_
    exact exact_of_homogeneous μ κ h M (T := fun x => T x z)
      (hT.comp (measurable_id.prodMk measurable_const)) hα
  · have a := measurePreserving_prodAssoc κ P ν
    have b := (MeasurePreserving.id κ).prod (measurePreserving_swap (μ := P) (ν := ν))
    have c := (MeasurePreserving.id κ).prod ((MeasurePreserving.id ν).prod
      (measurePreserving_pi (fun _ : Fin M => μ) (fun _ : Fin M => μ)
        fun _ => measurePreserving_inv μ))
    have e := c.comp (b.comp a)
    let B : Set (X × (Z × (Fin M → G))) :=
      {ω | pval (fun i => T ω.1 (collect ω.2.1 ω.2.2 i)) 0 ≤ α}
    have hB : MeasurableSet B := by
      simp only [B, pval_le_iff _ _ hα]
      refine measurableSet_le (measurable_rank (fun i => ?_) 0) measurable_const
      exact hT.comp (measurable_fst.prodMk
        ((measurable_pi_apply i).comp (measurable_collect.comp measurable_snd)))
    have hle : (κ.prod (ν.prod P)) B ≤ ENNReal.ofReal α :=
      prod_le_of_fiber' _ _ hB fun y => exact_of_homogeneous μ ν h M (hz y) hα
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

end EitherMap

section EitherMapEigenstrapping

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

instance (m : ℕ) : MeasurableInv (groupRot m) := ⟨continuous_inv.measurable⟩

instance : IsInvInvariant (rotLaw n) := by unfold rotLaw; infer_instance

/-- Weights equal to one, the exponent `s = 0`. -/
def ones (n : κ → ℕ) : (j : κ) → Fin (n j) → ℝ := fun _ _ => 1

/-- Coefficients with weights equal to one. -/
abbrev Plain (n : κ → ℕ) := Coef (ones n)

instance : PosWeights (ones n) := ⟨fun _ _ => one_pos⟩

omit [Fintype κ] in
lemma smul_plain (R : Rotations n) (β : Plain n) : R • β = rot R β := by
  funext j i
  change resample R β j i = _
  simp [resample, rot, ones]

/-- The correlation of two maps, from their coefficients. -/
noncomputable def corr (β γ : Vec n) : ℝ := ip β γ / √(ip β β * ip γ γ)

lemma ip_rot_rot (R : Rotations n) (β γ : Vec n) : ip (rot R β) (rot R γ) = ip β γ :=
  sum_congr rfl fun j _ => orth_dotProduct (R j).1 _ _

lemma ip_rot_left (R : Rotations n) (β γ : Vec n) : ip (rot R β) γ = ip β (rot R⁻¹ γ) :=
  sum_congr rfl fun j _ => inner_rotate_left (R j).1 _ _

lemma corr_rot_left (R : Rotations n) (β γ : Vec n) : corr (rot R β) γ = corr β (rot R⁻¹ γ) := by
  rw [corr, corr, ip_rot_left, ip_rot_rot, ip_rot_rot]

lemma measurable_ip : Measurable fun p : Vec n × Vec n => ip p.1 p.2 := by
  have h : Measurable fun p : Vec n × Vec n => ∑ j, ∑ i, p.1 j i * p.2 j i := by
    refine Finset.measurable_fun_sum _ fun j _ => Finset.measurable_fun_sum _ fun i _ => ?_
    have h1 : Measurable fun v : Vec n => v j i :=
      (measurable_pi_apply i).comp (measurable_pi_apply j)
    exact (h1.comp measurable_fst).mul (h1.comp measurable_snd)
  exact h

lemma measurable_ip_fst : Measurable fun p : Vec n × Vec n => ip p.1 p.1 :=
  measurable_ip.comp (measurable_fst.prodMk measurable_fst)

lemma measurable_ip_snd : Measurable fun p : Vec n × Vec n => ip p.2 p.2 :=
  measurable_ip.comp (measurable_snd.prodMk measurable_snd)

lemma measurable_norms :
    Measurable fun p : Vec n × Vec n => √(ip p.1 p.1 * ip p.2 p.2) :=
  (measurable_ip_fst.mul measurable_ip_snd).sqrt

lemma measurable_corr_pair : Measurable fun p : Vec n × Vec n => corr p.1 p.2 := by
  unfold corr
  exact Measurable.div measurable_ip measurable_norms

/-- The correlation of two maps, as a statistic of coefficients with weights equal to one. -/
noncomputable def corrStat (β γ : Plain n) : ℝ := corr (n := n) β γ

lemma measurable_corrStat : Measurable (Function.uncurry (corrStat (n := n))) :=
  measurable_corr_pair

lemma corr_smul (R : Rotations n) (β γ : Plain n) :
    corrStat (R • β) γ = corrStat β (R⁻¹ • γ) := by
  rw [smul_plain, smul_plain]; exact corr_rot_left R β γ

/-- **Corollary 1 for the correlation, first part.** At `s = 0`, rotating `y` and rotating `z` give
the same null distribution of `r`, for any two maps. -/
theorem corr_same_null (β γ : Plain n) :
    (rotLaw n).map (fun R : Rotations n => corrStat (R • β) γ)
      = (rotLaw n).map fun R : Rotations n => corrStat β (R • γ) :=
  same_null (G := Rotations n) (X := Plain n) (Z := Plain n) (rotLaw n)
    (T := corrStat) measurable_corrStat corr_smul β γ

/-- **Corollary 1 for the correlation.** At `s = 0`, the test based on `r` is exact if either map is
homogeneous, whichever is rotated. -/
theorem corr_either_map_exact (P Q : Measure (Plain n)) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (h : Homogeneous (Rotations n) P ∨ Homogeneous (Rotations n) Q)
    (M : ℕ) {α : ℝ} (hα : 0 ≤ α) :
    ((P.prod (Measure.pi fun _ : Fin M => rotLaw n)).prod Q)
      {ω | pval (fun i => corrStat (collect ω.1.1 ω.1.2 i) ω.2) 0 ≤ α} ≤ ENNReal.ofReal α :=
  either_map_exact (G := Rotations n) (X := Plain n) (Z := Plain n) (rotLaw n) P Q h M
    (T := corrStat) measurable_corrStat corr_smul hα

end EitherMapEigenstrapping

/-! ### Proposition 1, lower bound -/

section Power

variable {κ : Type*} {n : κ → ℕ} {d : (j : κ) → Fin (n j) → ℝ} [PosWeights d]

/-- **Proposition 1, lower bound.** The power in a group falls by at most the ratio of the smallest
to the largest eigenvalue in that group. -/
theorem power_ratio_ge (R : Rotations n) (β : Coef d) (j : κ) {lo hi : ℝ} (hlo : 0 < lo)
    (hhi : 0 < hi) (h : ∀ i, lo ≤ (d j i) ^ 2 ∧ (d j i) ^ 2 ≤ hi) :
    lo / hi * ∑ i, (β j i) ^ 2 ≤ ∑ i, (resample R β j i) ^ 2 := by
  have h1 := power_ratio_le R⁻¹ (resample R β) j hlo h
  have h2 : resample R⁻¹ (resample R β) = β := inv_smul_smul R β
  rw [h2] at h1
  rw [div_mul_eq_mul_div, div_le_iff₀ hhi]
  rw [div_mul_eq_mul_div, le_div_iff₀ hlo] at h1
  linarith

end Power

/-! ### Corollary 3 -/

section Metric

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

/-- The law of a Gaussian map whose coefficients are independent `N(0, v j i)`. -/
noncomputable def diagGaussian (d v : (j : κ) → Fin (n j) → ℝ) : Measure (Coef d) :=
  (white n).map fun x j i => √(v j i) * x j i

/-- **Corollary 3.** Let the covariance of a Gaussian map be `f(-Δ_G)`, so that its coefficients
in the modes of `Δ_G` are independent with variances `f(μ)`. If the eigenvalues are equal within
each group, the test with weights `d = μ^(1/2)` is exact. -/
theorem metric_modes_exact (μ : (j : κ) → Fin (n j) → ℝ) (f : ℝ → ℝ)
    [PosWeights fun j i => √(μ j i)] (heq : ∀ j i i', μ j i = μ j i') (M : ℕ)
    {T : (Coef fun j i => √(μ j i)) → ℝ} (hT : Measurable T) {α : ℝ} (hα : 0 ≤ α) :
    ((diagGaussian (fun j i => √(μ j i)) fun j i => f (μ j i)).prod
        (Measure.pi fun _ : Fin M => rotLaw n))
      {ω | pval (fun i => T (collect ω.1 ω.2 i)) 0 ≤ α} ≤ ENNReal.ofReal α := by
  classical
  let c : κ → ℝ := fun j => if h : 0 < n j then √(μ j ⟨0, h⟩) * √(f (μ j ⟨0, h⟩)) else 0
  have e : diagGaussian (fun j i => √(μ j i)) (fun j i => f (μ j i))
      = gaussianMap (fun j i => √(μ j i)) c := by
    unfold diagGaussian gaussianMap
    congr 1
    funext x j i
    have hj : 0 < n j := i.pos
    have hd : √(μ j i) ≠ 0 := (PosWeights.pos (d := fun j i => √(μ j i)) j i).ne'
    simp only [ofWhite, c, hj, dite_true]
    rw [heq j ⟨0, hj⟩ i]
    field_simp
  rw [e]
  exact eigenstrapping_exact _ (gaussian_homogeneous _) M hT hα

variable [DecidableEq κ]

/-- The heterogeneous part of a diagonal covariance is small when its entries vary little within
groups. -/
lemma frob_perp_diagonal_le (a : Idx n → ℝ) {δ : ℝ}
    (h : ∀ j (i k : Fin (n j)), |a ⟨j, i⟩ - a ⟨j, k⟩| ≤ δ * a ⟨j, k⟩) :
    frob (Matrix.diagonal a - homPart (Matrix.diagonal a))
        (Matrix.diagonal a - homPart (Matrix.diagonal a))
      ≤ δ ^ 2 * frob (homPart (Matrix.diagonal a)) (homPart (Matrix.diagonal a)) := by
  set m : Idx n → ℝ := fun x => groupTrace (Matrix.diagonal a) x.1 / n x.1
  have hh : homPart (Matrix.diagonal a) = Matrix.diagonal m := rfl
  have hs : ∀ b : Idx n → ℝ, frob (Matrix.diagonal b) (Matrix.diagonal b) = ∑ x, b x ^ 2 := by
    intro b
    rw [frob_diagonal]
    exact sum_congr rfl fun x _ => by simp [sq]
  rw [hh, Matrix.diagonal_sub, hs, hs, mul_sum]
  refine sum_le_sum fun x _ => ?_
  obtain ⟨j, i⟩ := x
  have hn : (0 : ℝ) < n j := by exact_mod_cast i.pos
  have hm : m ⟨j, i⟩ = (∑ k, a ⟨j, k⟩) / n j := by simp [m, groupTrace]
  have hb : |a ⟨j, i⟩ - m ⟨j, i⟩| ≤ δ * m ⟨j, i⟩ := by
    have e : a ⟨j, i⟩ - m ⟨j, i⟩ = (∑ k, (a ⟨j, i⟩ - a ⟨j, k⟩)) / n j := by
      rw [hm, sum_sub_distrib]
      simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp
    rw [e, abs_div, abs_of_pos hn, hm, ← mul_div_assoc, mul_sum]
    refine div_le_div_of_nonneg_right ?_ hn.le
    exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => h j i k)
  calc (a ⟨j, i⟩ - m ⟨j, i⟩) ^ 2 = |a ⟨j, i⟩ - m ⟨j, i⟩| ^ 2 := (sq_abs _).symm
    _ ≤ (δ * m ⟨j, i⟩) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hb 2
    _ = _ := by ring

/-- **Corollary 3, unequal eigenvalues.** If the scaled variances of the first map differ by at
most a fraction `δ` within groups, the error in the variance of the null is at most `δ` times the
size of the two covariances. -/
theorem metric_modes_gap {P Q : Measure (Vec n)} [SFinite P] [SFinite Q] (hP : FiniteSecond P)
    (hQ : FiniteSecond Q) (a : Idx n → ℝ) (ha : secondMoment P = Matrix.diagonal a) {δ : ℝ}
    (h : ∀ j (i k : Fin (n j)), |a ⟨j, i⟩ - a ⟨j, k⟩| ≤ δ * a ⟨j, k⟩) :
    (∫ p, ip p.1 p.2 ^ 2 ∂(P.prod Q)
        - ∫ p, ∫ R, ip (rot R p.1) p.2 ^ 2 ∂(rotLaw n) ∂(P.prod Q)) ^ 2
      ≤ δ ^ 2 * frob (homPart (secondMoment P)) (homPart (secondMoment P))
        * frob (secondMoment Q - homPart (secondMoment Q))
            (secondMoment Q - homPart (secondMoment Q)) := by
  refine (variance_gap_sq_le hP hQ).trans (mul_le_mul_of_nonneg_right ?_ ?_)
  · rw [ha]; exact frob_perp_diagonal_le a h
  · exact sum_nonneg fun x _ => sum_nonneg fun y _ => mul_self_nonneg _

end Metric

/-! ### Theorem 2 for the correlation, and Theorem 5 -/

section Truncated

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

lemma ip_self_nonneg (u : Vec n) : 0 ≤ ip u u :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => mul_self_nonneg _

/-- The share of a map's power in group `j`. -/
noncomputable def powerShare (u : Vec n) (j : κ) : ℝ := u j ⬝ᵥ u j / ip u u

/-- Variance of the surrogate correlation. Its mean is zero by `null_mean`. -/
noncomputable def nullVar (β γ : Vec n) : ℝ := ∫ R, corr (rot R β) γ ^ 2 ∂(rotLaw n)

/-- **Theorem 2 for `r`.** At `s = 0` the null of the correlation has variance
`∑ p_y p_z / n_Λ`, so that its reciprocal is the effective number of samples. -/
theorem null_variance_corr (β γ : Vec n) :
    nullVar β γ = ∑ j, powerShare β j * powerShare γ j / n j := by
  have h0 := mul_nonneg (ip_self_nonneg β) (ip_self_nonneg γ)
  have e : ∀ R, corr (rot R β) γ ^ 2 = ip (rot R β) γ ^ 2 / (ip β β * ip γ γ) := by
    intro R
    rw [corr, ip_rot_rot, div_pow, Real.sq_sqrt h0]
  simp only [nullVar, e]
  rw [integral_div, null_variance, sum_div]
  refine sum_congr rfl fun j _ => ?_
  simp only [powerShare]
  rw [div_mul_div_comm, div_div, div_div, mul_comm (n j : ℝ)]

variable [DecidableEq κ]

/-- A map with only the groups in `S` retained. -/
def keep (S : Finset κ) (β : Vec n) : Vec n := fun j => if j ∈ S then β j else 0

/-- `F`, the fraction of the power of `y` in the retained groups. -/
noncomputable def powerKept (S : Finset κ) (β : Vec n) : ℝ := ∑ j ∈ S, powerShare β j

/-- `κ`, the retained groups' fraction of the null variance. -/
noncomputable def varKept (S : Finset κ) (β γ : Vec n) : ℝ :=
  (∑ j ∈ S, powerShare β j * powerShare γ j / n j) / ∑ j, powerShare β j * powerShare γ j / n j

lemma ip_keep (S : Finset κ) (β : Vec n) : ip (keep S β) (keep S β) = ∑ j ∈ S, β j ⬝ᵥ β j := by
  unfold ip keep
  rw [← sum_filter_add_sum_filter_not univ (· ∈ S)]
  rw [sum_congr rfl (g := fun j => β j ⬝ᵥ β j) fun j hj => by simp [(mem_filter.mp hj).2],
    sum_eq_zero (s := univ.filter fun j => ¬ j ∈ S) fun j hj => by simp [(mem_filter.mp hj).2]]
  simp

/-- The variance of the null when the surrogates keep only the groups in `S`. -/
lemma nullVar_keep (S : Finset κ) (β γ : Vec n) (hβ : 0 < ip β β) :
    nullVar (keep S β) γ
      = (∑ j ∈ S, powerShare β j * powerShare γ j / n j) / powerKept S β := by
  have hk : powerKept S β = ip (keep S β) (keep S β) / ip β β := by
    rw [ip_keep, powerKept, sum_div]; rfl
  rw [null_variance_corr, hk, ← sum_filter_add_sum_filter_not univ (· ∈ S)]
  rw [sum_eq_zero (s := univ.filter fun j => ¬ j ∈ S) fun j hj => by
      simp [powerShare, keep, (mem_filter.mp hj).2], add_zero, sum_div]
  have hf : (univ.filter fun j => j ∈ S) = S := by ext; simp
  rw [hf]
  refine sum_congr rfl fun j hj => ?_
  have hj' : keep S β j = β j := by simp [keep, hj]
  simp only [powerShare, hj']
  rcases eq_or_ne (ip (keep S β) (keep S β)) 0 with h | h
  · simp [h]
  · field_simp

/-- **Theorem 5 (truncation), equality.** If the surrogates keep only some groups while the
observed `r` uses the full map, the ratio of the two null variances is `κ / F`. -/
theorem truncation_ratio (S : Finset κ) (β γ : Vec n) (hβ : 0 < ip β β) :
    nullVar (keep S β) γ / nullVar β γ = varKept S β γ / powerKept S β := by
  rw [nullVar_keep S β γ hβ, null_variance_corr, varKept, div_right_comm]

/-- **Theorem 5 (truncation), inequality.** The ratio is at least one when the retained groups have
the larger values of `p_z / n`. -/
theorem one_le_truncation_ratio (S : Finset κ) (β γ : Vec n) (hF : 0 < powerKept S β)
    (hV : 0 < nullVar β γ)
    (hq : ∀ i ∈ S, ∀ j ∉ S, powerShare γ j / n j ≤ powerShare γ i / n i) :
    1 ≤ varKept S β γ / powerKept S β := by
  have hb0 := ip_self_nonneg β
  have hb : ip β β ≠ 0 := by
    intro h
    simp [powerKept, powerShare, h] at hF
  have hβ : 0 < ip β β := lt_of_le_of_ne hb0 hb.symm
  have hp : ∀ j, 0 ≤ powerShare β j := fun j =>
    div_nonneg (sum_nonneg fun i _ => mul_self_nonneg _) hb0
  have h1 : ∑ j, powerShare β j = 1 := by
    simp only [powerShare]; rw [← sum_div]; exact div_self hb
  have h := truncation_margin (powerShare β) (fun j => powerShare γ j / n j) hp S hq
  rw [null_variance_corr] at hV
  rw [varKept, le_div_iff₀ hF, one_mul, le_div_iff₀ hV]
  simp only [← mul_div_assoc] at h
  rw [h1, mul_one] at h
  rw [powerKept]
  linarith

/-- **Theorem 5 as stated.** Groups in order, the first `L` retained, `p_z / n` non-increasing. -/
theorem one_le_truncation_ratio_of_antitone {K : ℕ} {n : Fin K → ℕ} (L : ℕ) (β γ : Vec n)
    (hF : 0 < powerKept (univ.filter fun j : Fin K => (j : ℕ) < L) β) (hV : 0 < nullVar β γ)
    (hq : Antitone fun j => powerShare γ j / n j) :
    1 ≤ varKept (univ.filter fun j : Fin K => (j : ℕ) < L) β γ
      / powerKept (univ.filter fun j : Fin K => (j : ℕ) < L) β := by
  refine one_le_truncation_ratio _ β γ hF hV fun i hi j hj => hq ?_
  simp only [mem_filter, mem_univ, true_and, not_lt] at hi hj
  exact Fin.le_def.mpr (by omega)

/-- **Equation (2).** Shared heterogeneity that widens the observed correlation by a factor `1 + η`
is covered by the truncated null exactly when `η ≤ κ / F - 1`. -/
theorem truncation_covers (S : Finset κ) (β γ : Vec n) (hβ : 0 < ip β β) (hV : 0 < nullVar β γ)
    (η : ℝ) : (1 + η) * nullVar β γ ≤ nullVar (keep S β) γ
      ↔ η ≤ varKept S β γ / powerKept S β - 1 := by
  rw [← truncation_ratio S β γ hβ, ← le_div_iff₀ hV]
  constructor <;> intro h <;> linarith

end Truncated

/-! ### Theorem 11 for any number of models -/

/-- **Theorem 11, any set of models.** The largest of several p-values is valid if one of them is.
Which one need not be known. -/
theorem max_exact_family {Ω K : Type*} [MeasurableSpace Ω] [Fintype K] [Nonempty K]
    (P : Measure Ω) (p : K → Ω → ℝ) {α : ℝ}
    (h : ∃ k, P {ω | p k ω ≤ α} ≤ ENNReal.ofReal α) :
    P {ω | univ.sup' univ_nonempty (fun k => p k ω) ≤ α} ≤ ENNReal.ofReal α := by
  obtain ⟨k, hk⟩ := h
  exact (measure_mono (Set.ofPred_subset_ofPred.mpr fun ω hω =>
    (le_sup' (fun k => p k ω) (mem_univ k)).trans hω)).trans hk

/-! ### Proposition 3 -/

section Remap

variable {N : ℕ}

/-- Give `x` the values of `t`, keeping the order of `x`: its smallest value becomes the smallest
value of `t`, and so on. -/
noncomputable def remap (t x : Fin N → ℝ) : Fin N → ℝ := t ∘ Tuple.sort t ∘ (Tuple.sort x).symm

/-- **Proposition 3(b).** A remapped surrogate is a permutation of the values of `y`. -/
theorem remap_perm (y x : Fin N → ℝ) : ∃ σ : Equiv.Perm (Fin N), remap y x = y ∘ σ :=
  ⟨(Tuple.sort x).symm.trans (Tuple.sort y), rfl⟩

/-- Remapping keeps the order of the surrogate. -/
theorem remap_mono (y x : Fin N → ℝ) {i j : Fin N} (h : x i < x j) :
    remap y x i ≤ remap y x j := by
  have h1 := Tuple.monotone_sort y
  have h2 := Tuple.monotone_sort x
  refine h1 ?_
  by_contra hc
  have := h2 (not_le.mp hc).le
  simp only [Function.comp, Equiv.apply_symm_apply] at this
  exact absurd h (not_lt.mpr this)

/-- **Proposition 3(b), variance.** Every remapped surrogate has the mean and the sample variance of
`y`, including any part lost to truncation. -/
theorem remap_moments (y x : Fin N → ℝ) :
    ∑ i, remap y x i = ∑ i, y i ∧
      ∑ i, (remap y x i - (∑ k, remap y x k) / N) ^ 2 = ∑ i, (y i - (∑ k, y k) / N) ^ 2 := by
  obtain ⟨σ, hσ⟩ := remap_perm y x
  have h1 : ∑ i, remap y x i = ∑ i, y i := by rw [hσ]; exact Equiv.sum_comp σ y
  refine ⟨h1, ?_⟩
  rw [h1, hσ]
  exact Equiv.sum_comp σ fun i => (y i - (∑ k, y k) / N) ^ 2

lemma measurable_remap (t : Fin N → ℝ) : Measurable (remap t) := by
  let _ : MeasurableSpace (Equiv.Perm (Fin N)) := ⊤
  have hs : Measurable fun x : Fin N → ℝ => Tuple.sort x := by
    refine measurable_to_countable' fun σ => ?_
    have e : (fun x : Fin N → ℝ => Tuple.sort x) ⁻¹' {σ}
        = (⋂ i, ⋂ j, {x | i ≤ j → x (σ i) ≤ x (σ j)}) ∩
            ⋂ i, ⋂ j, {x | i ≤ j → x (σ i) = x (σ j) → σ i ≤ σ j} := by
      ext x
      simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_inter_iff, Set.mem_iInter]
      rw [eq_comm, Tuple.eq_sort_iff]
      exact ⟨fun h => ⟨fun i j hij => h.1 hij, fun i j hij => h.2 hij⟩,
        fun h => ⟨fun i j hij => h.1 i j hij, fun i j hij => h.2 i j hij⟩⟩
    rw [e]
    refine MeasurableSet.inter ?_ ?_
    · refine MeasurableSet.iInter fun i => MeasurableSet.iInter fun j => ?_
      by_cases h : i ≤ j
      · simpa [h] using measurableSet_le (measurable_pi_apply (σ i)) (measurable_pi_apply (σ j))
      · simp [h]
    · refine MeasurableSet.iInter fun i => MeasurableSet.iInter fun j => ?_
      by_cases h : i ≤ j
      · by_cases h' : σ i ≤ σ j
        · simp [h']
        · have := (measurableSet_eq_fun (measurable_pi_apply (σ i) (X := fun _ => ℝ))
            (measurable_pi_apply (σ j) (X := fun _ => ℝ))).compl
          simp only [h, h', forall_const, imp_false]
          exact this
      · simp [h]
  refine Measurable.of_eval fun i => ?_
  exact (measurable_from_top (f := fun σ : Equiv.Perm (Fin N) => t (Tuple.sort t (σ.symm i)))).comp
    hs

/-- **Proposition 3(a).** Remapping every map to a fixed set of values, such as normal scores,
leaves the test exact. `V` takes coefficients to the values of the map at the vertices. -/
theorem remap_exact {G X : Type*} [Group G] [MeasurableSpace G] [MeasurableMul₂ G]
    [MeasurableInv G] [MeasurableSpace X] [MulAction G X] [MeasurableSMul₂ G X] (μ : Measure G)
    (ν : Measure X) [IsProbabilityMeasure μ] [μ.IsMulRightInvariant] [IsProbabilityMeasure ν]
    (hν : Homogeneous G ν) (M : ℕ) (t : Fin N → ℝ) {V : X → Fin N → ℝ} (hV : Measurable V)
    {T : (Fin N → ℝ) → ℝ} (hT : Measurable T) {α : ℝ} (hα : 0 ≤ α) :
    (ν.prod (Measure.pi fun _ : Fin M => μ))
      {ω | pval (fun i => T (remap t (V (collect ω.1 ω.2 i)))) 0 ≤ α} ≤ ENNReal.ofReal α :=
  exact_of_homogeneous μ ν hν M (T := fun x => T (remap t (V x)))
    (hT.comp ((measurable_remap t).comp hV)) hα

end Remap

end Eigenstrapping
