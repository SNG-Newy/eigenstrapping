import EigenstrappingTheory.Separation

/-!
# Comparing surrogate methods, and randomising subjects

* `surrogate_gap` and `surrogate_gap_eq_zero_iff` : Proposition 4. For any surrogate made without
  reference to the second map, the variance is right for every second map exactly when the
  surrogates have the covariance of the observed map.
* `sign_flip_exact` : Proposition 6(a). Flipping the signs of subjects is exact when their maps are
  independent and symmetric about zero.
* `mean_moment`, `flip_moment` and `subject_flip_limit` : Proposition 6(b). With a shared random
  pattern, flipping residuals puts the covariance of the noise in place of that of the pattern.
-/

open MeasureTheory Measure ProbabilityTheory Matrix Finset Filter
open scoped ENNReal Topology

namespace Eigenstrapping

/-! ### Proposition 4 -/

section Surrogates

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

omit [Fintype κ] in
lemma FiniteSecond.coord {P : Measure (Vec n)} [IsProbabilityMeasure P] (h : FiniteSecond P)
    (a : Idx n) : Integrable (fun u : Vec n => u a.1 a.2) P := by
  have : MemLp (fun u : Vec n => u a.1 a.2) 2 P :=
    (memLp_two_iff_integrable_sq
      (by fun_prop : Measurable fun u : Vec n => u a.1 a.2).aestronglyMeasurable).mpr
      (by simpa only [sq] using h a a)
  exact this.integrable (by norm_num)

/-- When the second map has mean zero, the variance of the inner product is its second moment. -/
lemma variance_ip {P Q : Measure (Vec n)} [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (hP : FiniteSecond P) (hQ : FiniteSecond Q) (h : ∀ a : Idx n, ∫ w, w a.1 a.2 ∂Q = 0) :
    Var[fun p : Vec n × Vec n => ip p.1 p.2; P.prod Q] = ∫ p, ip p.1 p.2 ^ 2 ∂(P.prod Q) := by
  have hm : Measurable fun p : Vec n × Vec n => ip p.1 p.2 := by
    simp only [ip_eq]; fun_prop
  refine variance_of_integral_eq_zero hm.aemeasurable ?_
  simp only [ip_eq]
  rw [integral_finsetSum _ fun a _ => (hP.coord a).mul_prod (hQ.coord a)]
  refine sum_eq_zero fun a _ => ?_
  have := integral_prod_mul (μ := P) (ν := Q) (fun u : Vec n => u a.1 a.2) fun w => w a.1 a.2
  rw [this, h a, mul_zero]

/-- The error in the variance of the null, for a surrogate with law `P'` made without reference to
the second map. -/
theorem surrogate_gap [DecidableEq κ] {P P' Q : Measure (Vec n)} [IsProbabilityMeasure P]
    [IsProbabilityMeasure P'] [IsProbabilityMeasure Q] (hP : FiniteSecond P)
    (hP' : FiniteSecond P') (hQ : FiniteSecond Q) (h : ∀ a : Idx n, ∫ w, w a.1 a.2 ∂Q = 0) :
    Var[fun p : Vec n × Vec n => ip p.1 p.2; P.prod Q]
        - Var[fun p : Vec n × Vec n => ip p.1 p.2; P'.prod Q]
      = frob (secondMoment P - secondMoment P') (secondMoment Q) := by
  rw [variance_ip hP hQ h, variance_ip hP' hQ h, observed_variance hP hQ,
    observed_variance hP' hQ, frob_sub_left]

lemma integral_ray_mul (x : Vec n) (a b : Idx n) :
    Integrable (fun u : Vec n => u a.1 a.2 * u b.1 b.2) (ray x) ∧
      ∫ u, u a.1 a.2 * u b.1 b.2 ∂(ray x) = x a.1 a.2 * x b.1 b.2 := by
  have h2 : MemLp (fun s : ℝ => s) 2 (gaussianReal 0 1) := memLp_id_gaussianReal 2
  have hs : ∫ s : ℝ, s ^ 2 ∂(gaussianReal 0 1) = 1 := by
    have h := variance_of_integral_eq_zero (μ := gaussianReal 0 1) (X := fun s : ℝ => s)
      (by fun_prop) (by simp)
    rw [← h]
    simp
  have e : ∀ s : ℝ, (s • x) a.1 a.2 * (s • x) b.1 b.2 = (x a.1 a.2 * x b.1 b.2) * s ^ 2 :=
    fun s => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  unfold ray
  constructor
  · rw [integrable_map_measure (by fun_prop) (by fun_prop)]
    refine (h2.integrable_sq.const_mul (x a.1 a.2 * x b.1 b.2)).congr (.of_forall fun s => ?_)
    exact (e s).symm
  · rw [integral_map (by fun_prop) (by fun_prop)]
    simp only [ContinuousLinearMap.toSpanSingleton_apply, e]
    rw [integral_const_mul, hs, mul_one]

/-- **Proposition 4.** The variance is right for every zero-mean second map if and only if the
surrogates have the covariance of the observed map. -/
theorem surrogate_gap_eq_zero_iff [DecidableEq κ] {P P' : Measure (Vec n)}
    [IsProbabilityMeasure P] [IsProbabilityMeasure P'] (hP : FiniteSecond P)
    (hP' : FiniteSecond P') :
    (∀ (Q : Measure (Vec n)) [IsProbabilityMeasure Q], FiniteSecond Q →
        (∀ a : Idx n, ∫ w, w a.1 a.2 ∂Q = 0) →
        Var[fun p : Vec n × Vec n => ip p.1 p.2; P.prod Q]
          = Var[fun p : Vec n × Vec n => ip p.1 p.2; P'.prod Q])
      ↔ secondMoment P = secondMoment P' := by
  constructor
  · intro h
    set D := secondMoment P - secondMoment P' with hD
    have hq : ∀ x : Vec n, ∑ a : Idx n, ∑ b : Idx n, D a b * (x a.1 a.2 * x b.1 b.2) = 0 := by
      intro x
      have h2 : FiniteSecond (ray x) := fun a b => (integral_ray_mul x a b).1
      have h1 : ∀ a : Idx n, ∫ w, w a.1 a.2 ∂(ray x) = 0 := fun a => by
        have := (ContinuousLinearMap.integral_comp_comm (μ := ray x) (φ := fun u => u)
          ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin (n a.1) => ℝ) a.2).comp
            (ContinuousLinearMap.proj (R := ℝ) (φ := fun j => Fin (n j) → ℝ) a.1))
          IsGaussian.integrable_id)
        rwa [integral_ray, map_zero] at this
      have := surrogate_gap hP hP' h2 h1
      rw [h (ray x) h2 h1, sub_self] at this
      rw [this, frob]
      refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
      have h3 : secondMoment (ray x) a b = x a.1 a.2 * x b.1 b.2 := (integral_ray_mul x a b).2
      rw [h3]
    have hsymm : ∀ a b, D a b = D b a := fun a b => by
      simp only [hD, Matrix.sub_apply, secondMoment, Matrix.of_apply]
      congr 1 <;> exact integral_congr_ae (.of_forall fun u => mul_comm _ _)
    let e : Idx n → Vec n := fun a j i => if (⟨j, i⟩ : Idx n) = a then 1 else 0
    have he : ∀ a b : Idx n, e a b.1 b.2 = if b = a then 1 else 0 := fun a b => rfl
    have hbil : ∀ a b : Idx n, D a a + D a b + D b a + D b b = 0 := fun a b => by
      have := hq (e a + e b)
      simp only [Pi.add_apply, he, mul_add, sum_add_distrib, mul_ite, mul_one, mul_zero,
        sum_ite_eq', mem_univ, ite_true] at this
      linarith
    have hdiag : ∀ a, D a a = 0 := fun a => by have := hbil a a; linarith
    have hz : D = 0 := by
      ext a b
      have := hbil a b
      rw [hdiag, hdiag, hsymm b a] at this
      simp only [Matrix.zero_apply]; linarith
    exact sub_eq_zero.mp hz
  · intro h Q _ hQ h1
    have := surrogate_gap hP hP' hQ h1
    rw [h, sub_self] at this
    exact sub_eq_zero.mp (this.trans (by simp [frob]))

end Surrogates

/-! ### Proposition 6 -/

section Signs

instance : DiscreteMeasurableSpace ℤˣ where
  forall_measurableSet s := ⟨Units.val '' s, trivial, by
    ext x; simp [Units.val_inj]⟩

instance : BorelSpace ℤˣ where
  measurable_eq := by
    rw [borel_eq_top_of_discrete]
    exact le_antisymm le_top fun s _ => MeasurableSet.of_discrete

variable {E Z W : Type*} [AddCommGroup E] [MeasurableSpace E] [MeasurableNeg E]
  [MeasurableSpace Z] [MeasurableSpace W] {m : ℕ}

instance : MeasurableSMul₂ (Fin m → ℤˣ) (Fin m → E) where
  measurable_smul := by
    refine Measurable.of_eval fun i => ?_
    have h : Measurable fun q : ℤˣ × E => q.1 • q.2 := by
      refine measurable_from_prod_countable_right fun s => ?_
      rcases Int.units_eq_one_or s with rfl | rfl
      · simp only [one_smul]; exact measurable_id
      · simpa using measurable_neg
    have h' : Measurable fun p : (Fin m → ℤˣ) × (Fin m → E) => (p.1 i, p.2 i) := by fun_prop
    exact h.comp h'

/-- Independent subject maps, each symmetric about zero, are unchanged in law by sign flips. -/
theorem signs_homogeneous (ν : Fin m → Measure E) [∀ i, IsProbabilityMeasure (ν i)]
    (hν : ∀ i, (ν i).map (fun x => -x) = ν i) :
    Homogeneous (Fin m → ℤˣ) (Measure.pi ν) := by
  intro s
  have hs : ∀ i, (ν i).map (fun x => s i • x) = ν i := fun i => by
    rcases Int.units_eq_one_or (s i) with h | h
    · simp [h]
    · simpa [h] using hν i
  have hm : ∀ i, Measurable fun x : E => s i • x := fun i => by
    rcases Int.units_eq_one_or (s i) with h | h
    · simp only [h, one_smul]; exact measurable_id
    · simpa [h] using measurable_neg
  calc (Measure.pi ν).map (fun x => s • x)
      = Measure.pi fun i => (ν i).map (fun x => s i • x) :=
        (Measure.pi_map_pi fun i => (hm i).aemeasurable)
    _ = Measure.pi ν := by simp only [hs]

/-- **Proposition 6(a).** The subject maps are independent and symmetric about zero, with any
covariances. Then the test that flips their signs is exact, for any statistic of the subject maps
and a second map `z` independent of them. -/
theorem sign_flip_exact (ν : Fin m → Measure E) [∀ i, IsProbabilityMeasure (ν i)]
    (hν : ∀ i, (ν i).map (fun x => -x) = ν i) (κ : Measure (Z × W)) [IsProbabilityMeasure κ]
    (M : ℕ) {T : (Fin m → E) → Z → ℝ} (hT : Measurable (Function.uncurry T)) {α : ℝ}
    (hα : 0 ≤ α) :
    (((Measure.pi ν).prod (Measure.pi fun _ : Fin M => haarProb (Fin m → ℤˣ))).prod κ)
      {ω | pval (fun i => T (collect ω.1.1 ω.1.2 i) ω.2.1) 0 ≤ α} ≤ ENNReal.ofReal α :=
  exact_random _ _ κ (signs_homogeneous ν hν) M hT hα

end Signs

section Subjects

variable {m : ℕ}

/-- Averaged over all choices of signs, the square of a sum of `m` signs is `m`. -/
lemma sum_signs_sq : ∑ s : Fin m → ℤˣ, (∑ i, ((s i : ℤ) : ℝ)) ^ 2 = 2 ^ m * m := by
  have hsq : ∀ (s : Fin m → ℤˣ) i, ((s i : ℤ) : ℝ) * ((s i : ℤ) : ℝ) = 1 := fun s i => by
    rcases Int.units_eq_one_or (s i) with h | h <;> simp [h]
  have hcross : ∀ i j : Fin m, i ≠ j →
      ∑ s : Fin m → ℤˣ, ((s i : ℤ) : ℝ) * ((s j : ℤ) : ℝ) = 0 := fun i j hij => by
    have h := Equiv.sum_comp (Equiv.mulLeft (Pi.mulSingle i (-1 : ℤˣ) : Fin m → ℤˣ))
      fun s : Fin m → ℤˣ => ((s i : ℤ) : ℝ) * ((s j : ℤ) : ℝ)
    simp only [Equiv.coe_mulLeft, Pi.mul_apply, Pi.mulSingle_eq_same,
      Pi.mulSingle_eq_of_ne hij.symm, one_mul, Units.val_neg, Int.cast_neg, neg_mul, sum_neg_distrib] at h
    linarith
  calc ∑ s : Fin m → ℤˣ, (∑ i, ((s i : ℤ) : ℝ)) ^ 2
      = ∑ i, ∑ j, ∑ s : Fin m → ℤˣ, ((s i : ℤ) : ℝ) * ((s j : ℤ) : ℝ) := by
        simp only [sq, sum_mul_sum]
        rw [Finset.sum_comm]
        exact sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ i : Fin m, ∑ j, if i = j then (2 : ℝ) ^ m else 0 := by
        refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
        split_ifs with h
        · subst h; simp [hsq]
        · exact hcross i j h
    _ = 2 ^ m * m := by simp [mul_comm]

variable {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Subject `i` has the map `p + e i`: a random pattern `p` shared by all subjects, and noise.
The noise is uncorrelated with the pattern and between subjects. -/
structure SharedPattern (μ : Measure Ω) (p : Ω → ι → ℝ) (e : Fin m → Ω → ι → ℝ)
    (C S : Matrix ι ι ℝ) : Prop where
  memLp_pattern : ∀ a, MemLp (fun ω => p ω a) 2 μ
  memLp_noise : ∀ i a, MemLp (fun ω => e i ω a) 2 μ
  pattern : ∀ a b, ∫ ω, p ω a * p ω b ∂μ = C a b
  cross : ∀ i a b, ∫ ω, p ω a * e i ω b ∂μ = 0
  noise : ∀ i j a b, ∫ ω, e i ω a * e j ω b ∂μ = if i = j then S a b else 0

/-- The mean of the subject maps. -/
noncomputable def groupMean (p : Ω → ι → ℝ) (e : Fin m → Ω → ι → ℝ) (ω : Ω) (a : ι) : ℝ :=
  (∑ i, (p ω a + e i ω a)) / m

/-- The mean of the residual maps after their signs are flipped by `s`. -/
noncomputable def flippedMean (p : Ω → ι → ℝ) (e : Fin m → Ω → ι → ℝ) (s : Fin m → ℤˣ) (ω : Ω)
    (a : ι) : ℝ :=
  (∑ i, ((s i : ℤ) : ℝ) * (p ω a + e i ω a - groupMean p e ω a)) / m

variable {p : Ω → ι → ℝ} {e : Fin m → Ω → ι → ℝ} {C S : Matrix ι ι ℝ}

lemma integrable_two_mul {f g : Ω → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    Integrable (fun ω => f ω * g ω) μ := hf.integrable_mul hg

lemma SharedPattern.noise_sum (h : SharedPattern μ p e C S) (c : Fin m → ℝ) (a b : ι) :
    ∫ ω, (∑ i, c i * e i ω a) * (∑ i, c i * e i ω b) ∂μ = (∑ i, c i ^ 2) * S a b := by
  have hi : ∀ i j, Integrable (fun ω => c i * c j * (e i ω a * e j ω b)) μ := fun i j =>
    (integrable_two_mul (h.memLp_noise i a) (h.memLp_noise j b)).const_mul _
  have e1 : ∀ ω, (∑ i, c i * e i ω a) * (∑ i, c i * e i ω b)
      = ∑ i, ∑ j, c i * c j * (e i ω a * e j ω b) := fun ω => by
    rw [sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  simp only [e1]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hi i j, sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => hi i j]
  simp only [integral_const_mul, h.noise, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
  ring

/-- The mean of `m` subject maps has covariance `C + S / m`. -/
theorem mean_moment (h : SharedPattern μ p e C S) (hm : 0 < m) (a b : ι) :
    ∫ ω, groupMean p e ω a * groupMean p e ω b ∂μ = C a b + S a b / m := by
  have hm' : (m : ℝ) ≠ 0 := by positivity
  have hg : ∀ ω a, groupMean p e ω a = p ω a + ∑ i, (m : ℝ)⁻¹ * e i ω a := fun ω a => by
    unfold groupMean
    rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_sum]
    field_simp
  have hN : ∀ a, MemLp (fun ω => ∑ i, (m : ℝ)⁻¹ * e i ω a) 2 μ := fun a =>
    memLp_finsetSum _ fun i _ => (h.memLp_noise i a).const_mul _
  have hc : ∀ a b, ∫ ω, p ω a * ∑ i, (m : ℝ)⁻¹ * e i ω b ∂μ = 0 := fun a b => by
    have e1 : ∀ ω, p ω a * ∑ i, (m : ℝ)⁻¹ * e i ω b = ∑ i, (m : ℝ)⁻¹ * (p ω a * e i ω b) :=
      fun ω => by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    simp only [e1]
    rw [integral_finsetSum _ fun i _ =>
      (integrable_two_mul (h.memLp_pattern a) (h.memLp_noise i b)).const_mul _]
    simp [integral_const_mul, h.cross]
  have i1 := integrable_two_mul (h.memLp_pattern a) (h.memLp_pattern b)
  have i2 := integrable_two_mul (h.memLp_pattern a) (hN b)
  have i3 := integrable_two_mul (h.memLp_pattern b) (hN a)
  have i4 := integrable_two_mul (hN a) (hN b)
  have i12 : Integrable (fun ω => p ω a * p ω b + p ω a * ∑ i, (m : ℝ)⁻¹ * e i ω b) μ := i1.add i2
  have i34 : Integrable (fun ω => p ω b * (∑ i, (m : ℝ)⁻¹ * e i ω a)
      + (∑ i, (m : ℝ)⁻¹ * e i ω a) * ∑ i, (m : ℝ)⁻¹ * e i ω b) μ := i3.add i4
  calc ∫ ω, groupMean p e ω a * groupMean p e ω b ∂μ
      = ∫ ω, (p ω a * p ω b + p ω a * ∑ i, (m : ℝ)⁻¹ * e i ω b)
          + (p ω b * (∑ i, (m : ℝ)⁻¹ * e i ω a)
            + (∑ i, (m : ℝ)⁻¹ * e i ω a) * ∑ i, (m : ℝ)⁻¹ * e i ω b) ∂μ := by
        refine integral_congr_ae (.of_forall fun ω => ?_)
        simp only [hg]; ring
    _ = C a b + S a b / m := by
        rw [integral_add i12 i34, integral_add i1 i2, integral_add i3 i4,
          h.pattern, hc, hc, h.noise_sum]
        simp only [inv_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
        ring

/-- Averaged over the signs, the mean of the flipped residuals has covariance
`(m - 1) / m ^ 2 • S`. The shared pattern has gone. -/
theorem flip_moment (h : SharedPattern μ p e C S) (hm : 0 < m) (a b : ι) :
    (∑ s : Fin m → ℤˣ, ∫ ω, flippedMean p e s ω a * flippedMean p e s ω b ∂μ) / 2 ^ m
      = (m - 1) / m ^ 2 * S a b := by
  have hm' : (m : ℝ) ≠ 0 := by positivity
  let t : (Fin m → ℤˣ) → ℝ := fun s => ∑ i, ((s i : ℤ) : ℝ)
  have hf : ∀ s ω a, flippedMean p e s ω a
      = ∑ i, (((s i : ℤ) : ℝ) / m - t s / m ^ 2) * e i ω a := fun s ω a => by
    have hr : ∀ i, p ω a + e i ω a - groupMean p e ω a = e i ω a - (∑ j, e j ω a) / m :=
      fun i => by
        unfold groupMean
        rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
        ring
    unfold flippedMean
    simp only [hr, sub_mul, mul_sub, sum_sub_distrib, ← sum_mul, ← mul_sum]
    rw [sub_div, sum_div]
    congr 1
    · exact sum_congr rfl fun i _ => by ring
    · simp only [t]; field_simp
  have hs : ∀ s, ∑ i, (((s i : ℤ) : ℝ) / m - t s / m ^ 2) ^ 2 = 1 / m - t s ^ 2 / m ^ 3 :=
    fun s => by
      have h1 : ∀ i, (((s i : ℤ) : ℝ) / m - t s / m ^ 2) ^ 2
          = 1 / (m : ℝ) ^ 2 - ((s i : ℤ) : ℝ) * (2 * t s / m ^ 3) + t s ^ 2 / m ^ 4 := fun i => by
        have : ((s i : ℤ) : ℝ) ^ 2 = 1 := by
          rcases Int.units_eq_one_or (s i) with h | h <;> simp [h]
        field_simp
        linear_combination (m : ℝ) ^ 2 * this
      simp only [h1, sum_add_distrib, sum_sub_distrib, ← sum_mul, sum_const, card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      change _ - t s * _ + _ = _
      field_simp
      ring
  have ht : ∑ s, t s ^ 2 / (m : ℝ) ^ 3 = 2 ^ m * m / (m : ℝ) ^ 3 := by
    rw [← sum_signs_sq, sum_div]
  simp only [hf, h.noise_sum, hs]
  rw [← sum_mul, sum_sub_distrib, ht]
  simp only [sum_const, card_univ, Fintype.card_pi, Fintype.card_units_int, prod_const,
    Fintype.card_fin, nsmul_eq_mul]
  push_cast
  field_simp

end Subjects

section Limit

variable {κ : Type*} [Fintype κ] {n : κ → ℕ}

/-- A covariance scaled to unit expected power. -/
noncomputable def unitPower (A : Matrix (Idx n) (Idx n) ℝ) : Matrix (Idx n) (Idx n) ℝ :=
  A.trace⁻¹ • A

/-- **Proposition 6(b).** Scale each covariance to unit expected power, so that inner products
become correlations with the norms treated as constant. As the number of subjects grows, the error
in the variance under sign flips tends to the inner product of `C / tr C - S / tr S` with the
covariance `B` of the second map. So the variance is right in the limit exactly when this is
zero. -/
theorem subject_flip_limit (C S B : Matrix (Idx n) (Idx n) ℝ) (hC : C.trace ≠ 0) :
    Tendsto (fun m : ℕ => frob (unitPower (C + (m : ℝ)⁻¹ • S)
        - unitPower ((((m : ℝ) - 1) / (m : ℝ) ^ 2) • S)) B) atTop
      (𝓝 (frob (unitPower C - unitPower S) B)) := by
  have h1 : Tendsto (fun m : ℕ => C + (m : ℝ)⁻¹ • S) atTop (𝓝 C) := by
    have := (tendsto_inv_atTop_nhds_zero_nat (𝕜 := ℝ)).smul_const S
    simpa using this.const_add C
  have h2 : Tendsto (fun m : ℕ => unitPower (C + (m : ℝ)⁻¹ • S)) atTop (𝓝 (unitPower C)) := by
    unfold unitPower
    have ht : Tendsto (fun m : ℕ => (C + (m : ℝ)⁻¹ • S).trace) atTop (𝓝 C.trace) :=
      ((continuous_id.matrix_trace).tendsto C).comp h1
    exact (ht.inv₀ hC).smul h1
  have h3 : ∀ᶠ m : ℕ in atTop,
      unitPower ((((m : ℝ) - 1) / (m : ℝ) ^ 2) • S) = unitPower S := by
    filter_upwards [eventually_ge_atTop 2] with m hm
    have hm' : (2 : ℝ) ≤ m := by exact_mod_cast hm
    have hc : ((m : ℝ) - 1) / (m : ℝ) ^ 2 ≠ 0 := by
      have : (0 : ℝ) < m - 1 := by linarith
      positivity
    unfold unitPower
    rw [trace_smul, smul_smul, smul_eq_mul, mul_inv, mul_right_comm, inv_mul_cancel₀ hc, one_mul]
  have h4 : Continuous fun A : Matrix (Idx n) (Idx n) ℝ => frob A B := by
    unfold frob; fun_prop
  refine ((h4.tendsto _).comp (h2.sub_const (unitPower S))).congr' ?_
  filter_upwards [h3] with m hm
  simp only [Function.comp_apply, hm]

end Limit

end Eigenstrapping
