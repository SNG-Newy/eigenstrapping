import Mathlib.Analysis.Analytic.ConvergenceRadius
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Analytic.CPolynomial
import Mathlib.LinearAlgebra.Multilinear.Curry

/-!
# Division of an analytic function by a coordinate

* `analytic_division` : if `f` is analytic at zero and `v - π v = ℓ v • e`, then
  `f v - f (π v) = ℓ v * h v` near zero with `h` analytic.
* `divisible_of_zero_on_axes` : an analytic function of two variables that vanishes on both axes
  is `x y h(x, y)` near zero, with `h` analytic. This is the last step of Theorem 4.
-/

open Filter Finset
open scoped Topology NNReal ENNReal

namespace Eigenstrapping

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- The projection along `e` onto the kernel of `ℓ` (when `ℓ e = 1`). -/
noncomputable def along (ℓ : V →L[ℝ] ℝ) (e : V) : V →L[ℝ] V :=
  ContinuousLinearMap.id ℝ V - ℓ.smulRight e

lemma along_apply (ℓ : V →L[ℝ] ℝ) (e v : V) : along ℓ e v = v - ℓ v • e := rfl

lemma norm_along_le (ℓ : V →L[ℝ] ℝ) (e v : V) : ‖along ℓ e v‖ ≤ (1 + ‖ℓ‖ * ‖e‖) * ‖v‖ := by
  rw [along_apply]
  calc _ ≤ ‖v‖ + ‖ℓ v • e‖ := norm_sub_le _ _
    _ ≤ ‖v‖ + ‖ℓ‖ * ‖v‖ * ‖e‖ := by
        rw [norm_smul]; gcongr; exact ℓ.le_opNorm v
    _ = _ := by ring

/-- `v` in the positions from `i` on, and `π v` before. -/
noncomputable def mixed (ℓ : V →L[ℝ] ℝ) (e : V) {n : ℕ} (i : ℕ) (v : V) : Fin n → V :=
  fun k => if (k : ℕ) < i then along ℓ e v else v

/-- One term of the telescoping sum, as a multilinear map. -/
noncomputable def slot (ℓ : V →L[ℝ] ℝ) (e : V) {n : ℕ}
    (p : ContinuousMultilinearMap ℝ (fun _ : Fin (n + 1) => V) ℝ) (i : Fin (n + 1)) :
    ContinuousMultilinearMap ℝ (fun _ : Fin n => V) ℝ :=
  MultilinearMap.mkContinuous
    ((p.toMultilinearMap.curryMid i e).compLinearMap fun j =>
      if (j.castSucc : Fin (n + 1)) < i then (along ℓ e).toLinearMap else LinearMap.id)
    (‖p‖ * ‖e‖ * (1 + ‖ℓ‖ * ‖e‖) ^ n) fun v => by
      have hK : 1 ≤ 1 + ‖ℓ‖ * ‖e‖ := le_add_of_nonneg_right (by positivity)
      set w : Fin n → V := fun j => (if (j.castSucc : Fin (n + 1)) < i
        then (along ℓ e).toLinearMap else LinearMap.id) (v j)
      have hw : ∀ j, ‖w j‖ ≤ (1 + ‖ℓ‖ * ‖e‖) * ‖v j‖ := fun j => by
        simp only [w]
        split_ifs
        · exact norm_along_le ℓ e (v j)
        · exact le_mul_of_one_le_left (norm_nonneg _) hK
      have h1 : ‖p (i.insertNth e w)‖ ≤ ‖p‖ * ∏ k, ‖(i.insertNth e w : Fin (n + 1) → V) k‖ :=
        p.le_opNorm _
      rw [Fin.prod_univ_succAbove _ i] at h1
      simp only [Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove] at h1
      change ‖p (i.insertNth e w)‖ ≤ _
      refine h1.trans ?_
      calc ‖p‖ * (‖e‖ * ∏ j, ‖w j‖) ≤ ‖p‖ * (‖e‖ * ∏ j, (1 + ‖ℓ‖ * ‖e‖) * ‖v j‖) := by
            gcongr with j _; exact hw j
        _ = _ := by rw [prod_mul_distrib, prod_const, card_univ, Fintype.card_fin]; ring

lemma norm_slot_le (ℓ : V →L[ℝ] ℝ) (e : V) {n : ℕ}
    (p : ContinuousMultilinearMap ℝ (fun _ : Fin (n + 1) => V) ℝ) (i : Fin (n + 1)) :
    ‖slot ℓ e p i‖ ≤ ‖p‖ * ‖e‖ * (1 + ‖ℓ‖ * ‖e‖) ^ n :=
  MultilinearMap.mkContinuous_norm_le _ (by positivity) _

lemma slot_apply (ℓ : V →L[ℝ] ℝ) (e : V) {n : ℕ}
    (p : ContinuousMultilinearMap ℝ (fun _ : Fin (n + 1) => V) ℝ) (i : Fin (n + 1)) (v : V) :
    ℓ v * slot ℓ e p i (fun _ => v) = p (mixed ℓ e i v) - p (mixed ℓ e (i + 1) v) := by
  set w : Fin n → V := fun j => (if (j.castSucc : Fin (n + 1)) < i
    then (along ℓ e).toLinearMap else LinearMap.id) v
  have h0 : slot ℓ e p i (fun _ => v) = p.toMultilinearMap.curryMid i e w := rfl
  have hins : ∀ (a : V) (m : Fin (n + 1) → V), m i = a → (∀ j, m (i.succAbove j) = w j) →
      p.toMultilinearMap.curryMid i a w = p m := fun a m h1 h2 => by
    change p (i.insertNth a w) = p m
    congr 1
    funext k
    refine Fin.succAboveCases i ?_ (fun j => ?_) k
    · rw [Fin.insertNth_apply_same, h1]
    · rw [Fin.insertNth_apply_succAbove, h2]
  have hlt : ∀ j : Fin n, ((i.succAbove j : Fin (n + 1)) : ℕ) < i ↔ j.castSucc < i := fun j => by
    rcases lt_or_ge j.castSucc i with h | h
    · rw [Fin.succAbove_of_castSucc_lt _ _ h]; exact Iff.rfl
    · rw [Fin.succAbove_of_le_castSucc _ _ h]
      have h' : (i : ℕ) ≤ j := h
      simp only [Fin.lt_def, Fin.val_succ, Fin.val_castSucc]; omega
  have hlt' : ∀ j : Fin n, ((i.succAbove j : Fin (n + 1)) : ℕ) < i + 1 ↔ j.castSucc < i :=
    fun j => by
    rw [← hlt j]
    have : ((i.succAbove j : Fin (n + 1)) : ℕ) ≠ i := fun h => Fin.succAbove_ne i j (Fin.ext h)
    omega
  have h1 := hins v (mixed ℓ e i v) (by simp [mixed]) fun j => by
    simp only [mixed, hlt, w]; split_ifs <;> rfl
  have h2 := hins (along ℓ e v) (mixed ℓ e (i + 1) v) (by simp [mixed]) fun j => by
    simp only [mixed, hlt', w]; split_ifs <;> rfl
  rw [h0, ← h1, ← h2, along_apply, map_sub, map_smul]
  simp

/-- **Division.** The change of an analytic function along `e` is divisible by the coordinate
`ℓ`, with an analytic quotient. -/
theorem analytic_division {f : V → ℝ} (hf : AnalyticAt ℝ f 0) (ℓ : V →L[ℝ] ℝ) (e : V) :
    ∃ h : V → ℝ, AnalyticAt ℝ h 0 ∧ ∀ᶠ v in 𝓝 0, f v - f (along ℓ e v) = ℓ v * h v := by
  obtain ⟨p, r, hp⟩ := hf
  obtain ⟨ρ, hρ0, hρ⟩ : ∃ ρ : ℝ≥0, 0 < ρ ∧ (ρ : ℝ≥0∞) < r := by
    obtain ⟨ρ, h1, h2⟩ := ENNReal.lt_iff_exists_nnreal_btwn.mp hp.r_pos
    exact ⟨ρ, by exact_mod_cast h1, h2⟩
  obtain ⟨C, hC, hbound⟩ := p.norm_le_div_pow_of_pos_of_lt_radius hρ0 (hρ.trans_le hp.r_le)
  let K : ℝ≥0 := 1 + ‖ℓ‖₊ * ‖e‖₊
  have hK : (1 : ℝ) ≤ K := by exact_mod_cast le_add_of_nonneg_right zero_le
  have hKe : (K : ℝ) = 1 + ‖ℓ‖ * ‖e‖ := by simp [K]
  have hρ' : (0 : ℝ) < ρ := by exact_mod_cast hρ0
  let q : FormalMultilinearSeries ℝ V ℝ := fun n => ∑ i, slot ℓ e (p (n + 1)) i
  let t : ℝ≥0 := ρ / (2 * K)
  have ht : (t : ℝ) = ρ / (2 * K) := by simp [t]
  have ht0 : 0 < t := by
    have : (0 : ℝ) < t := by rw [ht]; positivity
    exact_mod_cast this
  have hq : (t : ℝ≥0∞) ≤ q.radius := by
    refine q.le_radius_of_bound (C * ‖e‖ / ρ) fun n => ?_
    have h1 : ‖q n‖ ≤ (n + 1) * (C / ρ ^ (n + 1) * ‖e‖ * K ^ n) := by
      refine (norm_sum_le _ _).trans ?_
      calc ∑ i, ‖slot ℓ e (p (n + 1)) i‖ ≤ ∑ _i : Fin (n + 1), C / ρ ^ (n + 1) * ‖e‖ * K ^ n := by
            refine sum_le_sum fun i _ => (norm_slot_le _ _ _ _).trans ?_
            rw [hKe]
            gcongr
            exact hbound (n + 1)
        _ = _ := by simp
    have h2 : ((n : ℝ) + 1) ≤ 2 ^ n := by exact_mod_cast Nat.lt_two_pow_self (n := n)
    calc ‖q n‖ * (t : ℝ) ^ n ≤ (n + 1) * (C / ρ ^ (n + 1) * ‖e‖ * K ^ n) * (ρ / (2 * K)) ^ n := by
          rw [ht]; gcongr
      _ = (n + 1) / 2 ^ n * (C * ‖e‖ / ρ) := by
          have hK0 : (K : ℝ) ≠ 0 := by positivity
          rw [div_pow, mul_pow, pow_succ]; field_simp
      _ ≤ 1 * (C * ‖e‖ / ρ) := by
          gcongr
          exact (div_le_one (by positivity)).mpr h2
      _ = _ := one_mul _
  have hqpos : 0 < q.radius := lt_of_lt_of_le (by exact_mod_cast ht0) hq
  refine ⟨q.sum, (q.hasFPowerSeriesOnBall hqpos).analyticAt, ?_⟩
  filter_upwards [Metric.ball_mem_nhds (0 : V) (show (0 : ℝ) < t by exact_mod_cast ht0)] with v hv
  rw [mem_ball_zero_iff] at hv
  have htρ : (K : ℝ) * t ≤ ρ := by
    have hK0 : (K : ℝ) ≠ 0 := by positivity
    rw [ht]
    have : (K : ℝ) * (ρ / (2 * K)) = ρ / 2 := by field_simp
    rw [this]; linarith
  have hin : ∀ u : V, ‖u‖ < ρ → HasSum (fun n => p n fun _ => u) (f u) := fun u hu => by
    have h1 : u ∈ Metric.eball (0 : V) r := by
      rw [Metric.mem_eball, edist_zero_right]
      refine lt_trans ?_ hρ
      exact_mod_cast hu
    simpa using hp.hasSum h1
  have hv1 : ‖v‖ < ρ := by
    refine hv.trans_le (le_trans ?_ htρ)
    exact le_mul_of_one_le_left t.coe_nonneg hK
  have hv2 : ‖along ℓ e v‖ < ρ := by
    refine (norm_along_le ℓ e v).trans_lt (lt_of_lt_of_le ?_ htρ)
    rw [← hKe]
    exact mul_lt_mul_of_pos_left hv (by positivity)
  have h1 := (hin v hv1).sub (hin _ hv2)
  have h2 := (hasSum_nat_add_iff' 1).mpr h1
  have h3 : ∀ n : ℕ, (p (n + 1) fun _ => v) - (p (n + 1) fun _ => along ℓ e v)
      = ℓ v * q n fun _ => v := fun n => by
    simp only [q, sum_apply]
    rw [mul_sum]
    simp only [slot_apply]
    rw [Fin.sum_univ_eq_sum_range
      (fun i => p (n + 1) (mixed ℓ e i v) - p (n + 1) (mixed ℓ e (i + 1) v)) (n + 1),
      Finset.sum_range_sub']
    congr 2
    funext k
    simp [mixed, k.2]
  have h4 : (p 0 fun _ => v) - (p 0 fun _ => along ℓ e v) = 0 :=
    sub_eq_zero.mpr (congrArg (p 0) (funext fun i => i.elim0))
  simp only [sum_range_one, h4, sub_zero, h3] at h2
  have h5 := q.hasSum (x := v) (by
    rw [Metric.mem_eball, edist_zero_right]
    refine lt_of_lt_of_le ?_ hq
    exact_mod_cast hv)
  exact h2.unique (h5.mul_left (ℓ v))

/-- An analytic function of two variables that vanishes on both axes is divisible by the product of
the variables, with an analytic quotient. -/
theorem divisible_of_zero_on_axes {f : ℝ × ℝ → ℝ} (hf : AnalyticAt ℝ f (0, 0))
    (h1 : ∀ᶠ x in 𝓝 (0 : ℝ), f (x, 0) = 0) (h2 : ∀ᶠ y in 𝓝 (0 : ℝ), f (0, y) = 0) :
    ∃ h : ℝ × ℝ → ℝ, AnalyticAt ℝ h (0, 0) ∧ ∀ᶠ p in 𝓝 ((0, 0) : ℝ × ℝ),
      f p = p.1 * p.2 * h p := by
  let X := ContinuousLinearMap.fst ℝ ℝ ℝ
  let Y := ContinuousLinearMap.snd ℝ ℝ ℝ
  have hX : ∀ p : ℝ × ℝ, along X (1, 0) p = (0, p.2) := fun p => by
    ext <;> simp [along_apply, X]
  have hY : ∀ p : ℝ × ℝ, along Y (0, 1) p = (p.1, 0) := fun p => by
    ext <;> simp [along_apply, Y]
  have tx : Tendsto (fun p : ℝ × ℝ => p.1) (𝓝 (0, 0)) (𝓝 0) := continuous_fst.tendsto _
  have ty : Tendsto (fun p : ℝ × ℝ => p.2) (𝓝 (0, 0)) (𝓝 0) := continuous_snd.tendsto _
  obtain ⟨g, hg, eg⟩ := analytic_division (V := ℝ × ℝ) hf X (1, 0)
  have eg' : ∀ᶠ p in 𝓝 ((0, 0) : ℝ × ℝ), f p = p.1 * g p := by
    filter_upwards [eg, ty.eventually h2] with p h3 h4
    rwa [hX, h4, sub_zero] at h3
  have g0 : ∀ᶠ x in 𝓝 (0 : ℝ), g (x, 0) = 0 := by
    have hc : ContinuousAt (fun x : ℝ => g (x, 0)) 0 :=
      ContinuousAt.comp (f := fun x : ℝ => (x, (0 : ℝ))) (g := g) hg.continuousAt (by fun_prop)
    have hs : Tendsto (fun x : ℝ => (x, (0 : ℝ))) (𝓝 0) (𝓝 (0, 0)) :=
      (Continuous.tendsto' (by fun_prop) _ _ rfl)
    have hne : ∀ᶠ x in 𝓝[≠] (0 : ℝ), g (x, 0) = 0 := by
      filter_upwards [(hs.eventually eg').filter_mono nhdsWithin_le_nhds,
        h1.filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with x h3 h4 h5
      rw [h4] at h3
      exact (mul_eq_zero.mp h3.symm).resolve_left h5
    have h00 : g (0, 0) = 0 := by
      have l1 := hc.tendsto.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
      exact tendsto_nhds_unique l1 (tendsto_const_nhds.congr' (hne.mono fun x hx => hx.symm))
    filter_upwards [eventually_nhdsWithin_iff.mp hne] with x hx
    by_cases h : x = 0
    · rw [h, h00]
    · exact hx h
  obtain ⟨h, hh, eh⟩ := analytic_division (V := ℝ × ℝ) hg Y (0, 1)
  refine ⟨h, hh, ?_⟩
  filter_upwards [eg', eh, tx.eventually g0] with p h3 h4 h5
  rw [hY, h5, sub_zero] at h4
  rw [h3, h4]
  change p.1 * (p.2 * h p) = _
  ring

end Eigenstrapping
