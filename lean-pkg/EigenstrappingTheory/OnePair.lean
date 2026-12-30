import Mathlib.Probability.Distributions.Gaussian.Multivariate

/-!
# One pair of maps is not enough

`one_pair` is Theorem 7. A test that does not change when a map is rescaled, and that has size at
most `α` for every pair of independent zero-mean Gaussian maps, never rejects with probability
above `α`, whatever the pair. No spatial null model can avoid this without assumptions about the
covariances or replicate maps.
-/

open MeasureTheory ProbabilityTheory Measure
open scoped ENNReal NNReal

namespace Eigenstrapping

variable {E F : Type*}
  [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
  [SecondCountableTopology E] [CompleteSpace E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [MeasurableSpace F] [BorelSpace F]
  [SecondCountableTopology F] [CompleteSpace F]

/-- The law of `g • y₀` with `g` standard normal. -/
noncomputable def ray (y₀ : E) : Measure E :=
  (gaussianReal 0 1).map (ContinuousLinearMap.toSpanSingleton ℝ y₀)

instance (y₀ : E) : IsGaussian (ray y₀) := by unfold ray; infer_instance

lemma integral_ray (y₀ : E) : ∫ x, x ∂(ray y₀) = 0 := by
  unfold ray
  rw [integral_map (by fun_prop) (by fun_prop)]
  simp only [ContinuousLinearMap.toSpanSingleton_apply]
  rw [integral_smul_const, integral_id_gaussianReal, zero_smul]

omit [SecondCountableTopology E] [CompleteSpace E] in
lemma lintegral_ray (y₀ : E) {f : E → ℝ≥0∞} (hf : Measurable f)
    (h : ∀ s : ℝ, s ≠ 0 → f (s • y₀) = f y₀) : ∫⁻ y, f y ∂(ray y₀) = f y₀ := by
  have hne : ∀ᵐ s ∂(gaussianReal 0 1), s ≠ 0 := by
    have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    exact measure_eq_zero_iff_ae_notMem.mp (measure_singleton (0 : ℝ))
  unfold ray
  rw [lintegral_map hf (by fun_prop)]
  calc _ = ∫⁻ _, f y₀ ∂(gaussianReal 0 1) :=
        lintegral_congr_ae (hne.mono fun s hs => by simpa using h s hs)
    _ = f y₀ := by simp

/-- **Theorem 7 (one pair is not enough).** `φ y z` is the probability of rejection. -/
theorem one_pair {φ : E → F → ℝ≥0∞} (hφ : Measurable (Function.uncurry φ))
    (hscale : ∀ (s t : ℝ) (y : E) (z : F), s ≠ 0 → t ≠ 0 → φ (s • y) (t • z) = φ y z)
    {α : ℝ≥0∞}
    (hsize : ∀ (P : Measure E) (Q : Measure F), IsGaussian P → IsGaussian Q →
      ∫ y, y ∂P = 0 → ∫ z, z ∂Q = 0 → ∫⁻ y, ∫⁻ z, φ y z ∂Q ∂P ≤ α)
    (y₀ : E) (z₀ : F) : φ y₀ z₀ ≤ α := by
  have h := hsize (ray y₀) (ray z₀) inferInstance inferInstance (integral_ray y₀) (integral_ray z₀)
  have hin : ∀ y, ∫⁻ z, φ y z ∂(ray z₀) = φ y z₀ := fun y =>
    lintegral_ray z₀ (hφ.comp (measurable_const.prodMk measurable_id)) fun t ht => by
      simpa using hscale 1 t y z₀ one_ne_zero ht
  simp only [hin] at h
  rwa [lintegral_ray y₀ (f := fun y => φ y z₀) (hφ.comp (measurable_id.prodMk measurable_const))
    fun s hs => by simpa using hscale s 1 y₀ z₀ hs one_ne_zero] at h

end Eigenstrapping
