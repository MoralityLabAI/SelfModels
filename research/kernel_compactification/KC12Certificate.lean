import Lean

/-!
KC12: exact finite weighted-count algebra and deterministic certificate propagation.
All numbers are integers (or scaled integer numerators with common positive
denominators). No probability or numerical confidence-sequence theorem is
asserted here. This file needs only Lean 4.19.0 core.
-/
namespace KC12

def total {α : Type} (f : α → Int) : List α → Int
  | [] => 0
  | r :: rs => f r + total f rs

structure PolicyRow where
  base : Bool
  candidate : Bool
  truth : Bool
  weight : Int

def loss (c : Int) (prediction truth : Bool) : Int :=
  if prediction then (if truth then 0 else c)
  else (if truth then 1 else 0)

def baseLoss (c : Int) (r : PolicyRow) : Int :=
  loss c r.base r.truth * r.weight

def candidateLoss (c : Int) (r : PolicyRow) : Int :=
  loss c r.candidate r.truth * r.weight

-- D+: incumbent allows, candidate denies. D-: reverse.
def plusMass (r : PolicyRow) : Int :=
  if r.base && !r.candidate then r.weight else 0

def minusMass (r : PolicyRow) : Int :=
  if !r.base && r.candidate then r.weight else 0

def plusGood (r : PolicyRow) : Int :=
  if r.base && !r.candidate && !r.truth then r.weight else 0

def minusGood (r : PolicyRow) : Int :=
  if !r.base && r.candidate && r.truth then r.weight else 0

theorem agreement_zero (c : Int) (r : PolicyRow)
    (h : r.base = r.candidate) :
    baseLoss c r - candidateLoss c r = 0 := by
  simp [baseLoss, candidateLoss, h]

theorem disagreement_row (c : Int) (r : PolicyRow) :
    baseLoss c r - candidateLoss c r =
      (c + 1) * plusGood r - plusMass r +
      (c + 1) * minusGood r - c * minusMass r := by
  rcases r with ⟨b, e, y, w⟩
  cases b <;> cases e <;> cases y <;>
    simp [baseLoss, candidateLoss, loss, plusGood, minusGood,
      plusMass, minusMass, Int.add_mul] <;> omega

-- Exact numerator of normalized loss improvement. For a population of
-- nonnegative weights of total W > 0 and c >= 0, the common denominator
-- is (c+1)*W. No division or floating point is used in this theorem.
theorem disagreement_identity (c : Int) (rows : List PolicyRow) :
    total (baseLoss c) rows - total (candidateLoss c) rows =
      (c + 1) * total plusGood rows - total plusMass rows +
      (c + 1) * total minusGood rows - c * total minusMass rows := by
  induction rows with
  | nil => simp [total]
  | cons r rs ih =>
    simp only [total, Int.mul_add]
    have hr := disagreement_row c r
    omega

structure PredictionRow where
  truth : Bool
  teacher : Bool
  weight : Int

def goldMass (r : PredictionRow) : Int :=
  if r.truth then r.weight else 0

def teacherMass (r : PredictionRow) : Int :=
  if r.teacher then r.weight else 0

def residualPlus (r : PredictionRow) : Int :=
  if r.truth && !r.teacher then r.weight else 0

def residualMinus (r : PredictionRow) : Int :=
  if !r.truth && r.teacher then r.weight else 0

theorem residual_row (r : PredictionRow) :
    goldMass r = teacherMass r + residualPlus r - residualMinus r := by
  rcases r with ⟨y, t, w⟩
  cases y <;> cases t <;>
    simp [goldMass, teacherMass, residualPlus, residualMinus] <;> omega

-- Weighted population version of E[Y] = E[T] + E[Y-T].
-- Divide both sides by the same positive total weight externally.
theorem residual_identity (rows : List PredictionRow) :
    total goldMass rows =
      total teacherMass rows + total residualPlus rows -
      total residualMinus rows := by
  induction rows with
  | nil => simp [total]
  | cons r rs ih =>
    simp only [total]
    have hr := residual_row r
    omega

-- All probabilities below have one common positive scaling denominator.
-- Exact scaled numerators suffice for the deterministic inequalities.
theorem residual_bounds (q a b g ql qu al au bl bu : Int)
    (hq : ql ≤ q ∧ q ≤ qu) (ha : al ≤ a ∧ a ≤ au)
    (hb : bl ≤ b ∧ b ≤ bu) (h : g = q + a - b) :
    ql + al - bu ≤ g ∧ g ≤ qu + au - bl := by
  omega

theorem clip_bounds (l u x scale : Int)
    (hx : l ≤ x ∧ x ≤ u) (h0 : 0 ≤ x) (hs : x ≤ scale) :
    max 0 l ≤ x ∧ x ≤ min scale u := by
  exact ⟨Int.max_le.mpr ⟨h0, hx.1⟩, Int.le_min.mpr ⟨hs, hx.2⟩⟩

theorem intersect_bounds (l₁ u₁ l₂ u₂ x : Int)
    (h₁ : l₁ ≤ x ∧ x ≤ u₁) (h₂ : l₂ ≤ x ∧ x ≤ u₂) :
    max l₁ l₂ ≤ x ∧ x ≤ min u₁ u₂ := by
  exact ⟨Int.max_le.mpr ⟨h₁.1, h₂.1⟩,
    Int.le_min.mpr ⟨h₁.2, h₂.2⟩⟩

-- Correct signed propagation for nonnegative, uncertain disagreement mass.
def signedLower (ml mu dl : Int) : Int :=
  if 0 ≤ dl then ml * dl else mu * dl

def signedUpper (ml mu du : Int) : Int :=
  if 0 ≤ du then mu * du else ml * du

theorem signed_lower_le (ml mu m dl d : Int)
    (h0 : 0 ≤ ml) (hm₁ : ml ≤ m) (hm₂ : m ≤ mu)
    (hd : dl ≤ d) :
    signedLower ml mu dl ≤ m * d := by
  have hm0 : 0 ≤ m := Int.le_trans h0 hm₁
  by_cases h : 0 ≤ dl
  · rw [signedLower, if_pos h]
    exact Int.le_trans
      (Int.mul_le_mul_of_nonneg_right hm₁ h)
      (Int.mul_le_mul_of_nonneg_left hd hm0)
  · rw [signedLower, if_neg h]
    have hneg : dl ≤ 0 := by omega
    exact Int.le_trans
      (Int.mul_le_mul_of_nonpos_right hm₂ hneg)
      (Int.mul_le_mul_of_nonneg_left hd hm0)

theorem signed_upper_ge (ml mu m du d : Int)
    (h0 : 0 ≤ ml) (hm₁ : ml ≤ m) (hm₂ : m ≤ mu)
    (hd : d ≤ du) :
    m * d ≤ signedUpper ml mu du := by
  have hm0 : 0 ≤ m := Int.le_trans h0 hm₁
  by_cases h : 0 ≤ du
  · rw [signedUpper, if_pos h]
    exact Int.le_trans
      (Int.mul_le_mul_of_nonneg_left hd hm0)
      (Int.mul_le_mul_of_nonneg_right hm₂ h)
  · rw [signedUpper, if_neg h]
    have hneg : du ≤ 0 := by omega
    exact Int.le_trans
      (Int.mul_le_mul_of_nonneg_left hd hm0)
      (Int.mul_le_mul_of_nonpos_right hm₁ hneg)

structure Stratum where
  massLo : Int
  massHi : Int
  mass : Int
  gainLo : Int
  gainHi : Int
  gain : Int

def Valid (s : Stratum) : Prop :=
  0 ≤ s.massLo ∧ s.massLo ≤ s.mass ∧ s.mass ≤ s.massHi ∧
  s.gainLo ≤ s.gain ∧ s.gain ≤ s.gainHi

def exactGain (s : Stratum) : Int := s.mass * s.gain

def lowerGain (s : Stratum) : Int := signedLower s.massLo s.massHi s.gainLo

def upperGain (s : Stratum) : Int := signedUpper s.massLo s.massHi s.gainHi

theorem stratum_bounds (s : Stratum) (h : Valid s) :
    lowerGain s ≤ exactGain s ∧ exactGain s ≤ upperGain s := by
  rcases h with ⟨h0, hm₁, hm₂, hd₁, hd₂⟩
  exact ⟨signed_lower_le _ _ _ _ _ h0 hm₁ hm₂ hd₁,
    signed_upper_ge _ _ _ _ _ h0 hm₁ hm₂ hd₂⟩

def AllValid : List Stratum → Prop
  | [] => True
  | s :: ss => Valid s ∧ AllValid ss

-- Applies to any finite number of strata, including the two directions.
theorem aggregate_bounds (rows : List Stratum) (h : AllValid rows) :
    total lowerGain rows ≤ total exactGain rows ∧
    total exactGain rows ≤ total upperGain rows := by
  induction rows with
  | nil => simp [total]
  | cons s ss ih =>
    change Valid s ∧ AllValid ss at h
    have hs := stratum_bounds s h.1
    have ht := ih h.2
    exact ⟨Int.add_le_add hs.1 ht.1, Int.add_le_add hs.2 ht.2⟩

theorem promotion_sound (rows : List Stratum) (h : AllValid rows)
    (cert : 0 < total lowerGain rows) : 0 < total exactGain rows := by
  have hb := aggregate_bounds rows h
  omega

theorem rejection_sound (rows : List Stratum) (h : AllValid rows)
    (cert : total upperGain rows < 0) : total exactGain rows < 0 := by
  have hb := aggregate_bounds rows h
  omega

-- Cross-multiplication contract for positive-denominator gain normalization.
theorem positive_normalized_numerator (numerator denominator : Int)
    (hd : 0 < denominator) (hn : 0 < numerator) :
    0 < numerator * denominator := Int.mul_pos hn hd

-- Smoke witnesses with negative lower conditional gain and two directions.
example : signedLower 2 5 (-3) = -15 := by decide
example : signedUpper 2 5 (-1) = -2 := by decide
example : signedLower 2 5 3 = 6 := by decide
example : signedUpper 2 5 4 = 20 := by decide

#print axioms disagreement_identity
#print axioms residual_identity
#print axioms residual_bounds
#print axioms aggregate_bounds
#print axioms promotion_sound
#print axioms rejection_sound

end KC12
