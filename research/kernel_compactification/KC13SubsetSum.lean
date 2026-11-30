import Lean

/-! Exact bounded subset-sum proof compactification (Lean 4.19.0 core).
The specification is the unchanged KC11 inclusion/exclusion recurrence.
The support mask checker is exact; the witness checker is sound.
No native_decide, sorry, external solver or new axioms. -/
set_option maxRecDepth 65536
set_option maxHeartbeats 0

namespace KC13

def reachable : List Nat → Nat → Bool
  | [], t => t == 0
  | a :: as, t => reachable as t || (if a ≤ t then reachable as (t - a) else false)

/-- Bit t denotes the existence of a subset of sum t. -/
def support : List Nat → Nat
  | [] => 1
  | a :: as =>
    let s := support as
    s ||| (s <<< a)

/-- Exact semantic correspondence, for arbitrary natural weights and targets. -/
theorem support_correct (xs : List Nat) (t : Nat) :
    (support xs).testBit t = reachable xs t := by
  induction xs generalizing t with
  | nil =>
    cases t with
    | zero => rfl
    | succ k => simp [support, reachable, Nat.testBit_succ]
  | cons a as ih =>
    simp only [support, reachable, Nat.testBit_or, Nat.testBit_shiftLeft, ih]
    by_cases h : a ≤ t
    · simp [h]
    · simp [h]

/-- A certificate fixes the subset by one Boolean per input position. -/
def witnessCheck : List Nat → List Bool → Nat → Bool
  | [], [], t => t == 0
  | a :: as, b :: bs, t =>
    if b then
      if a ≤ t then witnessCheck as bs (t - a) else false
    else witnessCheck as bs t
  | _, _, _ => false

theorem witness_sound (xs : List Nat) (bs : List Bool) (t : Nat)
    (h : witnessCheck xs bs t = true) : reachable xs t = true := by
  induction xs generalizing bs t with
  | nil =>
    cases bs with
    | nil => simpa [witnessCheck, reachable] using h
    | cons b bs => simp [witnessCheck] at h
  | cons a as ih =>
    cases bs with
    | nil => simp [witnessCheck] at h
    | cons b bs =>
      cases b with
      | false =>
        have hw : witnessCheck as bs t = true := by
          simpa [witnessCheck] using h
        have hr := ih bs t hw
        simp [reachable, hr]
      | true =>
        by_cases ha : a ≤ t
        · have hw : witnessCheck as bs (t-a) = true := by
            simpa [witnessCheck, ha] using h
          have hr := ih bs (t-a) hw
          simp [reachable, ha, hr]
        · simp [witnessCheck, ha] at h

/-- An explicit exact-support certificate also establishes a negative label.
Equality of the claimed mask is checked, not trusted. -/
theorem mask_sound (xs : List Nat) (t mask : Nat) (b : Bool)
    (hm : support xs = mask) (hb : mask.testBit t = b) :
    reachable xs t = b := by
  rw [← support_correct xs t, hm]
  exact hb

example : reachable [2, 3, 7] 5 = true :=
  witness_sound [2, 3, 7] [true, true, false] 5 (by decide)

example : reachable [2, 3, 7] 6 = false :=
  mask_sound [2, 3, 7] 6 5805 false (by decide) (by decide)

-- Corruption controls: wrong length, wrong subset, altered exact support.
example : witnessCheck [2, 3, 7] [true, true] 5 = false := by decide
example : witnessCheck [2, 3, 7] [true, false, true] 5 = false := by decide
example : support [2, 3, 7] ≠ 5804 := by decide

#print axioms support_correct
#print axioms witness_sound
#print axioms mask_sound

end KC13
