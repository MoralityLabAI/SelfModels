import Lean

/- KC20 finite-domain program verification. No native_decide or external solver. -/
set_option maxRecDepth 65536
set_option maxHeartbeats 0

namespace KC20

inductive Instr where
  | orL1 | orL2 | orR1 | xorL1 | xorR2
  | andL1 | andR1 | shL1 | shR2 | rotL1 | rotL2
  | invert | evenMask

def mask (w : Nat) : Nat := 2^w - 1

def applyInstr (w : Nat) (i : Instr) (x : Nat) : Nat :=
  (match i with
  | .orL1 => x ||| (x <<< 1)
  | .orL2 => x ||| (x <<< 2)
  | .orR1 => x ||| (x >>> 1)
  | .xorL1 => x ^^^ (x <<< 1)
  | .xorR2 => x ^^^ (x >>> 2)
  | .andL1 => x &&& (x <<< 1)
  | .andR1 => x &&& (x >>> 1)
  | .shL1 => x <<< 1
  | .shR2 => x >>> 2
  | .rotL1 => (x <<< 1) ||| (x >>> (w-1))
  | .rotL2 => (x <<< 2) ||| (x >>> (w-2))
  | .invert => x ^^^ mask w
  | .evenMask => x &&& 85) &&& mask w

def execute (w : Nat) : List Instr → Nat → Nat
  | [], x => x
  | i :: is, x => execute w is (applyInstr w i x)

def increment (w x : Nat) : Nat := (x+1) &&& mask w

def conjunction (w x : Nat) : Nat :=
  if (x &&& 3) = 3 then mask w else 0

def checkFinite (w : Nat) (f g : Nat → Nat) : Bool :=
  (List.range (2^w)).all (fun x => f x == g x)

theorem finite_check_sound (w : Nat) (f g : Nat → Nat)
    (h : checkFinite w f g = true) (x : Nat) (hx : x < 2^w) :
    f x = g x := by
  unfold checkFinite at h
  have hm : x ∈ List.range (2^w) := List.mem_range.mpr hx
  have he := List.all_eq_true.mp h x hm
  exact beq_iff_eq.mp he

theorem finite_check_complete (w : Nat) (f g : Nat → Nat)
    (h : ∀ x, x < 2^w → f x = g x) :
    checkFinite w f g = true := by
  unfold checkFinite
  apply List.all_eq_true.mpr
  intro x hx
  rw [h x (List.mem_range.mp hx)]
  simp

#print axioms finite_check_sound
#print axioms finite_check_complete

end KC20
