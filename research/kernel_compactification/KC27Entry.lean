/- KC27: universal finite-depth entry into an already verified region.
Compile after KC25Halting and KC26Switched. -/
namespace KC27

def checkEntry (next : Nat → List Nat) (s : List Nat) : Nat → Nat → Bool
  | 0, x => decide (x ∈ s)
  | n+1, x => (next x).all (fun y => checkEntry next s n y)

inductive Steps (next : Nat → List Nat) : Nat → Nat → Nat → Prop
  | zero (x : Nat) : Steps next 0 x x
  | step {n x y z : Nat} : y ∈ next x → Steps next n y z → Steps next (n+1) x z

theorem entry_sound (next : Nat → List Nat) (s : List Nat)
    (n x z : Nat) (h : checkEntry next s n x = true)
    (hs : Steps next n x z) : z ∈ s := by
  induction hs with
  | zero x => exact of_decide_eq_true h
  | step hy hr ih => exact ih (List.all_eq_true.mp h _ hy)

theorem entry_then_invariant (next : Nat → List Nat) (o : Nat → Nat)
    (s : List Nat) (label n x z y : Nat)
    (hc : KC26.checkInvariant next o s label = true)
    (he : checkEntry next s n x = true)
    (hs : Steps next n x z) (hy : KC26.Reach next z y) :
    o y = label :=
  KC26.checked_invariant next o s label hc z y
    (entry_sound next s n x z he hs) hy

-- A certificate can be reused across all implementations whose edges
-- lie within the verified abstract relation.
theorem steps_mono (actual abs : Nat → List Nat) (n x y : Nat)
    (hsub : ∀ a b, b ∈ actual a → b ∈ abs a)
    (h : Steps actual n x y) : Steps abs n x y := by
  induction h with
  | zero x => exact Steps.zero x
  | step hm hr ih => exact Steps.step (hsub _ _ hm) ih

theorem robust_entry (actual abs : Nat → List Nat) (o : Nat → Nat)
    (s : List Nat) (label n x z y : Nat)
    (hsub : ∀ a b, b ∈ actual a → b ∈ abs a)
    (hc : KC26.checkInvariant abs o s label = true)
    (he : checkEntry abs s n x = true)
    (hs : Steps actual n x z) (hy : KC26.Reach actual z y) :
    o y = label :=
  entry_then_invariant abs o s label n x z y hc he
    (steps_mono actual abs n x z hsub hs)
    (KC26.reach_mono actual abs z y hsub hy)

def nextSmall (x : Nat) : List Nat := [(x+12)/2, (x+10)/2]
def stableSmall : List Nat := [8,9,10,11,12,13,14,15]
def obsSmall (x : Nat) := if x < 8 then 0 else 1

example : KC26.checkInvariant nextSmall obsSmall stableSmall 1 = true := by decide
example : checkEntry nextSmall stableSmall 3 0 = true := by decide
theorem small_receipt (z y : Nat) (h : Steps nextSmall 3 0 z)
    (hy : KC26.Reach nextSmall z y) : obsSmall y = 1 :=
  entry_then_invariant nextSmall obsSmall stableSmall 1 3 0 z y
    (by decide) (by decide) h hy

#print axioms entry_sound
#print axioms robust_entry
#print axioms small_receipt
end KC27
