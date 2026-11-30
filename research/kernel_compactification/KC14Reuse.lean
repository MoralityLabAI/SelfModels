/- KC14: exact reuse of KC13 support certificates.
This source is checked after KC13SubsetSum.lean in the same Lean module.
-/
namespace KC14

def extend (prefix : List Nat) (mask : Nat) : Nat :=
  match prefix with
  | [] => mask
  | a :: as =>
    let s := extend as mask
    s ||| (s <<< a)

theorem extend_correct (prefix suffix : List Nat) :
    KC13.support (prefix ++ suffix) =
      extend prefix (KC13.support suffix) := by
  induction prefix with
  | nil => rfl
  | cons a as ih =>
    simp only [List.cons_append, KC13.support, extend, ih]

theorem transport_support (prefix suffix : List Nat) (m n : Nat)
    (h : KC13.support suffix = m)
    (hstep : extend prefix m = n) :
    KC13.support (prefix ++ suffix) = n := by
  rw [extend_correct, h]
  exact hstep

theorem prepend_support (a : Nat) (suffix : List Nat) (m n : Nat)
    (h : KC13.support suffix = m)
    (hstep : (m ||| (m <<< a)) = n) :
    KC13.support (a :: suffix) = n := by
  simp only [KC13.support, h]
  exact hstep

theorem equal_support_queries (xs ys : List Nat)
    (h : KC13.support xs = KC13.support ys) (t : Nat) :
    KC13.reachable xs t = KC13.reachable ys t := by
  rw [← KC13.support_correct xs t, ← KC13.support_correct ys t, h]

theorem reuse_query (xs : List Nat) (m t : Nat) (b : Bool)
    (h : KC13.support xs = m) (hb : m.testBit t = b) :
    KC13.reachable xs t = b :=
  KC13.mask_sound xs t m b h hb

example : KC13.support [2, 3, 7] = 5805 :=
  prepend_support 2 [3, 7] 1161 5805 (by decide) (by decide)

example : extend [2] 1161 ≠ 5804 := by decide

#print axioms extend_correct
#print axioms transport_support
#print axioms prepend_support
#print axioms equal_support_queries
#print axioms reuse_query
end KC14
