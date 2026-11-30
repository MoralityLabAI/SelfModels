/- KC19: OR-linear transition identification.
Compile after KC13SubsetSum.lean and KC15Cone.lean.
The matrix is represented by its per-output Boolean dependency predicate.
-/
namespace KC19

def IsUnionLinear (f : Nat → Nat) : Prop :=
  f 0 = 0 ∧ ∀ x y, f (x ||| y) = f x ||| f y

def shiftOp (a m : Nat) : Nat := m ||| (m <<< a)

theorem shift_zero (a : Nat) : shiftOp a 0 = 0 := by
  simp [shiftOp]

theorem shift_union (a x y : Nat) :
    shiftOp a (x ||| y) = shiftOp a x ||| shiftOp a y := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [shiftOp, Nat.testBit_or, Nat.testBit_shiftLeft]
  cases x.testBit i <;> cases y.testBit i <;>
    cases (decide (i ≥ a)) <;>
    cases x.testBit (i-a) <;> cases y.testBit (i-a) <;> rfl

theorem shift_linear (a : Nat) : IsUnionLinear (shiftOp a) :=
  ⟨shift_zero a, shift_union a⟩

-- A finite mask built from its nonzero singleton bits.
def unionAll : List Nat → Nat
  | [] => 0
  | x :: xs => x ||| unionAll xs

theorem linear_agrees_on_unions (f g : Nat → Nat)
    (hf : IsUnionLinear f) (hg : IsUnionLinear g)
    (xs : List Nat) (h : ∀ x, x ∈ xs → f x = g x) :
    f (unionAll xs) = g (unionAll xs) := by
  induction xs with
  | nil => exact hf.1.trans hg.1.symm
  | cons x xs ih =>
    have hx : f x = g x := h x (by simp)
    have ht : ∀ y, y ∈ xs → f y = g y := by
      intro y hy
      exact h y (by simp [hy])
    simp only [unionAll, hf.2, hg.2, hx, ih ht]

-- This formulation is intentionally conditional on an explicit basis
-- decomposition. It does not claim a theorem for arbitrary black boxes.
theorem basis_certificate (f g : Nat → Nat)
    (hf : IsUnionLinear f) (hg : IsUnionLinear g)
    (m : Nat) (xs : List Nat)
    (hm : m = unionAll xs)
    (h : ∀ x, x ∈ xs → f x = g x) : f m = g m := by
  rw [hm]
  exact linear_agrees_on_unions f g hf hg xs h

#print axioms shift_linear
#print axioms linear_agrees_on_unions
#print axioms basis_certificate

end KC19
