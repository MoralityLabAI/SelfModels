/- KC15: finite-horizon policy-relative support projection.
Compile after KC13SubsetSum.lean. Exact Boolean semantics, no numerical assumptions. -/
namespace KC15

def Cone (A : List Nat) (Q : Nat → Prop) : Nat → Nat → Prop
  | 0, t => Q t
  | k + 1, t => Cone A Q k t ∨
      ∃ a, a ∈ A ∧ Cone A Q k (t + a)

def AgreeOn (P : Nat → Prop) (m n : Nat) : Prop :=
  ∀ t, P t → m.testBit t = n.testBit t

def advance (a m : Nat) : Nat := m ||| (m <<< a)

theorem cone_mono (A : List Nat) (Q : Nat → Prop) (k d t : Nat)
    (hkd : k ≤ d) (h : Cone A Q k t) : Cone A Q d t := by
  induction d with
  | zero =>
    have hk : k = 0 := by omega
    simpa [hk] using h
  | succ d ih =>
    by_cases hk : k = d + 1
    · simpa [hk] using h
    · have hd : k ≤ d := by omega
      exact Or.inl (ih hd)

theorem step_agree (A : List Nat) (Q : Nat → Prop) (k a m n : Nat)
    (ha : a ∈ A) (h : AgreeOn (Cone A Q (k + 1)) m n) :
    AgreeOn (Cone A Q k) (advance a m) (advance a n) := by
  intro t ht
  have h0 : m.testBit t = n.testBit t := h t (Or.inl ht)
  by_cases hle : a ≤ t
  · have hp : Cone A Q k (t - a + a) := by
      simpa only [Nat.sub_add_cancel hle] using ht
    have h1 : m.testBit (t-a) = n.testBit (t-a) :=
      h (t-a) (Or.inr ⟨a, ha, hp⟩)
    simp only [advance, Nat.testBit_or, Nat.testBit_shiftLeft, h0, h1]
  · simp [advance, hle, h0]

def run : List Nat → Nat → Nat
  | [], m => m
  | a :: as, m => run as (advance a m)

theorem run_agree (A : List Nat) (Q : Nat → Prop) (steps : List Nat)
    (m n : Nat) (hsteps : ∀ a, a ∈ steps → a ∈ A)
    (h : AgreeOn (Cone A Q steps.length) m n) :
    AgreeOn Q (run steps m) (run steps n) := by
  induction steps generalizing m n with
  | nil => exact h
  | cons a as ih =>
    have ha : a ∈ A := hsteps a (by simp)
    have ht : ∀ b, b ∈ as → b ∈ A := by
      intro b hb
      exact hsteps b (by simp [hb])
    have hn : AgreeOn (Cone A Q as.length) (advance a m) (advance a n) :=
      step_agree A Q as.length a m n ha h
    exact ih (advance a m) (advance a n) ht hn

theorem bounded_run_agree (A : List Nat) (Q : Nat → Prop) (steps : List Nat)
    (d m n : Nat) (hd : steps.length ≤ d)
    (hsteps : ∀ a, a ∈ steps → a ∈ A)
    (h : AgreeOn (Cone A Q d) m n) :
    AgreeOn Q (run steps m) (run steps n) := by
  apply run_agree A Q steps m n hsteps
  intro t ht
  exact h t (cone_mono A Q steps.length d t hd ht)

def addWeights : List Nat → List Nat → List Nat
  | [], xs => xs
  | a :: as, xs => addWeights as (a :: xs)

theorem run_support (steps xs : List Nat) :
    run steps (KC13.support xs) = KC13.support (addWeights steps xs) := by
  induction steps generalizing xs with
  | nil => rfl
  | cons a as ih => exact ih (a :: xs)

theorem reachable_after_agree (A : List Nat) (Q : Nat → Prop)
    (steps xs ys : List Nat) (d : Nat)
    (hd : steps.length ≤ d) (hsteps : ∀ a, a ∈ steps → a ∈ A)
    (h : AgreeOn (Cone A Q d) (KC13.support xs) (KC13.support ys))
    (t : Nat) (ht : Q t) :
    KC13.reachable (addWeights steps xs) t =
      KC13.reachable (addWeights steps ys) t := by
  have he := bounded_run_agree A Q steps d (KC13.support xs)
    (KC13.support ys) hd hsteps h t ht
  rw [run_support, run_support, KC13.support_correct, KC13.support_correct] at he
  exact he

-- A fixed-query quotient need not be stable under extension, even
-- when both underlying masks come from actual subset-sum lists.
example : KC13.reachable [] 2 = KC13.reachable [1] 2 := by decide
example : KC13.reachable [1] 2 ≠ KC13.reachable [1,1] 2 := by decide

#print axioms cone_mono
#print axioms step_agree
#print axioms run_agree
#print axioms bounded_run_agree
#print axioms run_support
#print axioms reachable_after_agree
end KC15
