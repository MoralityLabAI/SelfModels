/- KC16: exact finite-horizon behavioral equivalence.
Compile after KC13SubsetSum.lean and KC15Cone.lean. -/
namespace KC16

def Equivalent (A : List Nat) (Q : Nat → Prop) : Nat → Nat → Nat → Prop
  | 0, m, n => KC15.AgreeOn Q m n
  | k + 1, m, n => KC15.AgreeOn Q m n ∧
      ∀ a, a ∈ A → Equivalent A Q k (KC15.advance a m) (KC15.advance a n)

theorem cone_refines_behavior (A : List Nat) (Q : Nat → Prop)
    (k m n : Nat) (h : KC15.AgreeOn (KC15.Cone A Q k) m n) :
    Equivalent A Q k m n := by
  induction k generalizing m n with
  | zero => exact h
  | succ k ih =>
    constructor
    · intro t ht
      exact h t (KC15.cone_mono A Q 0 (k+1) t (by omega) ht)
    · intro a ha
      exact ih _ _ (KC15.step_agree A Q k a m n ha h)

-- Exact semantics: every permitted continuation, including length zero.
theorem behavior_sound (A : List Nat) (Q : Nat → Prop)
    (k m n : Nat) (h : Equivalent A Q k m n) :
    ∀ steps : List Nat, steps.length ≤ k →
      (∀ a, a ∈ steps → a ∈ A) →
      KC15.AgreeOn Q (KC15.run steps m) (KC15.run steps n) := by
  induction k generalizing m n with
  | zero =>
    intro steps hd hs
    cases steps with
    | nil => exact h
    | cons a as => simp at hd
  | succ k ih =>
    intro steps hd hs
    cases steps with
    | nil => exact h.1
    | cons a as =>
      have ha : a ∈ A := hs a (by simp)
      have ht : ∀ b, b ∈ as → b ∈ A := by
        intro b hb
        exact hs b (by simp [hb])
      have hl : as.length ≤ k := by simp at hd; omega
      exact ih _ _ (h.2 a ha) as hl ht

theorem behavior_complete (A : List Nat) (Q : Nat → Prop)
    (k m n : Nat)
    (h : ∀ steps : List Nat, steps.length ≤ k →
      (∀ a, a ∈ steps → a ∈ A) →
      KC15.AgreeOn Q (KC15.run steps m) (KC15.run steps n)) :
    Equivalent A Q k m n := by
  induction k generalizing m n with
  | zero =>
    exact h [] (by simp) (by simp)
  | succ k ih =>
    constructor
    · exact h [] (by simp) (by simp)
    · intro a ha
      apply ih
      intro steps hd hs
      have hl : (a :: steps).length ≤ k+1 := by simp; omega
      have ht : ∀ b, b ∈ a :: steps → b ∈ A := by
        intro b hb
        simp only [List.mem_cons] at hb
        rcases hb with he | hm
        · simpa [he] using ha
        · exact hs b hm
      exact h (a :: steps) hl ht

theorem behavior_iff (A : List Nat) (Q : Nat → Prop) (k m n : Nat) :
    Equivalent A Q k m n ↔
      ∀ steps : List Nat, steps.length ≤ k →
      (∀ a, a ∈ steps → a ∈ A) →
      KC15.AgreeOn Q (KC15.run steps m) (KC15.run steps n) :=
  ⟨behavior_sound A Q k m n, behavior_complete A Q k m n⟩

-- Any exact deterministic encoding with horizon-indexed state codes
-- must refine behavioral equivalence. This is the lower-bound argument
-- for the number of distinct states of a finite behavioral quotient.
theorem encoding_refines_behavior (A : List Nat) (Q : Nat → Prop)
    (code : Nat → Nat → Nat)
    (hout : ∀ k m n, code k m = code k n → KC15.AgreeOn Q m n)
    (hstep : ∀ k a m n, a ∈ A → code (k+1) m = code (k+1) n →
      code k (KC15.advance a m) = code k (KC15.advance a n))
    (k m n : Nat) (h : code k m = code k n) :
    Equivalent A Q k m n := by
  induction k generalizing m n with
  | zero => exact hout 0 m n h
  | succ k ih =>
    exact ⟨hout (k+1) m n h, fun a ha => ih _ _ (hstep k a m n ha h)⟩

-- Strict refinement on attainable subset-sum support masks.
def singleQ (t : Nat) : Prop := t = 2

theorem strict_behavior :
    Equivalent [1] singleQ 1 (KC13.support [2]) (KC13.support [1,2]) := by
  constructor
  · intro t ht
    have he : t = 2 := ht
    subst t
    decide
  · intro a ha
    have he : a = 1 := by simpa using ha
    subst a
    intro t ht
    have he : t = 2 := ht
    subst t
    decide

theorem strict_cone :
    ¬ KC15.AgreeOn (KC15.Cone [1] singleQ 1)
      (KC13.support [2]) (KC13.support [1,2]) := by
  intro h
  have hc : KC15.Cone [1] singleQ 1 1 :=
    Or.inr ⟨1, by simp, by change (1 + 1 : Nat) = 2; rfl⟩
  have he := h 1 hc
  have hn : (KC13.support [2]).testBit 1 ≠
      (KC13.support [1,2]).testBit 1 := by decide
  exact hn he

#print axioms cone_refines_behavior
#print axioms behavior_iff
#print axioms encoding_refines_behavior
#print axioms strict_behavior
#print axioms strict_cone

end KC16
