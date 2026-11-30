/- KC21: low-weight probe sufficiency under recursive finite-difference degree.
This theorem uses the degree premise explicitly. It does not infer a degree
bound for an arbitrary black-box function from a finite probe record.
-/
namespace KC21Degree

def weight : List Bool → Nat
  | [] => 0
  | false :: xs => weight xs
  | true :: xs => weight xs + 1

def restrictFalse (f : List Bool → Bool) (xs : List Bool) : Bool :=
  f (false :: xs)

def derivative (f : List Bool → Bool) (xs : List Bool) : Bool :=
  f (false :: xs) ^^ f (true :: xs)

def HasDegree : Nat → Nat → (List Bool → Bool) → Prop
  | 0, _, _ => True
  | n+1, 0, f => HasDegree n 0 (restrictFalse f) ∧
      ∀ xs, f (false :: xs) = f (true :: xs)
  | n+1, d+1, f => HasDegree n (d+1) (restrictFalse f) ∧
      HasDegree n d (derivative f)

theorem low_probes_sound (n d : Nat) (f g : List Bool → Bool)
    (hf : HasDegree n d f) (hg : HasDegree n d g)
    (h : ∀ xs, xs.length = n → weight xs ≤ d → f xs = g xs) :
    ∀ xs, xs.length = n → f xs = g xs := by
  induction n generalizing d f g with
  | zero =>
    intro xs hx
    cases xs with
    | nil => exact h [] rfl (by simp [weight])
    | cons b xs => simp at hx
  | succ n ih =>
    cases d with
    | zero =>
      change HasDegree n 0 (restrictFalse f) ∧
        (∀ xs, f (false :: xs) = f (true :: xs)) at hf
      change HasDegree n 0 (restrictFalse g) ∧
        (∀ xs, g (false :: xs) = g (true :: xs)) at hg
      have hl := ih 0 (restrictFalse f) (restrictFalse g) hf.1 hg.1
        (by
          intro xs hx hw
          exact h (false :: xs) (by simp [hx]) (by simpa [weight] using hw))
      intro xs hx
      cases xs with
      | nil => simp at hx
      | cons b xs =>
        have ht : xs.length = n := by simpa using hx
        have he : f (false :: xs) = g (false :: xs) := hl xs ht
        cases b with
        | false => exact he
        | true => exact (hf.2 xs).symm.trans (he.trans (hg.2 xs))
    | succ d =>
      change HasDegree n (d+1) (restrictFalse f) ∧ HasDegree n d (derivative f) at hf
      change HasDegree n (d+1) (restrictFalse g) ∧ HasDegree n d (derivative g) at hg
      have hl := ih (d+1) (restrictFalse f) (restrictFalse g) hf.1 hg.1
        (by
          intro xs hx hw
          exact h (false :: xs) (by simp [hx]) (by simpa [weight] using hw))
      have hd := ih d (derivative f) (derivative g) hf.2 hg.2
        (by
          intro xs hx hw
          have h0 := h (false :: xs) (by simp [hx])
            (by simp only [weight]; omega)
          have h1 := h (true :: xs) (by simp [hx])
            (by simp only [weight]; omega)
          simp [derivative, h0, h1])
      intro xs hx
      cases xs with
      | nil => simp at hx
      | cons b xs =>
        have ht : xs.length = n := by simpa using hx
        have he : f (false :: xs) = g (false :: xs) := hl xs ht
        cases b with
        | false => exact he
        | true =>
          have hr := hd xs ht
          change (f (false :: xs) ^^ f (true :: xs)) =
            (g (false :: xs) ^^ g (true :: xs)) at hr
          rw [he] at hr
          exact Bool.xor_right_inj.mp hr

#print axioms low_probes_sound
end KC21Degree
