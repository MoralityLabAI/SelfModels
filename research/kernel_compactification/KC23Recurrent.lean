/- KC23: transport source equivalence through recurrent depth.
Compile after KC20Finite and KC21Polynomial. -/
namespace KC23

def Preserves (w : Nat) (f : Nat → Nat) : Prop :=
  ∀ x, x < 2^w → f x < 2^w

def Agree (w : Nat) (f g : Nat → Nat) : Prop :=
  ∀ x, x < 2^w → f x = g x

theorem mask_lt (w : Nat) : KC20.mask w < 2^w := by
  unfold KC20.mask
  have hp : 0 < 2^w := Nat.two_pow_pos w
  omega

theorem instr_preserves (w : Nat) (i : KC20.Instr) (x : Nat) :
    KC20.applyInstr w i x < 2^w := by
  cases i <;> unfold KC20.applyInstr <;>
    exact Nat.lt_of_le_of_lt Nat.and_le_right (mask_lt w)

theorem program_preserves (w : Nat) (p : List KC20.Instr) :
    Preserves w (KC20.execute w p) := by
  intro x hx
  induction p generalizing x with
  | nil => exact hx
  | cons i is ih =>
    exact ih (KC20.applyInstr w i x) (instr_preserves w i x)

def iterate (f : Nat → Nat) : Nat → Nat → Nat
  | 0, x => x
  | n+1, x => iterate f n (f x)

theorem iterate_preserves (w : Nat) (f : Nat → Nat)
    (hf : Preserves w f) (n : Nat) :
    Preserves w (iterate f n) := by
  intro x hx
  induction n generalizing x with
  | zero => exact hx
  | succ n ih => exact ih (f x) (hf x hx)

theorem compose_agree (w : Nat) (f f' g g' : Nat → Nat)
    (hf : Preserves w f) (he : Agree w f f') (hg : Agree w g g') :
    Agree w (fun x => g (f x)) (fun x => g' (f' x)) := by
  intro x hx
  calc
    g (f x) = g' (f x) := hg _ (hf _ hx)
    _ = g' (f' x) := by rw [he x hx]

theorem iterate_agree (w : Nat) (f g : Nat → Nat)
    (hf : Preserves w f) (h : Agree w f g) (n : Nat) :
    Agree w (iterate f n) (iterate g n) := by
  intro x hx
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    change iterate f n (f x) = iterate g n (g x)
    calc
      iterate f n (f x) = iterate g n (f x) := ih _ (hf _ hx)
      _ = iterate g n (g x) := by rw [h x hx]

theorem execute_append (w : Nat) (p q : List KC20.Instr) (x : Nat) :
    KC20.execute w (p ++ q) x = KC20.execute w q (KC20.execute w p x) := by
  induction p generalizing x with
  | nil => rfl
  | cons i is ih => exact ih (KC20.applyInstr w i x)

def repeated (p : List KC20.Instr) : Nat → List KC20.Instr
  | 0 => []
  | n+1 => p ++ repeated p n

theorem repeated_exec (w : Nat) (p : List KC20.Instr) (n x : Nat) :
    KC20.execute w (repeated p n) x = iterate (KC20.execute w p) n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    simp only [repeated, execute_append, iterate, ih]

-- Certificate cost is paid for one block. The theorem is universal in n.
theorem repeat_checked (w : Nat) (p q : List KC20.Instr)
    (h : KC21.programCheck w p q = true) (n x : Nat) (hx : x < 2^w) :
    KC20.execute w (repeated p n) x = KC20.execute w (repeated q n) x := by
  rw [repeated_exec, repeated_exec]
  exact iterate_agree w _ _ (program_preserves w p)
    (fun x hx => KC21.program_check_sound w p q h x hx) n x hx

-- A sequence of independently verified heterogeneous blocks.
def runBlocks (w : Nat) : List (List KC20.Instr) → Nat → Nat
  | [], x => x
  | p :: ps, x => runBlocks w ps (KC20.execute w p x)

def checkBlocks (w : Nat) : List (List KC20.Instr) → List (List KC20.Instr) → Bool
  | [], [] => true
  | p :: ps, q :: qs => KC21.programCheck w p q && checkBlocks w ps qs
  | _, _ => false

theorem blocks_checked (w : Nat) (ps qs : List (List KC20.Instr))
    (h : checkBlocks w ps qs = true) :
    Agree w (runBlocks w ps) (runBlocks w qs) := by
  induction ps generalizing qs with
  | nil =>
    cases qs with
    | nil => intro x hx; rfl
    | cons q qs => simp [checkBlocks] at h
  | cons p ps ih =>
    cases qs with
    | nil => simp [checkBlocks] at h
    | cons q qs =>
      have hh : KC21.programCheck w p q = true ∧ checkBlocks w ps qs = true :=
        Bool.and_eq_true_iff.mp h
      exact compose_agree w (KC20.execute w p) (KC20.execute w q)
        (runBlocks w ps) (runBlocks w qs) (program_preserves w p)
        (fun x hx => KC21.program_check_sound w p q hh.1 x hx) (ih qs hh.2)

#print axioms program_preserves
#print axioms iterate_agree
#print axioms repeat_checked
#print axioms blocks_checked
end KC23
