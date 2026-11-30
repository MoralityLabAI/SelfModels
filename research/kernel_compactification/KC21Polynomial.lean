/- KC21: compositional Boolean polynomial normalization.
Compile after KC20Finite.lean. A monomial is a bit mask of variables.
A polynomial is a sorted parity list of monomials.
-/
namespace KC21

def mono (m x : Nat) : Bool := (m &&& x) == m

theorem mono_true (m x : Nat) :
    mono m x = true ↔ ∀ i, m.testBit i = true → x.testBit i = true := by
  constructor
  · intro h i hi
    have hm : m &&& x = m := beq_iff_eq.mp h
    have he := congrArg (fun n : Nat => n.testBit i) hm
    simpa [Nat.testBit_and, hi] using he
  · intro h
    unfold mono
    apply beq_iff_eq.mpr
    apply Nat.eq_of_testBit_eq
    intro i
    cases hi : m.testBit i with
    | false => simp [hi]
    | true => simp [hi, h i hi]

theorem mono_union (u v x : Nat) :
    mono (u ||| v) x = (mono u x && mono v x) := by
  apply Bool.eq_iff_iff.mpr
  change mono (u ||| v) x = true ↔ (mono u x && mono v x) = true
  simp only [Bool.and_eq_true_iff, mono_true, Nat.testBit_or, Bool.or_eq_true_iff]
  constructor
  · intro h
    exact ⟨fun i hi => h i (Or.inl hi), fun i hi => h i (Or.inr hi)⟩
  · intro h i hi
    exact hi.elim (h.1 i) (h.2 i)

theorem mono_var (i x : Nat) : mono (2^i) x = x.testBit i := by
  apply Bool.eq_iff_iff.mpr
  change mono (2^i) x = true ↔ x.testBit i = true
  rw [mono_true]
  constructor
  · intro h
    exact h i (Nat.testBit_two_pow_self (n := i))
  · intro h j hj
    have he : i = j := by simpa [Nat.testBit_two_pow] using hj
    simpa [← he] using h

def peval : List Nat → Nat → Bool
  | [], _ => false
  | m :: ms, x => mono m x ^^ peval ms x

-- Toggle one coefficient in a sorted monomial list. The evaluation lemma
-- holds even without a sortedness premise.
def toggle (m : Nat) : List Nat → List Nat
  | [] => [m]
  | a :: as => if m = a then as
      else if m < a then m :: a :: as
      else a :: toggle m as

theorem eval_toggle (m : Nat) (p : List Nat) (x : Nat) :
    peval (toggle m p) x = (mono m x ^^ peval p x) := by
  induction p with
  | nil => simp [toggle, peval]
  | cons a as ih =>
    by_cases he : m = a
    · subst a
      cases hm : mono m x <;> cases hr : peval as x <;>
        simp [toggle, peval, hm, hr]
    · by_cases hl : m < a
      · simp [toggle, he, hl, peval]
      · simp [toggle, he, hl, peval, ih, Bool.xor_left_comm]

def padd : List Nat → List Nat → List Nat
  | [], q => q
  | a :: as, q => toggle a (padd as q)

theorem eval_add (p q : List Nat) (x : Nat) :
    peval (padd p q) x = (peval p x ^^ peval q x) := by
  induction p with
  | nil => simp [padd, peval]
  | cons a as ih => simp [padd, peval, eval_toggle, ih, Bool.xor_assoc]

def mulTerm (m : Nat) : List Nat → List Nat
  | [] => []
  | a :: as => toggle (m ||| a) (mulTerm m as)

theorem eval_term (m : Nat) (p : List Nat) (x : Nat) :
    peval (mulTerm m p) x = (mono m x && peval p x) := by
  induction p with
  | nil => simp [mulTerm, peval]
  | cons a as ih =>
    simp [mulTerm, peval, eval_toggle, mono_union, ih, Bool.and_xor_distrib_left]

def pmul : List Nat → List Nat → List Nat
  | [], _ => []
  | a :: as, q => padd (mulTerm a q) (pmul as q)

theorem eval_mul (p q : List Nat) (x : Nat) :
    peval (pmul p q) x = (peval p x && peval q x) := by
  induction p with
  | nil => simp [pmul, peval]
  | cons a as ih =>
    simp [pmul, peval, eval_add, eval_term, ih, Bool.and_xor_distrib_right]

inductive Expr where
  | zero | one | var (i : Nat)
  | xorE (a b : Expr) | andE (a b : Expr) | orE (a b : Expr)
  | negE (a : Expr)

def evalExpr : Expr → Nat → Bool
  | .zero, _ => false
  | .one, _ => true
  | .var i, x => x.testBit i
  | .xorE a b, x => evalExpr a x ^^ evalExpr b x
  | .andE a b, x => evalExpr a x && evalExpr b x
  | .orE a b, x => evalExpr a x || evalExpr b x
  | .negE a, x => !(evalExpr a x)

def normalize : Expr → List Nat
  | .zero => []
  | .one => [0]
  | .var i => [2^i]
  | .xorE a b => padd (normalize a) (normalize b)
  | .andE a b => pmul (normalize a) (normalize b)
  | .orE a b =>
    let p := normalize a
    let q := normalize b
    padd (padd p q) (pmul p q)
  | .negE a => padd [0] (normalize a)

theorem normalize_sound (e : Expr) (x : Nat) :
    peval (normalize e) x = evalExpr e x := by
  induction e with
  | zero => rfl
  | one => simp [normalize, peval, mono, evalExpr]
  | var i => simp [normalize, peval, mono_var, evalExpr]
  | xorE a b ha hb => simp [normalize, eval_add, ha, hb, evalExpr]
  | andE a b ha hb => simp [normalize, eval_mul, ha, hb, evalExpr]
  | orE a b ha hb =>
    simp only [normalize, eval_add, eval_mul, ha, hb, evalExpr]
    cases evalExpr a x <;> cases evalExpr b x <;> rfl
  | negE a ha => simp [normalize, eval_add, peval, mono, ha, evalExpr, Bool.true_xor]

theorem normal_eq_sound (e f : Expr) (h : normalize e = normalize f) (x : Nat) :
    evalExpr e x = evalExpr f x := by
  rw [← normalize_sound e x, ← normalize_sound f x, h]

def leftExpr (f : Nat → Expr) (a j : Nat) : Expr :=
  if a ≤ j then f (j-a) else .zero

def chooseExpr (b : Bool) (e : Expr) : Expr := if b then e else .zero

theorem eval_left (f : Nat → Expr) (x m a j : Nat)
    (hf : ∀ i, evalExpr (f i) x = m.testBit i) :
    evalExpr (leftExpr f a j) x = (decide (j ≥ a) && m.testBit (j-a)) := by
  by_cases h : a ≤ j <;> simp [leftExpr, h, evalExpr, hf]

theorem eval_choose (b : Bool) (e : Expr) (x : Nat) :
    evalExpr (chooseExpr b e) x = (evalExpr e x && b) := by
  cases b <;> simp [chooseExpr, evalExpr]

def instrExpr (w : Nat) (i : KC20.Instr) (f : Nat → Expr) (j : Nat) : Expr :=
  if j < w then
    match i with
    | .orL1 => .orE (f j) (leftExpr f 1 j)
    | .orL2 => .orE (f j) (leftExpr f 2 j)
    | .orR1 => .orE (f j) (f (1+j))
    | .xorL1 => .xorE (f j) (leftExpr f 1 j)
    | .xorR2 => .xorE (f j) (f (2+j))
    | .andL1 => .andE (f j) (leftExpr f 1 j)
    | .andR1 => .andE (f j) (f (1+j))
    | .shL1 => leftExpr f 1 j
    | .shR2 => f (2+j)
    | .rotL1 => .orE (leftExpr f 1 j) (f (w-1+j))
    | .rotL2 => .orE (leftExpr f 2 j) (f (w-2+j))
    | .invert => .negE (f j)
    | .evenMask => chooseExpr ((85 : Nat).testBit j) (f j)
  else .zero

theorem instr_correct (w : Nat) (i : KC20.Instr) (f : Nat → Expr)
    (x m j : Nat) (hf : ∀ t, evalExpr (f t) x = m.testBit t) :
    evalExpr (instrExpr w i f j) x = (KC20.applyInstr w i m).testBit j := by
  by_cases hj : j < w
  · cases i <;>
      simp [instrExpr, KC20.applyInstr, KC20.mask, hj, evalExpr,
        eval_left f x m _ _ hf, eval_choose, hf, Bool.xor_true]
  · cases i <;> simp [instrExpr, KC20.applyInstr, KC20.mask, hj, evalExpr]

def compile (w : Nat) : List KC20.Instr → (Nat → Expr) → Nat → Expr
  | [], f => f
  | i :: is, f => compile w is (instrExpr w i f)

theorem compile_correct (w : Nat) (p : List KC20.Instr)
    (f : Nat → Expr) (x m : Nat)
    (hf : ∀ t, evalExpr (f t) x = m.testBit t) (j : Nat) :
    evalExpr (compile w p f j) x = (KC20.execute w p m).testBit j := by
  induction p generalizing f m with
  | nil => exact hf j
  | cons i is ih =>
    exact ih (instrExpr w i f) (KC20.applyInstr w i m)
      (fun t => instr_correct w i f x m t hf)

def initial (w j : Nat) : Expr := if j < w then .var j else .zero

theorem initial_correct (w x j : Nat) :
    evalExpr (initial w j) x = (x &&& KC20.mask w).testBit j := by
  by_cases hj : j < w <;> simp [initial, evalExpr, KC20.mask, hj]

def programExpr (w : Nat) (p : List KC20.Instr) (j : Nat) : Expr :=
  compile w p (initial w) j

theorem program_expr_sound (w : Nat) (p : List KC20.Instr) (x j : Nat)
    (hx : x < 2^w) :
    evalExpr (programExpr w p j) x = (KC20.execute w p x).testBit j := by
  have h := compile_correct w p (initial w) x (x &&& KC20.mask w)
    (initial_correct w x) j
  have hm : x &&& KC20.mask w = x := Nat.and_two_pow_sub_one_of_lt_two_pow hx
  simpa [programExpr, hm] using h

theorem compile_high (w : Nat) (p : List KC20.Instr) (f : Nat → Expr)
    (j : Nat) (hj : ¬ j < w) (hf : f j = .zero) :
    compile w p f j = .zero := by
  induction p generalizing f with
  | nil => exact hf
  | cons i is ih =>
    exact ih (instrExpr w i f) (by simp [instrExpr, hj])

-- Equality is checked on normalized output polynomials, not truth tables.
def programCheck (w : Nat) (p q : List KC20.Instr) : Bool :=
  (List.range w).all (fun j => normalize (programExpr w p j) ==
    normalize (programExpr w q j))

theorem program_check_sound (w : Nat) (p q : List KC20.Instr)
    (h : programCheck w p q = true) (x : Nat) (hx : x < 2^w) :
    KC20.execute w p x = KC20.execute w q x := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [← program_expr_sound w p x j hx, ← program_expr_sound w q x j hx]
  by_cases hj : j < w
  · unfold programCheck at h
    have he := List.all_eq_true.mp h j (List.mem_range.mpr hj)
    exact normal_eq_sound _ _ (beq_iff_eq.mp he) x
  · have hp : programExpr w p j = .zero :=
      compile_high w p (initial w) j hj (by simp [initial, hj])
    have hq : programExpr w q j = .zero :=
      compile_high w q (initial w) j hj (by simp [initial, hj])
    rw [hp, hq]

#print axioms mono_union
#print axioms normalize_sound
#print axioms program_expr_sound
#print axioms program_check_sound

end KC21
