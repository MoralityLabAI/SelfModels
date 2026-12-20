/- KC22: verified structural polynomial bounds and rank-witness probes.
Compile after KC20Finite and KC21Polynomial.
The certificate checks actual normalized terms and explicit GF(2) row
isolation witnesses; no matrix rank implementation is trusted.
-/
namespace KC22

def parity (f : Nat → Bool) : List Nat → Bool
  | [] => false
  | a :: as => f a ^^ parity f as

theorem parity_false (f : Nat → Bool) (xs : List Nat)
    (h : ∀ a, a ∈ xs → f a = false) : parity f xs = false := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    have ha := h a (by simp)
    have ht := ih (by intro b hb; exact h b (by simp [hb]))
    simp [parity, ha, ht]

theorem parity_xor (f g : Nat → Bool) (xs : List Nat) :
    parity (fun x => f x ^^ g x) xs = (parity f xs ^^ parity g xs) := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    simp only [parity, ih]
    cases f a <;> cases g a <;> cases parity f as <;> cases parity g as <;> rfl

theorem parity_swap (p rs : List Nat) :
    parity (fun r => KC21.peval p r) rs =
      parity (fun m => parity (KC21.mono m) rs) p := by
  induction p with
  | nil =>
    apply parity_false
    intro r _
    rfl
  | cons m ms ih =>
    change parity (fun r => KC21.mono m r ^^ KC21.peval ms r) rs = _
    rw [parity_xor, ih]
    rfl

def weight (w m : Nat) : Nat :=
  ((List.range w).filter (fun i => m.testBit i)).length

def within (w deps d m : Nat) : Bool :=
  (decide (m < 2^w) && ((m &&& deps) == m)) && decide (weight w m ≤ d)

def boundCheck (w deps d : Nat) (p : List Nat) : Bool :=
  p.all (within w deps d)

theorem bound_check_sound (w deps d : Nat) (p : List Nat)
    (h : boundCheck w deps d p = true) (m : Nat) (hm : m ∈ p) :
    m < 2^w ∧ m &&& deps = m ∧ weight w m ≤ d := by
  unfold boundCheck at h
  have he := List.all_eq_true.mp h m hm
  simp only [within, Bool.and_eq_true_iff, decide_eq_true_eq,
    beq_iff_eq] at he
  exact ⟨he.1.1, he.1.2, he.2⟩

theorem mono_project (m deps x : Nat) (hm : m &&& deps = m) :
    KC21.mono m (x &&& deps) = KC21.mono m x := by
  have he : m &&& (x &&& deps) = m &&& x := by
    calc
      m &&& (x &&& deps) = x &&& (m &&& deps) := by
        rw [← Nat.and_assoc, Nat.and_comm m x, Nat.and_assoc]
      _ = m &&& x := by rw [hm, Nat.and_comm]
  simp only [KC21.mono, he]

theorem polynomial_dependency (w deps d : Nat) (p : List Nat)
    (h : boundCheck w deps d p = true) (x : Nat) :
    KC21.peval p (x &&& deps) = KC21.peval p x := by
  induction p with
  | nil => rfl
  | cons a as ih =>
    have ha := (bound_check_sound w deps d (a :: as) h a (by simp)).2.1
    have ht : boundCheck w deps d as = true := by
      unfold boundCheck at *
      exact (Bool.and_eq_true_iff.mp h).2
    simp only [KC21.peval, mono_project a deps x ha, ih ht]

structure Spec where
  dict : List Nat
  witnesses : List (Nat × List Nat)
  leftDeps : Nat
  leftDegree : Nat
  rightDeps : Nat
  rightDegree : Nat

def lookup (m : Nat) : List (Nat × List Nat) → List Nat
  | [] => []
  | (k, rs) :: rest => if m = k then rs else lookup m rest

def spanCheck (s : Spec) (probes : List Nat) : Bool :=
  s.dict.all (fun m =>
    let rs := lookup m s.witnesses
    rs.all (fun x => decide (x ∈ probes)) &&
    s.dict.all (fun n => parity (KC21.mono n) rs == (n == m)))

def headUnique : List Nat → Bool
  | [] => true
  | m :: ms => decide (m ∉ ms)

-- A nonempty difference with a unique head is exposed by a checked
-- linear combination of queried rows isolating that head coefficient.
theorem span_zero (p : List Nat) (s : Spec) (probes : List Nat)
    (hc : spanCheck s probes = true)
    (hs : ∀ m, m ∈ p → m ∈ s.dict)
    (hu : headUnique p = true)
    (hz : ∀ x, x ∈ probes → KC21.peval p x = false) (x : Nat) :
    KC21.peval p x = false := by
  cases p with
  | nil => rfl
  | cons m ms =>
    have hm : m ∈ s.dict := hs m (by simp)
    have hh : m ∉ ms := by simpa [headUnique] using hu
    unfold spanCheck at hc
    have hc' := List.all_eq_true.mp hc m hm
    have hparts := Bool.and_eq_true_iff.mp hc'
    let rs := lookup m s.witnesses
    have hr : ∀ y, y ∈ rs → y ∈ probes := by
      intro y hy
      have h := List.all_eq_true.mp hparts.1 y hy
      exact of_decide_eq_true h
    have hi : ∀ n, n ∈ s.dict →
        parity (KC21.mono n) rs = (n == m) := by
      intro n hn
      exact beq_iff_eq.mp (List.all_eq_true.mp hparts.2 n hn)
    have hzero : parity (fun y => KC21.peval (m :: ms) y) rs = false :=
      parity_false _ _ (fun y hy => hz y (hr y hy))
    have htail : parity (fun n => parity (KC21.mono n) rs) ms = false := by
      apply parity_false
      intro n hn
      rw [hi n (hs n (by simp [hn]))]
      have hne : n ≠ m := by
        intro he
        subst n
        exact hh hn
      simp [hne]
    have hone : parity (KC21.mono m) rs = true := by simp [hi m hm]
    rw [parity_swap] at hzero
    simp [parity, hone, htail] at hzero

def bitCheck (w : Nat) (p q : List Nat) (s : Spec) (probes : List Nat) : Bool :=
  let diff := KC21.padd p q
  boundCheck w s.leftDeps s.leftDegree p &&
  (boundCheck w s.rightDeps s.rightDegree q &&
  (headUnique diff &&
  (diff.all (fun m => decide (m ∈ s.dict)) &&
  (spanCheck s probes &&
    probes.all (fun x => KC21.peval p x == KC21.peval q x)))))

theorem bit_check_sound (w : Nat) (p q : List Nat) (s : Spec) (probes : List Nat)
    (h : bitCheck w p q s probes = true) (x : Nat) :
    KC21.peval p x = KC21.peval q x := by
  simp only [bitCheck, Bool.and_eq_true_iff] at h
  rcases h with ⟨_, _, hu, hs, hc, hp⟩
  have hz : ∀ y, y ∈ probes → KC21.peval (KC21.padd p q) y = false := by
    intro y hy
    have he := beq_iff_eq.mp (List.all_eq_true.mp hp y hy)
    simp [KC21.eval_add, he, Bool.xor_self]
  have he := span_zero (KC21.padd p q) s probes hc
    (fun m hm => of_decide_eq_true (List.all_eq_true.mp hs m hm)) hu hz x
  rw [KC21.eval_add] at he
  cases hp' : KC21.peval p x <;> cases hq' : KC21.peval q x <;>
    simp_all

def programProbeCheck (w : Nat) (p q : List KC20.Instr)
    (s : Nat → Spec) (probes : List Nat) : Bool :=
  (List.range w).all (fun j => bitCheck w
    (KC21.normalize (KC21.programExpr w p j))
    (KC21.normalize (KC21.programExpr w q j)) (s j) probes)

theorem program_probe_sound (w : Nat) (p q : List KC20.Instr)
    (s : Nat → Spec) (probes : List Nat)
    (h : programProbeCheck w p q s probes = true) (x : Nat) (hx : x < 2^w) :
    KC20.execute w p x = KC20.execute w q x := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [← KC21.program_expr_sound w p x j hx, ← KC21.program_expr_sound w q x j hx]
  by_cases hj : j < w
  · unfold programProbeCheck at h
    have hc := List.all_eq_true.mp h j (List.mem_range.mpr hj)
    have he := bit_check_sound w _ _ (s j) probes hc x
    simpa only [KC21.normalize_sound] using he
  · have hp : KC21.programExpr w p j = .zero :=
      KC21.compile_high w p (KC21.initial w) j hj (by simp [KC21.initial, hj])
    have hq : KC21.programExpr w q j = .zero :=
      KC21.compile_high w q (KC21.initial w) j hj (by simp [KC21.initial, hj])
    rw [hp, hq]

#print axioms bound_check_sound
#print axioms polynomial_dependency
#print axioms span_zero
#print axioms program_probe_sound

end KC22
