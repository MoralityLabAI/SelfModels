/- KC26: exact and robust switched-state invariants.
Compile after KC25Halting.lean. -/
namespace KC26

inductive Reach (next : Nat → List Nat) (root : Nat) : Nat → Prop
  | refl : Reach next root root
  | extend {x y : Nat} : Reach next root x → y ∈ next x → Reach next root y

theorem reach_trans (next : Nat → List Nat) (x y z : Nat)
    (hxy : Reach next x y) (hyz : Reach next y z) : Reach next x z := by
  induction hyz with
  | refl => exact hxy
  | extend h hm ih => exact Reach.extend ih hm

theorem reach_mono (f g : Nat → List Nat) (x y : Nat)
    (hsub : ∀ a b, b ∈ f a → b ∈ g a) (h : Reach f x y) :
    Reach g x y := by
  induction h with
  | refl => exact Reach.refl
  | extend h hm ih => exact Reach.extend ih (hsub _ _ hm)

def checkInvariant (next : Nat → List Nat) (o : Nat → Nat)
    (s : List Nat) (label : Nat) : Bool :=
  s.all (fun x => (o x == label) &&
    (next x).all (fun y => decide (y ∈ s)))

theorem invariant_step (next : Nat → List Nat) (o : Nat → Nat)
    (s : List Nat) (label : Nat) (h : checkInvariant next o s label = true)
    (x : Nat) (hx : x ∈ s) :
    o x = label ∧ ∀ y, y ∈ next x → y ∈ s := by
  have hh := Bool.and_eq_true_iff.mp (List.all_eq_true.mp h x hx)
  exact ⟨beq_iff_eq.mp hh.1, fun y hy => of_decide_eq_true (List.all_eq_true.mp hh.2 y hy)⟩

theorem checked_invariant (next : Nat → List Nat) (o : Nat → Nat)
    (s : List Nat) (label : Nat) (h : checkInvariant next o s label = true)
    (x y : Nat) (hx : x ∈ s) (hy : Reach next x y) : o y = label := by
  have hm : y ∈ s := by
    induction hy with
    | refl => exact hx
    | extend hr hm ih => exact (invariant_step next o s label h _ ih).2 _ hm
  exact (invariant_step next o s label h y hm).1

theorem robust_invariant (actual abstract : Nat → List Nat) (o : Nat → Nat)
    (s : List Nat) (label : Nat)
    (hsub : ∀ a b, b ∈ actual a → b ∈ abstract a)
    (h : checkInvariant abstract o s label = true)
    (x y : Nat) (hx : x ∈ s) (hy : Reach actual x y) : o y = label :=
  checked_invariant abstract o s label h x y hx (reach_mono actual abstract x y hsub hy)

-- If every omitted state has a counterexample, a closed region is exact.
theorem region_exact (next : Nat → List Nat) (o : Nat → Nat)
    (s domain : List Nat) (label : Nat)
    (h : checkInvariant next o s label = true)
    (hbad : ∀ x, x ∈ domain → x ∉ s →
      ∃ y, Reach next x y ∧ o y ≠ label)
    (x : Nat) (hx : x ∈ domain) :
    x ∈ s ↔ ∀ y, Reach next x y → o y = label := by
  constructor
  · intro hm y hy
    exact checked_invariant next o s label h x y hm hy
  · intro hsafe
    by_cases hm : x ∈ s
    · exact hm
    · obtain ⟨y, hy, hn⟩ := hbad x hx hm
      exact False.elim (hn (hsafe y hy))

def pathCheck (next : Nat → List Nat) (x : Nat) : List Nat → Nat → Bool
  | [], y => x == y
  | a :: as, y => decide (a ∈ next x) && pathCheck next a as y

theorem path_sound (next : Nat → List Nat) (x : Nat)
    (path : List Nat) (y : Nat) (h : pathCheck next x path y = true) :
    Reach next x y := by
  induction path generalizing x with
  | nil =>
    have he : x = y := beq_iff_eq.mp h
    subst y
    exact Reach.refl
  | cons a as ih =>
    have hh := Bool.and_eq_true_iff.mp h
    exact reach_trans next x a y
      (Reach.extend Reach.refl (of_decide_eq_true hh.1))
      (ih a hh.2)

-- Concrete transition definitions match KC26's finite mathematical families.
def cap (x : Nat) := min 255 x
def moves (family x : Nat) : List Nat :=
  (match family with
  | 0 => [(x+176)/2, (3*x+168)/4, (540-x)/2]
  | 1 => [(x+80)/2, (x+176)/2, (x+224)/2]
  | 2 => [x,x+1,x-1]
  | 3 => [x, if x < 96 then x+1 else if x < 160 then min (x+1) 144 else x-1,
          if x < 96 then x-1 else if x < 160 then max (x-1) 136 else x+1]
  | _ => [(x ||| (x <<< 1)) &&& 255, (x ^^^ (x <<< 1)) &&& 255,
          (x &&& (x <<< 1)) &&& 255]).map cap

def obs (policy x : Nat) : Nat :=
  match policy with
  | 0 => x/64
  | 1 => if x < 128 then 0 else 1
  | _ => x % 2

def round4 (x : Nat) := cap (((x+2)/4)*4)
def interval (x e : Nat) : List Nat :=
  (List.range (cap (x+e) - (x-e)+1)).map (fun i => x-e+i)

def uncertain (family x : Nat) : List Nat :=
  (moves family x).flatMap (fun y => interval (round4 y) 2)

#print axioms checked_invariant
#print axioms robust_invariant
#print axioms region_exact
#print axioms path_sound
end KC26
