import Lean

/- KC25: exact integer error propagation and invariant-ball halting. -/
set_option maxRecDepth 65536
set_option maxHeartbeats 0
namespace KC25

def dist (x y : Nat) : Nat := (x-y)+(y-x)

theorem dist_triangle (x y z : Nat) :
    dist x z ≤ dist x y + dist y z := by
  unfold dist
  omega

def Maps (N : Nat) (f : Nat → Nat) : Prop :=
  ∀ x, x < N → f x < N

def Contract (N D A B : Nat) (f : Nat → Nat) : Prop :=
  ∀ x y, x < N → y < N → D * dist (f x) (f y) ≤ A * dist x y + B

def Approx (N eps : Nat) (f g : Nat → Nat) : Prop :=
  ∀ x, x < N → dist (f x) (g x) ≤ eps

def traj (f : Nat → Nat) (x : Nat) : Nat → Nat
  | 0 => x
  | n+1 => f (traj f x n)

theorem traj_mem (N : Nat) (f : Nat → Nat) (hf : Maps N f)
    (x : Nat) (hx : x < N) (n : Nat) : traj f x n < N := by
  induction n with
  | zero => exact hx
  | succ n ih => exact hf _ ih

theorem traj_add (f : Nat → Nat) (x t n : Nat) :
    traj f x (t+n) = traj f (traj f x t) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.add_succ]
    change f (traj f x (t+n)) = f (traj f (traj f x t) n)
    exact congrArg f ih

theorem error_step (D A B eps E E' : Nat) (f g : Nat → Nat) (x z : Nat)
    (hD : 0 < D)
    (hc : D * dist (f x) (f z) ≤ A * dist x z + B)
    (he : dist (f z) (g z) ≤ eps)
    (hd : dist x z ≤ E)
    (hb : A * E + B + D * eps ≤ D * E') :
    dist (f x) (g z) ≤ E' := by
  have ht := Nat.mul_le_mul_left D (dist_triangle (f x) (f z) (g z))
  rw [Nat.mul_add] at ht
  have hp := Nat.mul_le_mul_left A hd
  have hq := Nat.mul_le_mul_left D he
  apply Nat.le_of_mul_le_mul_left _ hD
  omega

theorem error_path (N D A B eps : Nat) (f g : Nat → Nat)
    (hf : Maps N f) (hg : Maps N g) (hc : Contract N D A B f)
    (he : Approx N eps f g) (hD : 0 < D)
    (E : Nat → Nat) (hbudget : ∀ k, A * E k + B + D * eps ≤ D * E (k+1))
    (x : Nat) (hx : x < N) (n : Nat) :
    dist (traj f x n) (traj g x n) ≤ E n := by
  induction n with
  | zero => simp [traj, dist]
  | succ n ih =>
    exact error_step D A B eps (E n) (E (n+1)) f g _ _ hD
      (hc _ _ (traj_mem N f hf x hx n) (traj_mem N g hg x hx n))
      (he _ (traj_mem N g hg x hx n)) ih (hbudget n)

theorem freeze_step (D A B eps res R : Nat) (f g : Nat → Nat)
    (x z : Nat) (hD : 0 < D)
    (hc : D * dist (f x) (f z) ≤ A * dist x z + B)
    (he : dist (f z) (g z) ≤ eps) (hr : dist (g z) z ≤ res)
    (hd : dist x z ≤ R)
    (hb : A * R + B + D * eps + D * res ≤ D * R) :
    dist (f x) z ≤ R := by
  have ht := dist_triangle (f z) (g z) z
  have hs := dist_triangle (f x) (f z) z
  have hm := Nat.mul_le_mul_left D
    (show dist (f x) z ≤ dist (f x) (f z) + eps + res by omega)
  simp only [Nat.mul_add] at hm
  have hp := Nat.mul_le_mul_left A hd
  apply Nat.le_of_mul_le_mul_left _ hD
  omega

theorem freeze_sound (N D A B eps res R : Nat) (f g o : Nat → Nat)
    (hf : Maps N f) (hc : Contract N D A B f)
    (he : Approx N eps f g) (hD : 0 < D)
    (x z : Nat) (hx : x < N) (hz : z < N)
    (hr : dist (g z) z ≤ res) (h0 : dist x z ≤ R)
    (hb : A * R + B + D * eps + D * res ≤ D * R)
    (ho : ∀ y, y < N → dist y z ≤ R → o y = o z) (n : Nat) :
    o (traj f x n) = o z := by
  have hball : ∀ k, dist (traj f x k) z ≤ R := by
    intro k
    induction k with
    | zero => exact h0
    | succ k ih =>
      exact freeze_step D A B eps res R f g _ z hD
        (hc _ _ (traj_mem N f hf x hx k) hz) (he z hz) hr ih hb
  exact ho _ (traj_mem N f hf x hx n) (hball n)

theorem adaptive_halt (N D A B eps res R : Nat) (f g o : Nat → Nat)
    (hf : Maps N f) (hg : Maps N g) (hc : Contract N D A B f)
    (he : Approx N eps f g) (hD : 0 < D)
    (E : Nat → Nat) (hbudget : ∀ k, A * E k + B + D * eps ≤ D * E (k+1))
    (x t : Nat) (hx : x < N) (hR : E t ≤ R)
    (hr : dist (g (traj g x t)) (traj g x t) ≤ res)
    (hb : A * R + B + D * eps + D * res ≤ D * R)
    (ho : ∀ y, y < N → dist y (traj g x t) ≤ R → o y = o (traj g x t))
    (n : Nat) :
    o (traj f x (t+n)) = o (traj g x t) := by
  rw [traj_add]
  exact freeze_sound N D A B eps res R f g o hf hc he hD
    (traj f x t) (traj g x t) (traj_mem N f hf x hx t)
    (traj_mem N g hg x hx t) hr
    (Nat.le_trans (error_path N D A B eps f g hf hg hc he hD E hbudget x hx t) hR)
    hb ho n

-- Independent finite checks of the premises, not empirical estimates.
def checkMaps (N : Nat) (f : Nat → Nat) : Bool :=
  (List.range N).all (fun x => decide (f x < N))

def checkContract (N D A B : Nat) (f : Nat → Nat) : Bool :=
  (List.range N).all (fun x => (List.range N).all
    (fun y => decide (D * dist (f x) (f y) ≤ A * dist x y + B)))

def checkApprox (N eps : Nat) (f g : Nat → Nat) : Bool :=
  (List.range N).all (fun x => decide (dist (f x) (g x) ≤ eps))

def checkObs (N R z : Nat) (o : Nat → Nat) : Bool :=
  (List.range N).all (fun y => if dist y z ≤ R then o y == o z else true)

theorem check_maps_sound (N : Nat) (f : Nat → Nat)
    (h : checkMaps N f = true) : Maps N f := by
  intro x hx
  exact of_decide_eq_true (List.all_eq_true.mp h x (List.mem_range.mpr hx))

theorem check_contract_sound (N D A B : Nat) (f : Nat → Nat)
    (h : checkContract N D A B f = true) : Contract N D A B f := by
  intro x y hx hy
  exact of_decide_eq_true
    (List.all_eq_true.mp (List.all_eq_true.mp h x (List.mem_range.mpr hx))
      y (List.mem_range.mpr hy))

theorem check_approx_sound (N eps : Nat) (f g : Nat → Nat)
    (h : checkApprox N eps f g = true) : Approx N eps f g := by
  intro x hx
  exact of_decide_eq_true (List.all_eq_true.mp h x (List.mem_range.mpr hx))

theorem check_obs_sound (N R z : Nat) (o : Nat → Nat)
    (h : checkObs N R z o = true) :
    ∀ y, y < N → dist y z ≤ R → o y = o z := by
  intro y hy hr
  have hh := List.all_eq_true.mp h y (List.mem_range.mpr hy)
  exact beq_iff_eq.mp (by simpa [hr] using hh)

def f16 (x : Nat) := (x+12)/2
def g16 (x : Nat) := (x+13)/2
def o16 (x : Nat) := if x < 8 then 0 else 1

theorem concrete_halt (n : Nat) : o16 (traj f16 10 n) = 1 := by
  exact freeze_sound 16 2 1 1 1 0 3 f16 g16 o16
    (check_maps_sound 16 f16 (by decide))
    (check_contract_sound 16 2 1 1 f16 (by decide))
    (check_approx_sound 16 1 f16 g16 (by decide))
    (by decide) 10 12 (by decide) (by decide) (by decide) (by decide)
    (by decide) (check_obs_sound 16 3 12 o16 (by decide)) n

-- Inappropriate bounds and observation margins are rejected.
example : checkApprox 16 0 f16 g16 = false := by decide
example : checkObs 16 5 12 o16 = false := by decide

#print axioms error_path
#print axioms adaptive_halt
#print axioms concrete_halt
end KC25
