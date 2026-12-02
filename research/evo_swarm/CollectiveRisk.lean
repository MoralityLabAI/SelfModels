import Std

/-! Finite synthetic worlds with natural multiplicities (including zero).
All probabilities below have the common denominator equal to total mass. -/
namespace EvoSwarm

def mass {α : Type} (event : α → Bool) : List (α × Nat) → Nat
  | [] => 0
  | (x, w) :: ws => (if event x then w else 0) + mass event ws

theorem union_le {α : Type} (p q : α → Bool) (ws : List (α × Nat)) :
    mass (fun x => p x || q x) ws ≤ mass p ws + mass q ws := by
  induction ws with
  | nil => simp [mass]
  | cons a tail ih =>
    obtain ⟨x, w⟩ := a
    cases hp : p x <;> cases hq : q x <;> simp [mass, hp, hq] at * <;> omega

def anyFailure {α : Type} (events : List (α → Bool)) (x : α) : Bool :=
  events.any (fun event => event x)

theorem compose {α : Type} (events : List (α → Bool)) (ws : List (α × Nat)) :
    mass (anyFailure events) ws ≤ (events.map (fun p => mass p ws)).sum := by
  induction events with
  | nil =>
    induction ws with
    | nil => simp [mass]
    | cons a t ih => simpa [mass, anyFailure] using ih
  | cons p ps ih =>
    have h := union_le p (anyFailure ps) ws
    simpa [anyFailure] using Nat.le_trans h (Nat.add_le_add_left ih (mass p ws))

theorem budget {α : Type} (events : List (α → Bool)) (ws : List (α × Nat)) (cap : Nat)
    (charges : (events.map (fun p => mass p ws)).sum ≤ cap) :
    mass (anyFailure events) ws ≤ cap :=
  Nat.le_trans (compose events ws) charges

/- Marginalize a binary boundary state once per group. The natural numbers
   represent unnormalized factor weights with a common denominator. -/
theorem eliminate_two_independent_boundaries (a₀ a₁ b₀ b₁ : Nat) :
    (a₀ + a₁) * (b₀ + b₁) =
      a₀ * b₀ + a₀ * b₁ + a₁ * b₀ + a₁ * b₁ := by
  simp [Nat.add_mul, Nat.mul_add]
  omega

/- Finite expected-charge accounting. At each indexed decision the verifier
   supplies a calibrated upper bound on its failure mass in expectation.
   Charges may vary by world and therefore by observed history. -/
def integral {α : Type} (f : α → Nat) : List (α × Nat) → Nat
  | [] => 0
  | (x, w) :: ws => w * f x + integral f ws

theorem integral_mono {α : Type} {f g : α → Nat} (h : ∀ x, f x ≤ g x)
    (ws : List (α × Nat)) : integral f ws ≤ integral g ws := by
  induction ws with
  | nil => simp [integral]
  | cons a tail ih =>
    exact Nat.add_le_add (Nat.mul_le_mul_left a.2 (h a.1)) ih

theorem integral_add {α : Type} (f g : α → Nat) (ws : List (α × Nat)) :
    integral (fun x => f x + g x) ws = integral f ws + integral g ws := by
  induction ws with
  | nil => simp [integral]
  | cons a tail ih =>
    obtain ⟨x, w⟩ := a
    simp [integral, Nat.mul_add, ih]
    omega

structure Decision (α : Type) where
  failed : α → Bool
  charge : α → Nat

def bill {α : Type} (ds : List (Decision α)) (x : α) : Nat :=
  (ds.map (fun d => d.charge x)).sum

theorem charged_union {α : Type} (ws : List (α × Nat)) (scale : Nat)
    (ds : List (Decision α))
    (cal : ∀ d ∈ ds, scale * mass d.failed ws ≤ integral d.charge ws) :
    scale * mass (anyFailure (ds.map Decision.failed)) ws ≤ integral (bill ds) ws := by
  induction ds with
  | nil =>
    induction ws with
    | nil => simp [integral, mass]
    | cons a tail ih =>
      simp [anyFailure, mass, integral, bill] at *
      exact ih
  | cons d ds ih =>
    have hd := cal d (by simp)
    have ht := ih (fun e he => cal e (by simp [he]))
    have hu := Nat.mul_le_mul_left scale (union_le d.failed (anyFailure (ds.map Decision.failed)) ws)
    rw [Nat.mul_add] at hu
    have bound := Nat.le_trans hu (Nat.add_le_add hd ht)
    rw [← integral_add] at bound
    exact bound

theorem adaptive_budget {α : Type} (ws : List (α × Nat)) (scale cap : Nat)
    (ds : List (Decision α))
    (cal : ∀ d ∈ ds, scale * mass d.failed ws ≤ integral d.charge ws)
    (quota : ∀ x, bill ds x ≤ cap) :
    scale * mass (anyFailure (ds.map Decision.failed)) ws ≤ integral (fun _ => cap) ws :=
  Nat.le_trans (charged_union ws scale ds cal) (integral_mono quota ws)

/- A transfer across one binary separator. Unnormalized integer factors
   suffice for rational tables by clearing a common denominator per layer. -/
structure Layer where
  w00 : Nat
  w01 : Nat
  w10 : Nat
  w11 : Nat

def pathSum : List Layer → Bool → Nat
  | [], _ => 1
  | k :: ks, false => k.w00 * pathSum ks false + k.w01 * pathSum ks true
  | k :: ks, true  => k.w10 * pathSum ks false + k.w11 * pathSum ks true

def forward : List Layer → Nat → Nat → Nat
  | [], a, b => a + b
  | k :: ks, a, b => forward ks (a*k.w00 + b*k.w10) (a*k.w01 + b*k.w11)

theorem boundary_exact (ks : List Layer) (a b : Nat) :
    forward ks a b = a * pathSum ks false + b * pathSum ks true := by
  induction ks generalizing a b with
  | nil => simp [forward, pathSum]
  | cons k ks ih =>
    simp only [forward, ih, pathSum, Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
    omega

end EvoSwarm
