/- KC27: independently check the signed-interval extrapolation receipt.
Compile after KC25Halting, KC26Switched and KC27Entry.
The rational fit and bucket endpoints are frozen KC25/KC27 data. -/
namespace KC27Extrapolation

def target (x : Nat) : Nat :=
  if x ≤ 95 then x/2+110 else x/4+134

def learned (x : Nat) : Nat :=
  min 255 ((2*(8860928*x+1938384256)+17668992)/(2*17668992))

-- Signed errors are represented by an offset of 256.
def lows : Array Nat := #[256, 256, 256, 256, 256, 256, 252, 248, 244, 240, 236, 232, 227, 223, 219, 215]
def highs : Array Nat := #[256, 256, 256, 256, 256, 256, 256, 252, 248, 244, 240, 236, 232, 228, 224, 220]

def abstractNext (x : Nat) : List Nat :=
  if x < 256 then
    let lo := min 255 (learned x + lows[x/16]! - 256)
    let hi := min 255 (learned x + highs[x/16]! - 256)
    (List.range (hi-lo+1)).map (fun i => lo+i)
  else []

def actualNext (x : Nat) : List Nat :=
  if x < 256 then [target x] else []

def output (x : Nat) : Nat := x/64

theorem refines : ∀ x y, y ∈ actualNext x → y ∈ abstractNext x := by
  intro x y hy
  by_cases hx : x < 256
  · have h : (List.range 256).all
        (fun z => decide (target z ∈ abstractNext z)) = true := by decide
    have hm : target x ∈ abstractNext x :=
      of_decide_eq_true (List.all_eq_true.mp h x (List.mem_range.mpr hx))
    have he : y = target x := by simpa [actualNext, hx] using hy
    simpa [he] using hm
  · simp [actualNext, hx] at hy

def checkPre (next : Nat → List Nat) (s t : List Nat) : Bool :=
  s.all (fun x => (next x).all (fun y => decide (y ∈ t)))

theorem pre_entry (next : Nat → List Nat) (stable s t : List Nat)
    (n : Nat) (hc : checkPre next s t = true)
    (hp : ∀ x, x ∈ t → KC27.checkEntry next stable n x = true)
    (x : Nat) (hx : x ∈ s) :
    KC27.checkEntry next stable (n+1) x = true := by
  apply List.all_eq_true.mpr
  intro y hy
  exact hp y (of_decide_eq_true
    (List.all_eq_true.mp (List.all_eq_true.mp hc x hx) y hy))

def layer0 : List Nat := [128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191]
def layer1 : List Nat := [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 224, 225, 226]
def layer2 : List Nat := List.range 256

theorem stable_checked : KC26.checkInvariant abstractNext output layer0 2 = true := by decide

theorem entry0 (x : Nat) (hx : x ∈ layer0) :
    KC27.checkEntry abstractNext layer0 0 x = true := by
  exact decide_eq_true hx
theorem entry1 (x : Nat) (hx : x ∈ layer1) :
    KC27.checkEntry abstractNext layer0 1 x = true :=
  pre_entry abstractNext layer0 layer1 layer0 0 (by decide) entry0 x hx

theorem entry2 (x : Nat) (hx : x ∈ layer2) :
    KC27.checkEntry abstractNext layer0 2 x = true :=
  pre_entry abstractNext layer0 layer2 layer1 1 (by decide) entry1 x hx

-- Every root in the full 256-state domain has the specified observation
-- after this certified entry depth and all further actual transitions.
theorem full_domain_receipt (x z y : Nat) (hx : x < 256)
    (hs : KC27.Steps actualNext 2 x z)
    (hy : KC26.Reach actualNext z y) : output y = 2 :=
  KC27.robust_entry actualNext abstractNext output layer0 2 2 x z y
    refines stable_checked
    (entry2 x (List.mem_range.mpr hx)) hs hy

#print axioms full_domain_receipt
end KC27Extrapolation
