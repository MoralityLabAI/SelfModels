import Lean

namespace InkAdapterAlign01

def select {State : Type} (score : State → Nat) (current : State) : List State → State
  | [] => current
  | candidate :: rest =>
    select score (if score current ≤ score candidate then candidate else current) rest

theorem select_ge_current {State : Type} (score : State → Nat) (current : State)
    (candidates : List State) : score current ≤ score (select score current candidates) := by
  induction candidates generalizing current with
  | nil => exact Nat.le_refl _
  | cons candidate rest ih =>
    simp only [select]
    split
    · next h => exact Nat.le_trans h (ih candidate)
    · exact ih current

theorem select_ge_member {State : Type} (score : State → Nat) (current candidate : State)
    (candidates : List State) (member : candidate ∈ candidates) :
    score candidate ≤ score (select score current candidates) := by
  induction candidates generalizing current with
  | nil => simp at member
  | cons head rest ih =>
    simp only [List.mem_cons] at member
    simp only [select]
    rcases member with rfl | inRest
    · split
      · exact select_ge_current score candidate rest
      · next h =>
        exact Nat.le_trans (Nat.le_of_lt (Nat.lt_of_not_ge h)) (select_ge_current score current rest)
    · split
      · exact ih head inRest
      · exact ih current inRest

def update {State : Type} (score : State → Nat) (feasible : State → Bool)
    (head candidate : State) : State :=
  if feasible candidate && decide (score head ≤ score candidate) then candidate else head

theorem update_step {State : Type} (score : State → Nat) (feasible : State → Bool)
    (head candidate : State) (start : feasible head = true) :
    feasible (update score feasible head candidate) = true ∧
      score head ≤ score (update score feasible head candidate) := by
  unfold update
  split
  · next accepted =>
    simpa using accepted
  · exact ⟨start, Nat.le_refl _⟩

theorem retained {State : Type} (score : State → Nat) (feasible : State → Bool)
    (head : State) (updates : List State) (start : feasible head = true) :
    let final := updates.foldl (update score feasible) head
    feasible final = true ∧ score head ≤ score final := by
  induction updates generalizing head with
  | nil => exact ⟨start, Nat.le_refl _⟩
  | cons candidate rest ih =>
    simp only [List.foldl_cons]
    have step := update_step score feasible head candidate start
    have more := ih (update score feasible head candidate) step.1
    exact ⟨more.1, Nat.le_trans step.2 more.2⟩

#print axioms select_ge_current
#print axioms select_ge_member
#print axioms retained

end InkAdapterAlign01
