import Lean

-- Independent exhaustive recurrence for bounded subset sum.
-- No external solver, native_decide, axiom, sorry, or Mathlib is needed.
set_option maxRecDepth 16384
set_option maxHeartbeats 0

def reachable : List Nat → Nat → Bool
  | [], t => t == 0
  | a :: as, t => reachable as t || (if a ≤ t then reachable as (t - a) else false)
