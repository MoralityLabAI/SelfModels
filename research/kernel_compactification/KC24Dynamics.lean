/- KC24: certified recurrent dynamics and finite-domain skipping.
Compile after KC20Finite, KC21Polynomial and KC23Recurrent. -/
namespace KC24
theorem iterate_add (f : Nat → Nat) (a b x : Nat) :
    KC23.iterate f (a+b) x = KC23.iterate f b (KC23.iterate f a x) := by
  induction a generalizing x with
  | zero => simp [KC23.iterate]
  | succ a ih =>
    rw [Nat.succ_add]
    exact ih (f x)

theorem local_period (f : Nat → Nat) (mu p x k : Nat)
    (h : KC23.iterate f (mu+p) x = KC23.iterate f mu x) :
    KC23.iterate f (mu+k+p) x = KC23.iterate f (mu+k) x := by
  have he : mu+k+p = (mu+p)+k := by omega
  rw [he, iterate_add f (mu+p) k, iterate_add f mu k, h]

theorem global_period (w : Nat) (f o : Nat → Nat) (mu p : Nat)
    (hf : KC23.Preserves w f)
    (h : ∀ x, x < 2^w →
      o (KC23.iterate f (mu+p) x) = o (KC23.iterate f mu x))
    (x k : Nat) (hx : x < 2^w) :
    o (KC23.iterate f (mu+k+p) x) = o (KC23.iterate f (mu+k) x) := by
  have hr := h (KC23.iterate f k x) (KC23.iterate_preserves w f hf k x hx)
  rw [← iterate_add f k (mu+p) x, ← iterate_add f k mu x] at hr
  have ha : k+(mu+p) = mu+k+p := by omega
  have hb : k+mu = mu+k := by omega
  rw [ha, hb] at hr
  exact hr

theorem skip_multiples (g : Nat → Nat) (mu p r q : Nat)
    (h : ∀ k, g (mu+k+p) = g (mu+k)) :
    g (mu+r+q*p) = g (mu+r) := by
  induction q with
  | zero => simp
  | succ q ih =>
    have he : mu+r+(q+1)*p = mu+(r+q*p)+p := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    rw [he, h (r+q*p)]
    simpa only [Nat.add_assoc] using ih

def reduced (n mu p : Nat) : Nat :=
  if n < mu then n else mu + (n-mu) % p

theorem reduced_sound (g : Nat → Nat) (n mu p : Nat)
    (h : ∀ k, g (mu+k+p) = g (mu+k)) :
    g n = g (reduced n mu p) := by
  by_cases hn : n < mu
  · simp [reduced, hn]
  · have he := skip_multiples g mu p ((n-mu)%p) ((n-mu)/p) h
    have hd : (n-mu)%p + ((n-mu)/p)*p = n-mu := by
      simpa [Nat.mul_comm] using Nat.mod_add_div (n-mu) p
    have hi : mu+(n-mu)%p+((n-mu)/p)*p = n := by omega
    rw [hi] at he
    simpa [reduced, hn] using he

theorem local_skip (f : Nat → Nat) (n mu p x : Nat)
    (h : KC23.iterate f (mu+p) x = KC23.iterate f mu x) :
    KC23.iterate f n x = KC23.iterate f (reduced n mu p) x :=
  reduced_sound (fun k => KC23.iterate f k x) n mu p
    (fun k => local_period f mu p x k h)

def checkGlobal (w : Nat) (f o : Nat → Nat) (mu p : Nat) : Bool :=
  KC20.checkFinite w (fun x => o (KC23.iterate f (mu+p) x))
    (fun x => o (KC23.iterate f mu x))

theorem global_checked_skip (w : Nat) (f o : Nat → Nat) (n mu p x : Nat)
    (hf : KC23.Preserves w f)
    (h : checkGlobal w f o mu p = true) (hx : x < 2^w) :
    o (KC23.iterate f n x) = o (KC23.iterate f (reduced n mu p) x) := by
  have he : ∀ y, y < 2^w →
      o (KC23.iterate f (mu+p) y) = o (KC23.iterate f mu y) :=
    fun y hy => KC20.finite_check_sound w _ _ h y hy
  exact reduced_sound (fun k => o (KC23.iterate f k x)) n mu p
    (fun k => global_period w f o mu p hf he x k hx)

#print axioms local_period
#print axioms global_period
#print axioms reduced_sound
#print axioms local_skip
#print axioms global_checked_skip
end KC24
