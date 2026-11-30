/- Source-level polynomial equivalence receipts. Positive examples use
the universal normal-form checker theorem, rather than finite truth tables. -/
namespace KC21Receipts
theorem eq_6_0 (x : Nat) (hx : x < 2^6) :
    KC20.execute 6 [] x = KC20.execute 6 [KC20.Instr.invert, KC20.Instr.invert] x :=
  KC21.program_check_sound 6 [] [KC20.Instr.invert, KC20.Instr.invert] (by decide) x hx
theorem eq_6_1 (x : Nat) (hx : x < 2^6) :
    KC20.execute 6 [KC20.Instr.rotL2] x = KC20.execute 6 [KC20.Instr.rotL1, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 6 [KC20.Instr.rotL2] [KC20.Instr.rotL1, KC20.Instr.rotL1] (by decide) x hx
theorem eq_6_2 (x : Nat) (hx : x < 2^6) :
    KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.orL2] x = KC20.execute 6 [KC20.Instr.orL2, KC20.Instr.orL1] x :=
  KC21.program_check_sound 6 [KC20.Instr.orL1, KC20.Instr.orL2] [KC20.Instr.orL2, KC20.Instr.orL1] (by decide) x hx
theorem eq_6_3 (x : Nat) (hx : x < 2^6) :
    KC20.execute 6 [KC20.Instr.rotL1, KC20.Instr.rotL2] x = KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 6 [KC20.Instr.rotL1, KC20.Instr.rotL2] [KC20.Instr.rotL2, KC20.Instr.rotL1] (by decide) x hx
theorem eq_6_4 (x : Nat) (hx : x < 2^6) :
    KC20.execute 6 [KC20.Instr.invert, KC20.Instr.rotL1] x = KC20.execute 6 [KC20.Instr.rotL1, KC20.Instr.invert] x :=
  KC21.program_check_sound 6 [KC20.Instr.invert, KC20.Instr.rotL1] [KC20.Instr.rotL1, KC20.Instr.invert] (by decide) x hx
theorem eq_6_5 (x : Nat) (hx : x < 2^6) :
    KC20.execute 6 [KC20.Instr.evenMask] x = KC20.execute 6 [KC20.Instr.evenMask, KC20.Instr.evenMask] x :=
  KC21.program_check_sound 6 [KC20.Instr.evenMask] [KC20.Instr.evenMask, KC20.Instr.evenMask] (by decide) x hx
example : KC21.programCheck 6 [KC20.Instr.orL1] [KC20.Instr.xorL1] = false := by decide
example : KC20.execute 6 [KC20.Instr.orL1] 3 ≠ KC20.execute 6 [KC20.Instr.xorL1] 3 := by decide
example : KC21.programCheck 6 [KC20.Instr.andL1] [KC20.Instr.andR1] = false := by decide
example : KC20.execute 6 [KC20.Instr.andL1] 3 ≠ KC20.execute 6 [KC20.Instr.andR1] 3 := by decide
example : KC21.programCheck 6 [KC20.Instr.andL1] [KC20.Instr.andL1, KC20.Instr.andL1] = false := by decide
example : KC20.execute 6 [KC20.Instr.andL1] 3 ≠ KC20.execute 6 [KC20.Instr.andL1, KC20.Instr.andL1] 3 := by decide
theorem eq_8_0 (x : Nat) (hx : x < 2^8) :
    KC20.execute 8 [] x = KC20.execute 8 [KC20.Instr.invert, KC20.Instr.invert] x :=
  KC21.program_check_sound 8 [] [KC20.Instr.invert, KC20.Instr.invert] (by decide) x hx
theorem eq_8_1 (x : Nat) (hx : x < 2^8) :
    KC20.execute 8 [KC20.Instr.rotL2] x = KC20.execute 8 [KC20.Instr.rotL1, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 8 [KC20.Instr.rotL2] [KC20.Instr.rotL1, KC20.Instr.rotL1] (by decide) x hx
theorem eq_8_2 (x : Nat) (hx : x < 2^8) :
    KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2] x = KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.orL1] x :=
  KC21.program_check_sound 8 [KC20.Instr.orL1, KC20.Instr.orL2] [KC20.Instr.orL2, KC20.Instr.orL1] (by decide) x hx
theorem eq_8_3 (x : Nat) (hx : x < 2^8) :
    KC20.execute 8 [KC20.Instr.rotL1, KC20.Instr.rotL2] x = KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 8 [KC20.Instr.rotL1, KC20.Instr.rotL2] [KC20.Instr.rotL2, KC20.Instr.rotL1] (by decide) x hx
theorem eq_8_4 (x : Nat) (hx : x < 2^8) :
    KC20.execute 8 [KC20.Instr.invert, KC20.Instr.rotL1] x = KC20.execute 8 [KC20.Instr.rotL1, KC20.Instr.invert] x :=
  KC21.program_check_sound 8 [KC20.Instr.invert, KC20.Instr.rotL1] [KC20.Instr.rotL1, KC20.Instr.invert] (by decide) x hx
theorem eq_8_5 (x : Nat) (hx : x < 2^8) :
    KC20.execute 8 [KC20.Instr.evenMask] x = KC20.execute 8 [KC20.Instr.evenMask, KC20.Instr.evenMask] x :=
  KC21.program_check_sound 8 [KC20.Instr.evenMask] [KC20.Instr.evenMask, KC20.Instr.evenMask] (by decide) x hx
example : KC21.programCheck 8 [KC20.Instr.orL1] [KC20.Instr.xorL1] = false := by decide
example : KC20.execute 8 [KC20.Instr.orL1] 3 ≠ KC20.execute 8 [KC20.Instr.xorL1] 3 := by decide
example : KC21.programCheck 8 [KC20.Instr.andL1] [KC20.Instr.andR1] = false := by decide
example : KC20.execute 8 [KC20.Instr.andL1] 3 ≠ KC20.execute 8 [KC20.Instr.andR1] 3 := by decide
example : KC21.programCheck 8 [KC20.Instr.andL1] [KC20.Instr.andL1, KC20.Instr.andL1] = false := by decide
example : KC20.execute 8 [KC20.Instr.andL1] 3 ≠ KC20.execute 8 [KC20.Instr.andL1, KC20.Instr.andL1] 3 := by decide
theorem eq_12_0 (x : Nat) (hx : x < 2^12) :
    KC20.execute 12 [] x = KC20.execute 12 [KC20.Instr.invert, KC20.Instr.invert] x :=
  KC21.program_check_sound 12 [] [KC20.Instr.invert, KC20.Instr.invert] (by decide) x hx
theorem eq_12_1 (x : Nat) (hx : x < 2^12) :
    KC20.execute 12 [KC20.Instr.rotL2] x = KC20.execute 12 [KC20.Instr.rotL1, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 12 [KC20.Instr.rotL2] [KC20.Instr.rotL1, KC20.Instr.rotL1] (by decide) x hx
theorem eq_12_2 (x : Nat) (hx : x < 2^12) :
    KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2] x = KC20.execute 12 [KC20.Instr.orL2, KC20.Instr.orL1] x :=
  KC21.program_check_sound 12 [KC20.Instr.orL1, KC20.Instr.orL2] [KC20.Instr.orL2, KC20.Instr.orL1] (by decide) x hx
theorem eq_12_3 (x : Nat) (hx : x < 2^12) :
    KC20.execute 12 [KC20.Instr.rotL1, KC20.Instr.rotL2] x = KC20.execute 12 [KC20.Instr.rotL2, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 12 [KC20.Instr.rotL1, KC20.Instr.rotL2] [KC20.Instr.rotL2, KC20.Instr.rotL1] (by decide) x hx
theorem eq_12_4 (x : Nat) (hx : x < 2^12) :
    KC20.execute 12 [KC20.Instr.invert, KC20.Instr.rotL1] x = KC20.execute 12 [KC20.Instr.rotL1, KC20.Instr.invert] x :=
  KC21.program_check_sound 12 [KC20.Instr.invert, KC20.Instr.rotL1] [KC20.Instr.rotL1, KC20.Instr.invert] (by decide) x hx
theorem eq_12_5 (x : Nat) (hx : x < 2^12) :
    KC20.execute 12 [KC20.Instr.evenMask] x = KC20.execute 12 [KC20.Instr.evenMask, KC20.Instr.evenMask] x :=
  KC21.program_check_sound 12 [KC20.Instr.evenMask] [KC20.Instr.evenMask, KC20.Instr.evenMask] (by decide) x hx
example : KC21.programCheck 12 [KC20.Instr.orL1] [KC20.Instr.xorL1] = false := by decide
example : KC20.execute 12 [KC20.Instr.orL1] 3 ≠ KC20.execute 12 [KC20.Instr.xorL1] 3 := by decide
example : KC21.programCheck 12 [KC20.Instr.andL1] [KC20.Instr.andR1] = false := by decide
example : KC20.execute 12 [KC20.Instr.andL1] 3 ≠ KC20.execute 12 [KC20.Instr.andR1] 3 := by decide
example : KC21.programCheck 12 [KC20.Instr.andL1] [KC20.Instr.andL1, KC20.Instr.andL1] = false := by decide
example : KC20.execute 12 [KC20.Instr.andL1] 3 ≠ KC20.execute 12 [KC20.Instr.andL1, KC20.Instr.andL1] 3 := by decide
theorem eq_16_0 (x : Nat) (hx : x < 2^16) :
    KC20.execute 16 [] x = KC20.execute 16 [KC20.Instr.invert, KC20.Instr.invert] x :=
  KC21.program_check_sound 16 [] [KC20.Instr.invert, KC20.Instr.invert] (by decide) x hx
theorem eq_16_1 (x : Nat) (hx : x < 2^16) :
    KC20.execute 16 [KC20.Instr.rotL2] x = KC20.execute 16 [KC20.Instr.rotL1, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 16 [KC20.Instr.rotL2] [KC20.Instr.rotL1, KC20.Instr.rotL1] (by decide) x hx
theorem eq_16_2 (x : Nat) (hx : x < 2^16) :
    KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2] x = KC20.execute 16 [KC20.Instr.orL2, KC20.Instr.orL1] x :=
  KC21.program_check_sound 16 [KC20.Instr.orL1, KC20.Instr.orL2] [KC20.Instr.orL2, KC20.Instr.orL1] (by decide) x hx
theorem eq_16_3 (x : Nat) (hx : x < 2^16) :
    KC20.execute 16 [KC20.Instr.rotL1, KC20.Instr.rotL2] x = KC20.execute 16 [KC20.Instr.rotL2, KC20.Instr.rotL1] x :=
  KC21.program_check_sound 16 [KC20.Instr.rotL1, KC20.Instr.rotL2] [KC20.Instr.rotL2, KC20.Instr.rotL1] (by decide) x hx
theorem eq_16_4 (x : Nat) (hx : x < 2^16) :
    KC20.execute 16 [KC20.Instr.invert, KC20.Instr.rotL1] x = KC20.execute 16 [KC20.Instr.rotL1, KC20.Instr.invert] x :=
  KC21.program_check_sound 16 [KC20.Instr.invert, KC20.Instr.rotL1] [KC20.Instr.rotL1, KC20.Instr.invert] (by decide) x hx
theorem eq_16_5 (x : Nat) (hx : x < 2^16) :
    KC20.execute 16 [KC20.Instr.evenMask] x = KC20.execute 16 [KC20.Instr.evenMask, KC20.Instr.evenMask] x :=
  KC21.program_check_sound 16 [KC20.Instr.evenMask] [KC20.Instr.evenMask, KC20.Instr.evenMask] (by decide) x hx
example : KC21.programCheck 16 [KC20.Instr.orL1] [KC20.Instr.xorL1] = false := by decide
example : KC20.execute 16 [KC20.Instr.orL1] 3 ≠ KC20.execute 16 [KC20.Instr.xorL1] 3 := by decide
example : KC21.programCheck 16 [KC20.Instr.andL1] [KC20.Instr.andR1] = false := by decide
example : KC20.execute 16 [KC20.Instr.andL1] 3 ≠ KC20.execute 16 [KC20.Instr.andR1] 3 := by decide
example : KC21.programCheck 16 [KC20.Instr.andL1] [KC20.Instr.andL1, KC20.Instr.andL1] = false := by decide
example : KC20.execute 16 [KC20.Instr.andL1] 3 ≠ KC20.execute 16 [KC20.Instr.andL1, KC20.Instr.andL1] 3 := by decide
#print axioms eq_16_2
end KC21Receipts
