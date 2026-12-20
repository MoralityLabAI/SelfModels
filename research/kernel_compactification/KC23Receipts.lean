/- KC23 universal recurrent-depth receipts (no truth-table enumeration). -/
namespace KC23Receipts
theorem recurrence_8_0 (n x : Nat) (hx : x < 2^8) :
    KC20.execute 8 (KC23.repeated [KC20.Instr.xorL1] n) x =
    KC20.execute 8 (KC23.repeated [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1] n) x :=
  KC23.repeat_checked 8 [KC20.Instr.xorL1] [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1] (by decide) n x hx
example : KC20.execute 8 [KC20.Instr.xorL1] 0 ≠ KC20.execute 8 [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_8_1 (n x : Nat) (hx : x < 2^8) :
    KC20.execute 8 (KC23.repeated [KC20.Instr.orL1] n) x =
    KC20.execute 8 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert] n) x :=
  KC23.repeat_checked 8 [KC20.Instr.orL1] [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert] (by decide) n x hx
example : KC20.execute 8 [KC20.Instr.orL1] 0 ≠ KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.invert] 0 := by decide
theorem recurrence_8_2 (n x : Nat) (hx : x < 2^8) :
    KC20.execute 8 (KC23.repeated [KC20.Instr.andL1] n) x =
    KC20.execute 8 (KC23.repeated [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1] n) x :=
  KC23.repeat_checked 8 [KC20.Instr.andL1] [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1] (by decide) n x hx
example : KC20.execute 8 [KC20.Instr.andL1] 0 ≠ KC20.execute 8 [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_8_3 (n x : Nat) (hx : x < 2^8) :
    KC20.execute 8 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.orL2] n) x =
    KC20.execute 8 (KC23.repeated [KC20.Instr.orL2, KC20.Instr.orL1] n) x :=
  KC23.repeat_checked 8 [KC20.Instr.orL1, KC20.Instr.orL2] [KC20.Instr.orL2, KC20.Instr.orL1] (by decide) n x hx
example : KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2] 0 ≠ KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.orL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_8_4 (n x : Nat) (hx : x < 2^8) :
    KC20.execute 8 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] n) x =
    KC20.execute 8 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert] n) x :=
  KC23.repeat_checked 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert] (by decide) n x hx
example : KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] 0 ≠ KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.invert] 0 := by decide
theorem recurrence_8_5 (n x : Nat) (hx : x < 2^8) :
    KC20.execute 8 (KC23.repeated [KC20.Instr.rotL2] n) x =
    KC20.execute 8 (KC23.repeated [KC20.Instr.rotL1, KC20.Instr.rotL1] n) x :=
  KC23.repeat_checked 8 [KC20.Instr.rotL2] [KC20.Instr.rotL1, KC20.Instr.rotL1] (by decide) n x hx
example : KC20.execute 8 [KC20.Instr.rotL2] 0 ≠ KC20.execute 8 [KC20.Instr.rotL1, KC20.Instr.rotL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_12_0 (n x : Nat) (hx : x < 2^12) :
    KC20.execute 12 (KC23.repeated [KC20.Instr.xorL1] n) x =
    KC20.execute 12 (KC23.repeated [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1] n) x :=
  KC23.repeat_checked 12 [KC20.Instr.xorL1] [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1] (by decide) n x hx
example : KC20.execute 12 [KC20.Instr.xorL1] 0 ≠ KC20.execute 12 [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_12_1 (n x : Nat) (hx : x < 2^12) :
    KC20.execute 12 (KC23.repeated [KC20.Instr.orL1] n) x =
    KC20.execute 12 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert] n) x :=
  KC23.repeat_checked 12 [KC20.Instr.orL1] [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert] (by decide) n x hx
example : KC20.execute 12 [KC20.Instr.orL1] 0 ≠ KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.invert] 0 := by decide
theorem recurrence_12_2 (n x : Nat) (hx : x < 2^12) :
    KC20.execute 12 (KC23.repeated [KC20.Instr.andL1] n) x =
    KC20.execute 12 (KC23.repeated [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1] n) x :=
  KC23.repeat_checked 12 [KC20.Instr.andL1] [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1] (by decide) n x hx
example : KC20.execute 12 [KC20.Instr.andL1] 0 ≠ KC20.execute 12 [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_12_3 (n x : Nat) (hx : x < 2^12) :
    KC20.execute 12 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.orL2] n) x =
    KC20.execute 12 (KC23.repeated [KC20.Instr.orL2, KC20.Instr.orL1] n) x :=
  KC23.repeat_checked 12 [KC20.Instr.orL1, KC20.Instr.orL2] [KC20.Instr.orL2, KC20.Instr.orL1] (by decide) n x hx
example : KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2] 0 ≠ KC20.execute 12 [KC20.Instr.orL2, KC20.Instr.orL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_12_4 (n x : Nat) (hx : x < 2^12) :
    KC20.execute 12 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] n) x =
    KC20.execute 12 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert] n) x :=
  KC23.repeat_checked 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert] (by decide) n x hx
example : KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] 0 ≠ KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.invert] 0 := by decide
theorem recurrence_12_5 (n x : Nat) (hx : x < 2^12) :
    KC20.execute 12 (KC23.repeated [KC20.Instr.rotL2] n) x =
    KC20.execute 12 (KC23.repeated [KC20.Instr.rotL1, KC20.Instr.rotL1] n) x :=
  KC23.repeat_checked 12 [KC20.Instr.rotL2] [KC20.Instr.rotL1, KC20.Instr.rotL1] (by decide) n x hx
example : KC20.execute 12 [KC20.Instr.rotL2] 0 ≠ KC20.execute 12 [KC20.Instr.rotL1, KC20.Instr.rotL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_16_0 (n x : Nat) (hx : x < 2^16) :
    KC20.execute 16 (KC23.repeated [KC20.Instr.xorL1] n) x =
    KC20.execute 16 (KC23.repeated [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1] n) x :=
  KC23.repeat_checked 16 [KC20.Instr.xorL1] [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1] (by decide) n x hx
example : KC20.execute 16 [KC20.Instr.xorL1] 0 ≠ KC20.execute 16 [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.xorL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_16_1 (n x : Nat) (hx : x < 2^16) :
    KC20.execute 16 (KC23.repeated [KC20.Instr.orL1] n) x =
    KC20.execute 16 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert] n) x :=
  KC23.repeat_checked 16 [KC20.Instr.orL1] [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert] (by decide) n x hx
example : KC20.execute 16 [KC20.Instr.orL1] 0 ≠ KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.invert] 0 := by decide
theorem recurrence_16_2 (n x : Nat) (hx : x < 2^16) :
    KC20.execute 16 (KC23.repeated [KC20.Instr.andL1] n) x =
    KC20.execute 16 (KC23.repeated [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1] n) x :=
  KC23.repeat_checked 16 [KC20.Instr.andL1] [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1] (by decide) n x hx
example : KC20.execute 16 [KC20.Instr.andL1] 0 ≠ KC20.execute 16 [KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.andL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_16_3 (n x : Nat) (hx : x < 2^16) :
    KC20.execute 16 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.orL2] n) x =
    KC20.execute 16 (KC23.repeated [KC20.Instr.orL2, KC20.Instr.orL1] n) x :=
  KC23.repeat_checked 16 [KC20.Instr.orL1, KC20.Instr.orL2] [KC20.Instr.orL2, KC20.Instr.orL1] (by decide) n x hx
example : KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2] 0 ≠ KC20.execute 16 [KC20.Instr.orL2, KC20.Instr.orL1, KC20.Instr.invert] 0 := by decide
theorem recurrence_16_4 (n x : Nat) (hx : x < 2^16) :
    KC20.execute 16 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] n) x =
    KC20.execute 16 (KC23.repeated [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert] n) x :=
  KC23.repeat_checked 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert] (by decide) n x hx
example : KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1] 0 ≠ KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1, KC20.Instr.invert, KC20.Instr.invert, KC20.Instr.invert] 0 := by decide
theorem recurrence_16_5 (n x : Nat) (hx : x < 2^16) :
    KC20.execute 16 (KC23.repeated [KC20.Instr.rotL2] n) x =
    KC20.execute 16 (KC23.repeated [KC20.Instr.rotL1, KC20.Instr.rotL1] n) x :=
  KC23.repeat_checked 16 [KC20.Instr.rotL2] [KC20.Instr.rotL1, KC20.Instr.rotL1] (by decide) n x hx
example : KC20.execute 16 [KC20.Instr.rotL2] 0 ≠ KC20.execute 16 [KC20.Instr.rotL1, KC20.Instr.rotL1, KC20.Instr.invert] 0 := by decide
#print axioms recurrence_16_4
end KC23Receipts
