/- Independently checked orbit certificates. -/
namespace KC24Receipts
theorem global_0_full (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) n x) = (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) (KC24.reduced n 0 8) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.xorL1]) (fun y : Nat => y &&& 255) n 0 8 x
    (KC23.program_preserves 8 [KC20.Instr.xorL1]) (by decide) hx
theorem global_0_low (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) n x) = (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) (KC24.reduced n 0 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.xorL1]) (fun y : Nat => y &&& 1) n 0 1 x
    (KC23.program_preserves 8 [KC20.Instr.xorL1]) (by decide) hx
theorem local_8_0_0 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) n 0 = KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.xorL1]) n 0 1 0 (by decide)
theorem local_8_0_1 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) n 1 = KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) (KC24.reduced n 0 8) 1 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.xorL1]) n 0 8 1 (by decide)
theorem local_8_0_2 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) n 255 = KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) (KC24.reduced n 0 8) 255 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.xorL1]) n 0 8 255 (by decide)
theorem local_8_0_3 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) n 172 = KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) (KC24.reduced n 0 8) 172 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.xorL1]) n 0 8 172 (by decide)
theorem local_8_0_4 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) n 128 = KC23.iterate (KC20.execute 8 [KC20.Instr.xorL1]) (KC24.reduced n 0 1) 128 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.xorL1]) n 0 1 128 (by decide)
theorem global_1_full (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) n x) = (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) (KC24.reduced n 7 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.orL1]) (fun y : Nat => y &&& 255) n 7 1 x
    (KC23.program_preserves 8 [KC20.Instr.orL1]) (by decide) hx
theorem global_1_low (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) n x) = (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) (KC24.reduced n 0 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.orL1]) (fun y : Nat => y &&& 1) n 0 1 x
    (KC23.program_preserves 8 [KC20.Instr.orL1]) (by decide) hx
theorem local_8_1_0 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) n 0 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1]) n 0 1 0 (by decide)
theorem local_8_1_1 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) n 1 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) (KC24.reduced n 7 1) 1 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1]) n 7 1 1 (by decide)
theorem local_8_1_2 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) n 255 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 255 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1]) n 0 1 255 (by decide)
theorem local_8_1_3 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) n 172 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) (KC24.reduced n 1 1) 172 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1]) n 1 1 172 (by decide)
theorem local_8_1_4 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) n 128 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 128 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1]) n 0 1 128 (by decide)
theorem global_2_full (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) n x) = (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) (KC24.reduced n 8 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.andL1]) (fun y : Nat => y &&& 255) n 8 1 x
    (KC23.program_preserves 8 [KC20.Instr.andL1]) (by decide) hx
theorem global_2_low (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) n x) = (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) (KC24.reduced n 1 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.andL1]) (fun y : Nat => y &&& 1) n 1 1 x
    (KC23.program_preserves 8 [KC20.Instr.andL1]) (by decide) hx
theorem local_8_2_0 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) n 0 = KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.andL1]) n 0 1 0 (by decide)
theorem local_8_2_1 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) n 1 = KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) (KC24.reduced n 1 1) 1 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.andL1]) n 1 1 1 (by decide)
theorem local_8_2_2 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) n 255 = KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) (KC24.reduced n 8 1) 255 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.andL1]) n 8 1 255 (by decide)
theorem local_8_2_3 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) n 172 = KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) (KC24.reduced n 2 1) 172 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.andL1]) n 2 1 172 (by decide)
theorem local_8_2_4 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) n 128 = KC23.iterate (KC20.execute 8 [KC20.Instr.andL1]) (KC24.reduced n 1 1) 128 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.andL1]) n 1 1 128 (by decide)
theorem global_3_full (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n x) = (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 3 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (fun y : Nat => y &&& 255) n 3 1 x
    (KC23.program_preserves 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (by decide) hx
theorem global_3_low (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n x) = (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (fun y : Nat => y &&& 1) n 0 1 x
    (KC23.program_preserves 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (by decide) hx
theorem local_8_3_0 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 0 (by decide)
theorem local_8_3_1 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 1 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 3 1) 1 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 3 1 1 (by decide)
theorem local_8_3_2 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 255 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 255 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 255 (by decide)
theorem local_8_3_3 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 172 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 1 1) 172 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 1 1 172 (by decide)
theorem local_8_3_4 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 128 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 128 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 128 (by decide)
theorem global_4_full (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n x) = (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 9 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (fun y : Nat => y &&& 255) n 9 1 x
    (KC23.program_preserves 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (by decide) hx
theorem global_4_low (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n x) = (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 1 1) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (fun y : Nat => y &&& 1) n 1 1 x
    (KC23.program_preserves 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (by decide) hx
theorem local_8_4_0 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 0 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 0 1 0 (by decide)
theorem local_8_4_1 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 1 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 8 1) 1 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 8 1 1 (by decide)
theorem local_8_4_2 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 255 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 2 1) 255 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 2 1 255 (by decide)
theorem local_8_4_3 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 172 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 8 1) 172 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 8 1 172 (by decide)
theorem local_8_4_4 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 128 = KC23.iterate (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 1 1) 128 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 1 1 128 (by decide)
theorem global_5_full (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) n x) = (fun y : Nat => y &&& 255) (KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) (KC24.reduced n 0 4) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.rotL2]) (fun y : Nat => y &&& 255) n 0 4 x
    (KC23.program_preserves 8 [KC20.Instr.rotL2]) (by decide) hx
theorem global_5_low (n x : Nat) (hx : x < 2^8) :
    (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) n x) = (fun y : Nat => y &&& 1) (KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) (KC24.reduced n 0 4) x) :=
  KC24.global_checked_skip 8 (KC20.execute 8 [KC20.Instr.rotL2]) (fun y : Nat => y &&& 1) n 0 4 x
    (KC23.program_preserves 8 [KC20.Instr.rotL2]) (by decide) hx
theorem local_8_5_0 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) n 0 = KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.rotL2]) n 0 1 0 (by decide)
theorem local_8_5_1 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) n 1 = KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) (KC24.reduced n 0 4) 1 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.rotL2]) n 0 4 1 (by decide)
theorem local_8_5_2 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) n 255 = KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) (KC24.reduced n 0 1) 255 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.rotL2]) n 0 1 255 (by decide)
theorem local_8_5_3 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) n 172 = KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) (KC24.reduced n 0 4) 172 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.rotL2]) n 0 4 172 (by decide)
theorem local_8_5_4 (n : Nat) :
    KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) n 128 = KC23.iterate (KC20.execute 8 [KC20.Instr.rotL2]) (KC24.reduced n 0 4) 128 :=
  KC24.local_skip (KC20.execute 8 [KC20.Instr.rotL2]) n 0 4 128 (by decide)
theorem local_12_0_0 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) n 0 = KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.xorL1]) n 0 1 0 (by decide)
theorem local_12_0_1 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) n 1 = KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) (KC24.reduced n 0 16) 1 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.xorL1]) n 0 16 1 (by decide)
theorem local_12_0_2 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) n 4095 = KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) (KC24.reduced n 0 16) 4095 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.xorL1]) n 0 16 4095 (by decide)
theorem local_12_0_3 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) n 2764 = KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) (KC24.reduced n 0 16) 2764 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.xorL1]) n 0 16 2764 (by decide)
theorem local_12_0_4 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) n 2048 = KC23.iterate (KC20.execute 12 [KC20.Instr.xorL1]) (KC24.reduced n 0 1) 2048 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.xorL1]) n 0 1 2048 (by decide)
theorem local_12_1_0 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) n 0 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1]) n 0 1 0 (by decide)
theorem local_12_1_1 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) n 1 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) (KC24.reduced n 11 1) 1 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1]) n 11 1 1 (by decide)
theorem local_12_1_2 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) n 4095 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 4095 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1]) n 0 1 4095 (by decide)
theorem local_12_1_3 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) n 2764 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) (KC24.reduced n 2 1) 2764 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1]) n 2 1 2764 (by decide)
theorem local_12_1_4 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) n 2048 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 2048 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1]) n 0 1 2048 (by decide)
theorem local_12_2_0 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) n 0 = KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.andL1]) n 0 1 0 (by decide)
theorem local_12_2_1 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) n 1 = KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) (KC24.reduced n 1 1) 1 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.andL1]) n 1 1 1 (by decide)
theorem local_12_2_2 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) n 4095 = KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) (KC24.reduced n 12 1) 4095 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.andL1]) n 12 1 4095 (by decide)
theorem local_12_2_3 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) n 2764 = KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) (KC24.reduced n 2 1) 2764 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.andL1]) n 2 1 2764 (by decide)
theorem local_12_2_4 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) n 2048 = KC23.iterate (KC20.execute 12 [KC20.Instr.andL1]) (KC24.reduced n 1 1) 2048 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.andL1]) n 1 1 2048 (by decide)
theorem local_12_3_0 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 0 (by decide)
theorem local_12_3_1 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 1 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 4 1) 1 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 4 1 1 (by decide)
theorem local_12_3_2 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 4095 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 4095 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 4095 (by decide)
theorem local_12_3_3 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 2764 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 1 1) 2764 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 1 1 2764 (by decide)
theorem local_12_3_4 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 2048 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 2048 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 2048 (by decide)
theorem local_12_4_0 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 0 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 0 1 0 (by decide)
theorem local_12_4_1 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 1 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 4 8) 1 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 4 8 1 (by decide)
theorem local_12_4_2 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 4095 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 2 1) 4095 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 2 1 4095 (by decide)
theorem local_12_4_3 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 2764 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 4 8) 2764 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 4 8 2764 (by decide)
theorem local_12_4_4 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 2048 = KC23.iterate (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 1 1) 2048 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 1 1 2048 (by decide)
theorem local_12_5_0 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) n 0 = KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.rotL2]) n 0 1 0 (by decide)
theorem local_12_5_1 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) n 1 = KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) (KC24.reduced n 0 6) 1 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.rotL2]) n 0 6 1 (by decide)
theorem local_12_5_2 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) n 4095 = KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) (KC24.reduced n 0 1) 4095 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.rotL2]) n 0 1 4095 (by decide)
theorem local_12_5_3 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) n 2764 = KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) (KC24.reduced n 0 6) 2764 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.rotL2]) n 0 6 2764 (by decide)
theorem local_12_5_4 (n : Nat) :
    KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) n 2048 = KC23.iterate (KC20.execute 12 [KC20.Instr.rotL2]) (KC24.reduced n 0 6) 2048 :=
  KC24.local_skip (KC20.execute 12 [KC20.Instr.rotL2]) n 0 6 2048 (by decide)
theorem local_16_0_0 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) n 0 = KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.xorL1]) n 0 1 0 (by decide)
theorem local_16_0_1 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) n 1 = KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) (KC24.reduced n 0 16) 1 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.xorL1]) n 0 16 1 (by decide)
theorem local_16_0_2 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) n 65535 = KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) (KC24.reduced n 0 16) 65535 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.xorL1]) n 0 16 65535 (by decide)
theorem local_16_0_3 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) n 44236 = KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) (KC24.reduced n 0 16) 44236 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.xorL1]) n 0 16 44236 (by decide)
theorem local_16_0_4 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) n 32768 = KC23.iterate (KC20.execute 16 [KC20.Instr.xorL1]) (KC24.reduced n 0 1) 32768 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.xorL1]) n 0 1 32768 (by decide)
theorem local_16_1_0 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) n 0 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1]) n 0 1 0 (by decide)
theorem local_16_1_1 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) n 1 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) (KC24.reduced n 15 1) 1 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1]) n 15 1 1 (by decide)
theorem local_16_1_2 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) n 65535 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 65535 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1]) n 0 1 65535 (by decide)
theorem local_16_1_3 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) n 44236 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) (KC24.reduced n 2 1) 44236 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1]) n 2 1 44236 (by decide)
theorem local_16_1_4 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) n 32768 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1]) (KC24.reduced n 0 1) 32768 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1]) n 0 1 32768 (by decide)
theorem local_16_2_0 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) n 0 = KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.andL1]) n 0 1 0 (by decide)
theorem local_16_2_1 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) n 1 = KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) (KC24.reduced n 1 1) 1 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.andL1]) n 1 1 1 (by decide)
theorem local_16_2_2 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) n 65535 = KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) (KC24.reduced n 16 1) 65535 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.andL1]) n 16 1 65535 (by decide)
theorem local_16_2_3 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) n 44236 = KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) (KC24.reduced n 2 1) 44236 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.andL1]) n 2 1 44236 (by decide)
theorem local_16_2_4 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) n 32768 = KC23.iterate (KC20.execute 16 [KC20.Instr.andL1]) (KC24.reduced n 1 1) 32768 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.andL1]) n 1 1 32768 (by decide)
theorem local_16_3_0 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 0 (by decide)
theorem local_16_3_1 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 1 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 5 1) 1 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 5 1 1 (by decide)
theorem local_16_3_2 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 65535 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 65535 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 65535 (by decide)
theorem local_16_3_3 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 44236 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 1 1) 44236 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 1 1 44236 (by decide)
theorem local_16_3_4 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 32768 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) (KC24.reduced n 0 1) 32768 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.orL2]) n 0 1 32768 (by decide)
theorem local_16_4_0 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 0 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 0 1 0 (by decide)
theorem local_16_4_1 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 1 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 16 1) 1 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 16 1 1 (by decide)
theorem local_16_4_2 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 65535 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 2 1) 65535 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 2 1 65535 (by decide)
theorem local_16_4_3 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 44236 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 16 1) 44236 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 16 1 44236 (by decide)
theorem local_16_4_4 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 32768 = KC23.iterate (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC24.reduced n 1 1) 32768 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) n 1 1 32768 (by decide)
theorem local_16_5_0 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) n 0 = KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) (KC24.reduced n 0 1) 0 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.rotL2]) n 0 1 0 (by decide)
theorem local_16_5_1 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) n 1 = KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) (KC24.reduced n 0 8) 1 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.rotL2]) n 0 8 1 (by decide)
theorem local_16_5_2 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) n 65535 = KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) (KC24.reduced n 0 1) 65535 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.rotL2]) n 0 1 65535 (by decide)
theorem local_16_5_3 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) n 44236 = KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) (KC24.reduced n 0 8) 44236 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.rotL2]) n 0 8 44236 (by decide)
theorem local_16_5_4 (n : Nat) :
    KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) n 32768 = KC23.iterate (KC20.execute 16 [KC20.Instr.rotL2]) (KC24.reduced n 0 8) 32768 :=
  KC24.local_skip (KC20.execute 16 [KC20.Instr.rotL2]) n 0 8 32768 (by decide)
#print axioms local_16_0_1
end KC24Receipts
