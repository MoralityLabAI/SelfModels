/- Concrete receipts generated from KC20 exact synthesis and verification. -/
example : KC20.checkFinite 6 (KC20.execute 6 []) (KC20.execute 6 []) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.orL2]) (KC20.execute 6 [KC20.Instr.orL2]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.xorR2]) (KC20.execute 6 [KC20.Instr.xorR2]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.andL1]) (KC20.execute 6 [KC20.Instr.andL1]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.rotL2]) (KC20.execute 6 [KC20.Instr.rotL2]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.invert]) (KC20.execute 6 [KC20.Instr.invert]) = true := by decide
example : (KC20.execute 6 [KC20.Instr.andR1]) 3 = 1 := by decide
example : (KC20.execute 6 [KC20.Instr.orL2, KC20.Instr.andR1]) 3 = 7 := by decide
example : (KC20.execute 6 [KC20.Instr.andR1]) 3 ≠ (KC20.execute 6 [KC20.Instr.orL2, KC20.Instr.andR1]) 3 := by decide
example : (KC20.execute 6 [KC20.Instr.orR1]) 1 = 1 := by decide
example : (KC20.execute 6 [KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 3 := by decide
example : (KC20.execute 6 [KC20.Instr.orR1]) 1 ≠ (KC20.execute 6 [KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2]) 3 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.andL1]) 3 = 8 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2]) 3 ≠ (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.andL1]) 3 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 0 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.andL1]) 0 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 0 ≠ (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.andL1]) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2]) 0 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL1]) 0 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2]) 0 ≠ (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL1]) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 2 = 61 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL1]) 2 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 2 ≠ (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL1]) 2 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 0 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 0 ≠ (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.orR1]) 1 = 1 := by decide
example : (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 1 = 2 := by decide
example : (KC20.execute 6 [KC20.Instr.orR1]) 1 ≠ (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 1 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2]) 1 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2]) 1 ≠ (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 0 = 63 := by decide
example : (KC20.increment 6) 0 = 1 := by decide
example : (KC20.execute 6 [KC20.Instr.invert]) 0 ≠ (KC20.increment 6) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.orL2]) 1 = 5 := by decide
example : (KC20.conjunction 6) 1 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.orL2]) 1 ≠ (KC20.conjunction 6) 1 := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.orL2, KC20.Instr.andR1]) (KC20.execute 6 [KC20.Instr.orL2, KC20.Instr.andR1]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.xorL1, KC20.Instr.orR1]) (KC20.execute 6 [KC20.Instr.xorL1, KC20.Instr.orR1]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.andL1]) (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.andL1]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL1]) (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL1]) = true := by decide
example : (KC20.execute 6 [KC20.Instr.orR1, KC20.Instr.invert]) 0 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.orR1, KC20.Instr.invert]) 0 ≠ (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL2]) 0 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL2]) 0 ≠ (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.xorR2]) 0 = 48 := by decide
example : (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 0 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.xorR2]) 0 ≠ (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2, KC20.Instr.orL1]) 1 = 0 := by decide
example : (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2, KC20.Instr.orL1]) 1 ≠ (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 6 [KC20.Instr.xorL1, KC20.Instr.rotL2]) 1 = 12 := by decide
example : (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 6 [KC20.Instr.xorL1, KC20.Instr.rotL2]) 1 ≠ (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 6 [KC20.Instr.orL2, KC20.Instr.shR2]) 1 = 1 := by decide
example : (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 6 [KC20.Instr.orL2, KC20.Instr.shR2]) 1 ≠ (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2, KC20.Instr.orL2]) 0 = 0 := by decide
example : (KC20.increment 6) 0 = 1 := by decide
example : (KC20.execute 6 [KC20.Instr.shR2, KC20.Instr.orL2]) 0 ≠ (KC20.increment 6) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.xorR2, KC20.Instr.xorR2]) 0 = 0 := by decide
example : (KC20.increment 6) 0 = 1 := by decide
example : (KC20.execute 6 [KC20.Instr.xorR2, KC20.Instr.xorR2]) 0 ≠ (KC20.increment 6) 0 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.xorL1]) 2 = 7 := by decide
example : (KC20.increment 6) 2 = 3 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.xorL1]) 2 ≠ (KC20.increment 6) 2 := by decide
example : (KC20.execute 6 [KC20.Instr.evenMask, KC20.Instr.andL1]) 3 = 0 := by decide
example : (KC20.conjunction 6) 3 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.evenMask, KC20.Instr.andL1]) 3 ≠ (KC20.conjunction 6) 3 := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC20.execute 6 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) = true := by decide
example : KC20.checkFinite 6 (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) (KC20.execute 6 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) = true := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL2, KC20.Instr.xorL1]) 2 = 7 := by decide
example : (KC20.increment 6) 2 = 3 := by decide
example : (KC20.execute 6 [KC20.Instr.invert, KC20.Instr.orL2, KC20.Instr.xorL1]) 2 ≠ (KC20.increment 6) 2 := by decide
example : (KC20.execute 6 [KC20.Instr.andR1, KC20.Instr.orL2, KC20.Instr.orL2]) 3 = 21 := by decide
example : (KC20.conjunction 6) 3 = 63 := by decide
example : (KC20.execute 6 [KC20.Instr.andR1, KC20.Instr.orL2, KC20.Instr.orL2]) 3 ≠ (KC20.conjunction 6) 3 := by decide
example : KC20.checkFinite 8 (KC20.execute 8 []) (KC20.execute 8 []) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.orL2]) (KC20.execute 8 [KC20.Instr.orL2]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.xorR2]) (KC20.execute 8 [KC20.Instr.xorR2]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.andL1]) (KC20.execute 8 [KC20.Instr.andL1]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.rotL2]) (KC20.execute 8 [KC20.Instr.rotL2]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.invert]) (KC20.execute 8 [KC20.Instr.invert]) = true := by decide
example : (KC20.execute 8 [KC20.Instr.andR1]) 3 = 1 := by decide
example : (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.andR1]) 3 = 7 := by decide
example : (KC20.execute 8 [KC20.Instr.andR1]) 3 ≠ (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.andR1]) 3 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1]) 1 = 3 := by decide
example : (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.andR1]) 1 = 0 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1]) 1 ≠ (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.andR1]) 1 := by decide
example : (KC20.execute 8 [KC20.Instr.xorL1]) 2 = 6 := by decide
example : (KC20.execute 8 [KC20.Instr.xorL1, KC20.Instr.orR1]) 2 = 7 := by decide
example : (KC20.execute 8 [KC20.Instr.xorL1]) 2 ≠ (KC20.execute 8 [KC20.Instr.xorL1, KC20.Instr.orR1]) 2 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1]) 2 = 6 := by decide
example : (KC20.execute 8 [KC20.Instr.xorL1, KC20.Instr.orR1]) 2 = 7 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1]) 2 ≠ (KC20.execute 8 [KC20.Instr.xorL1, KC20.Instr.orR1]) 2 := by decide
example : (KC20.execute 8 [KC20.Instr.andL1]) 3 = 2 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.andL1]) 3 = 8 := by decide
example : (KC20.execute 8 [KC20.Instr.andL1]) 3 ≠ (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.andL1]) 3 := by decide
example : (KC20.execute 8 [KC20.Instr.invert]) 2 = 253 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orL1]) 2 = 255 := by decide
example : (KC20.execute 8 [KC20.Instr.invert]) 2 ≠ (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orL1]) 2 := by decide
example : (KC20.execute 8 [KC20.Instr.xorL1]) 1 = 3 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 8 [KC20.Instr.xorL1]) 1 ≠ (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 8 [KC20.Instr.shR2]) 1 = 0 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 8 [KC20.Instr.shR2]) 1 ≠ (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 8 [KC20.Instr.orR1]) 1 = 1 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 8 [KC20.Instr.orR1]) 1 ≠ (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 8 [KC20.Instr.invert]) 0 = 255 := by decide
example : (KC20.increment 8) 0 = 1 := by decide
example : (KC20.execute 8 [KC20.Instr.invert]) 0 ≠ (KC20.increment 8) 0 := by decide
example : (KC20.execute 8 [KC20.Instr.orL2]) 1 = 5 := by decide
example : (KC20.conjunction 8) 1 = 0 := by decide
example : (KC20.execute 8 [KC20.Instr.orL2]) 1 ≠ (KC20.conjunction 8) 1 := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.andR1]) (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.andR1]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.xorL1, KC20.Instr.orR1]) (KC20.execute 8 [KC20.Instr.xorL1, KC20.Instr.orR1]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.andL1]) (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.andL1]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orL1]) (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orL1]) = true := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.andR1]) 0 = 127 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 = 0 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.andR1]) 0 ≠ (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 := by decide
example : (KC20.execute 8 [KC20.Instr.xorR2, KC20.Instr.andL1]) 1 = 0 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 1 = 2 := by decide
example : (KC20.execute 8 [KC20.Instr.xorR2, KC20.Instr.andL1]) 1 ≠ (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 1 := by decide
example : (KC20.execute 8 [KC20.Instr.orR1, KC20.Instr.xorL1]) 1 = 3 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 1 = 2 := by decide
example : (KC20.execute 8 [KC20.Instr.orR1, KC20.Instr.xorL1]) 1 ≠ (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 1 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orL2]) 0 = 255 := by decide
example : (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 = 0 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orL2]) 0 ≠ (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) 0 := by decide
example : (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.orR1]) 1 = 7 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 = 14 := by decide
example : (KC20.execute 8 [KC20.Instr.orL2, KC20.Instr.orR1]) 1 ≠ (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 1 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orR1]) 0 = 255 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 0 = 0 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.orR1]) 0 ≠ (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 0 := by decide
example : (KC20.execute 8 [KC20.Instr.xorR2, KC20.Instr.xorR2]) 0 = 0 := by decide
example : (KC20.increment 8) 0 = 1 := by decide
example : (KC20.execute 8 [KC20.Instr.xorR2, KC20.Instr.xorR2]) 0 ≠ (KC20.increment 8) 0 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.xorL1]) 2 = 7 := by decide
example : (KC20.increment 8) 2 = 3 := by decide
example : (KC20.execute 8 [KC20.Instr.invert, KC20.Instr.xorL1]) 2 ≠ (KC20.increment 8) 2 := by decide
example : (KC20.execute 8 [KC20.Instr.evenMask, KC20.Instr.andL1]) 3 = 0 := by decide
example : (KC20.conjunction 8) 3 = 255 := by decide
example : (KC20.execute 8 [KC20.Instr.evenMask, KC20.Instr.andL1]) 3 ≠ (KC20.conjunction 8) 3 := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) (KC20.execute 8 [KC20.Instr.orL1, KC20.Instr.xorR2, KC20.Instr.andL1]) = true := by decide
example : KC20.checkFinite 8 (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) = true := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.orL1, KC20.Instr.orR1]) 7 = 62 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 7 = 54 := by decide
example : (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.orL1, KC20.Instr.orR1]) 7 ≠ (KC20.execute 8 [KC20.Instr.rotL2, KC20.Instr.xorL1, KC20.Instr.orR1]) 7 := by decide
example : (KC20.execute 8 [KC20.Instr.andL1, KC20.Instr.andL1]) 3 = 0 := by decide
example : (KC20.conjunction 8) 3 = 255 := by decide
example : (KC20.execute 8 [KC20.Instr.andL1, KC20.Instr.andL1]) 3 ≠ (KC20.conjunction 8) 3 := by decide
