/- KC26 concrete finite region and delayed counterexample certificates. -/
namespace KC26Receipts
def region_0_0_exact_2 : List Nat := [157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191]
theorem region_0_0_exact_2_sound (x y : Nat) (hx : x ∈ region_0_0_exact_2)
    (hy : KC26.Reach (KC26.moves 0) x y) : (KC26.obs 0) y = 2 :=
  KC26.checked_invariant (KC26.moves 0) (KC26.obs 0) region_0_0_exact_2 2 (by decide) x y hx hy
def region_0_0_robust_2 : List Nat := [161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191]
theorem region_0_0_robust_2_sound (x y : Nat) (hx : x ∈ region_0_0_robust_2)
    (hy : KC26.Reach (KC26.uncertain 0) x y) : (KC26.obs 0) y = 2 :=
  KC26.checked_invariant (KC26.uncertain 0) (KC26.obs 0) region_0_0_robust_2 2 (by decide) x y hx hy
def region_0_1_exact_1 : List Nat := [128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255]
theorem region_0_1_exact_1_sound (x y : Nat) (hx : x ∈ region_0_1_exact_1)
    (hy : KC26.Reach (KC26.moves 0) x y) : (KC26.obs 1) y = 1 :=
  KC26.checked_invariant (KC26.moves 0) (KC26.obs 1) region_0_1_exact_1 1 (by decide) x y hx hy
def region_0_1_robust_1 : List Nat := [128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255]
theorem region_0_1_robust_1_sound (x y : Nat) (hx : x ∈ region_0_1_robust_1)
    (hy : KC26.Reach (KC26.uncertain 0) x y) : (KC26.obs 1) y = 1 :=
  KC26.checked_invariant (KC26.uncertain 0) (KC26.obs 1) region_0_1_robust_1 1 (by decide) x y hx hy
theorem bad_2_0_exact : KC26.Reach (KC26.moves 2) 0 64 :=
  KC26.path_sound (KC26.moves 2) 0 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64] 64 (by decide)
example : (KC26.obs 0) 0 ≠ (KC26.obs 0) 64 := by decide
theorem bad_2_0_robust : KC26.Reach (KC26.uncertain 2) 0 64 :=
  KC26.path_sound (KC26.uncertain 2) 0 [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 64] 64 (by decide)
example : (KC26.obs 0) 0 ≠ (KC26.obs 0) 64 := by decide
theorem bad_2_1_exact : KC26.Reach (KC26.moves 2) 0 128 :=
  KC26.path_sound (KC26.moves 2) 0 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128] 128 (by decide)
example : (KC26.obs 1) 0 ≠ (KC26.obs 1) 128 := by decide
theorem bad_2_1_robust : KC26.Reach (KC26.uncertain 2) 0 128 :=
  KC26.path_sound (KC26.uncertain 2) 0 [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81, 85, 89, 93, 97, 101, 105, 109, 113, 117, 121, 125, 128] 128 (by decide)
example : (KC26.obs 1) 0 ≠ (KC26.obs 1) 128 := by decide
def region_3_0_exact_2 : List Nat := [128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159]
theorem region_3_0_exact_2_sound (x y : Nat) (hx : x ∈ region_3_0_exact_2)
    (hy : KC26.Reach (KC26.moves 3) x y) : (KC26.obs 0) y = 2 :=
  KC26.checked_invariant (KC26.moves 3) (KC26.obs 0) region_3_0_exact_2 2 (by decide) x y hx hy
theorem bad_3_0_exact : KC26.Reach (KC26.moves 3) 0 64 :=
  KC26.path_sound (KC26.moves 3) 0 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64] 64 (by decide)
example : (KC26.obs 0) 0 ≠ (KC26.obs 0) 64 := by decide
theorem bad_3_0_robust : KC26.Reach (KC26.uncertain 3) 0 64 :=
  KC26.path_sound (KC26.uncertain 3) 0 [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 64] 64 (by decide)
example : (KC26.obs 0) 0 ≠ (KC26.obs 0) 64 := by decide
def region_3_1_exact_1 : List Nat := [128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255]
theorem region_3_1_exact_1_sound (x y : Nat) (hx : x ∈ region_3_1_exact_1)
    (hy : KC26.Reach (KC26.moves 3) x y) : (KC26.obs 1) y = 1 :=
  KC26.checked_invariant (KC26.moves 3) (KC26.obs 1) region_3_1_exact_1 1 (by decide) x y hx hy
theorem bad_3_1_exact : KC26.Reach (KC26.moves 3) 0 136 :=
  KC26.path_sound (KC26.moves 3) 0 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 136] 136 (by decide)
example : (KC26.obs 1) 0 ≠ (KC26.obs 1) 136 := by decide
def region_3_1_robust_1 : List Nat := [130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255]
theorem region_3_1_robust_1_sound (x y : Nat) (hx : x ∈ region_3_1_robust_1)
    (hy : KC26.Reach (KC26.uncertain 3) x y) : (KC26.obs 1) y = 1 :=
  KC26.checked_invariant (KC26.uncertain 3) (KC26.obs 1) region_3_1_robust_1 1 (by decide) x y hx hy
theorem bad_3_1_robust : KC26.Reach (KC26.uncertain 3) 0 134 :=
  KC26.path_sound (KC26.uncertain 3) 0 [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81, 85, 89, 93, 96, 134] 134 (by decide)
example : (KC26.obs 1) 0 ≠ (KC26.obs 1) 134 := by decide
def region_4_0_exact_0 : List Nat := [0]
theorem region_4_0_exact_0_sound (x y : Nat) (hx : x ∈ region_4_0_exact_0)
    (hy : KC26.Reach (KC26.moves 4) x y) : (KC26.obs 0) y = 0 :=
  KC26.checked_invariant (KC26.moves 4) (KC26.obs 0) region_4_0_exact_0 0 (by decide) x y hx hy
theorem bad_4_0_exact : KC26.Reach (KC26.moves 4) 1 99 :=
  KC26.path_sound (KC26.moves 4) 1 [3, 5, 15, 31, 33, 99] 99 (by decide)
example : (KC26.obs 0) 1 ≠ (KC26.obs 0) 99 := by decide
def region_4_1_exact_0 : List Nat := [0]
theorem region_4_1_exact_0_sound (x y : Nat) (hx : x ∈ region_4_1_exact_0)
    (hy : KC26.Reach (KC26.moves 4) x y) : (KC26.obs 1) y = 0 :=
  KC26.checked_invariant (KC26.moves 4) (KC26.obs 1) region_4_1_exact_0 0 (by decide) x y hx hy
theorem bad_4_1_exact : KC26.Reach (KC26.moves 4) 1 195 :=
  KC26.path_sound (KC26.moves 4) 1 [3, 7, 9, 27, 63, 65, 195] 195 (by decide)
example : (KC26.obs 1) 1 ≠ (KC26.obs 1) 195 := by decide
theorem bad_4_1_robust : KC26.Reach (KC26.uncertain 4) 0 128 :=
  KC26.path_sound (KC26.uncertain 4) 0 [2, 8, 24, 42, 128] 128 (by decide)
example : (KC26.obs 1) 0 ≠ (KC26.obs 1) 128 := by decide
def region_4_2_exact_0 : List Nat := [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 156, 158, 160, 162, 164, 166, 168, 170, 172, 174, 176, 178, 180, 182, 184, 186, 188, 190, 192, 194, 196, 198, 200, 202, 204, 206, 208, 210, 212, 214, 216, 218, 220, 222, 224, 226, 228, 230, 232, 234, 236, 238, 240, 242, 244, 246, 248, 250, 252, 254]
theorem region_4_2_exact_0_sound (x y : Nat) (hx : x ∈ region_4_2_exact_0)
    (hy : KC26.Reach (KC26.moves 4) x y) : (KC26.obs 2) y = 0 :=
  KC26.checked_invariant (KC26.moves 4) (KC26.obs 2) region_4_2_exact_0 0 (by decide) x y hx hy
end KC26Receipts
