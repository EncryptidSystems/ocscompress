/-
  Observed Compressions — executable run on TEST DATA.

  Author: Gregory Disney-Leugers, Encryptid Systems.

  The matrices below are test inputs written by the implementer to exercise the algorithm.
  They are NOT a default system and NOT an instance from the paper. Nothing in the library
  refers to them.
-/
import OcsCompress.Exec

namespace OCS.Exec.Demo

open Matrix

/-- Test data: V = ℚ⁴, P = diag(1,1,1,0), Z = ℚ⁴ (spanned by e₁..e₄), B = span(e₃, e₄).
Observable Z/B ≅ ℚ². -/
def testData : MatData 4 4 2 where
  P := !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 1, 0; 0, 0, 0, 0]
  Zgen := !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 1, 0; 0, 0, 0, 1]
  Bgen := !![0, 0; 0, 0; 1, 0; 0, 1]

/-- Test maps: A fixes e₁,e₂,e₃ and sends e₄ ↦ e₃ (so A B ⊂ B); E sends e₁ ↦ e₁ + e₄, so
E(im P) ⊄ im P (Cor 3.10 does not apply); C := A E, so the raw defect is 0. -/
def tA : Matrix (Fin 4) (Fin 4) ℚ := !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 1, 1; 0, 0, 0, 0]
def tE : Matrix (Fin 4) (Fin 4) ℚ := !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 1, 0; 1, 0, 0, 1]
def tC : Matrix (Fin 4) (Fin 4) ℚ := tA * tE

def runTest : Except String (MatReport 4 4 4) := do
  let S ← mkChecked testData
  return compressRelationM S S S tA tE tC

def runVec : Except String (Fin 4 → ℚ) := do
  let S ← mkChecked testData
  return compressVecM S ![5, -1, 7, 2]

#eval runTest
#eval runVec

/-- Rejected test data: (ii) fails (P = diag(1,0), Z = ℚ², B = 0). -/
def badII : MatData 2 2 1 where
  P := !![1, 0; 0, 0]
  Zgen := !![1, 0; 0, 1]
  Bgen := !![0; 0]

/-- Rejected test data: P² ≠ P. -/
def badIdem : MatData 2 2 1 where
  P := !![2, 0; 0, 2]
  Zgen := !![1, 0; 0, 1]
  Bgen := !![0; 0]

#eval (mkChecked badII).map (fun _ => "accepted")
#eval (mkChecked badIdem).map (fun _ => "accepted")

end OCS.Exec.Demo
