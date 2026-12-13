/-
  Observed Compressions — concrete executable layer for §3.

  Author: Gregory Disney-Leugers, Encryptid Systems.
  Source of the mathematics: "Observed Compressions", Gregory Disney-Leugers,
  Encryptid Systems, 10 November 2026, §3. The *presentation* below is NOT the paper's.

  IMPLEMENTER CHOICES (all of them; none is the author's):
  * EC1. Field F = ℚ (characteristic 0, exact arithmetic).
  * EC2. V = ℚⁿ = `Fin n → ℚ`, i.e. a finite-dimensional space given with a basis.
  * EC3. P is an n × n matrix acting by `mulVec`.
  * EC4. Z and B are given by spanning lists, stored as the columns of
    `Zgen : n × kZ` and `Bgen : n × kB`; Z := column span of Zgen, B := column span of Bgen.
  * EC5. The conditions of Def 3.1 are CHECKED, never assumed:
      P² = P is checked by exact matrix equality; B ⊂ Z, PZ ⊂ Z, PB ⊂ B, (1−P)Z ⊂ B
      are checked through coefficient certificates X with an exact matrix equation
      (e.g. (1 − P)·Zgen = Bgen·X_ii). `check_sound` proves that a passing check gives a
      `System ℚ (Fin n → ℚ)` in the sense of Def 3.1.
  * EC6. Certificates are produced by an exact Gaussian elimination over ℚ (`solve`). The
    solver is UNTRUSTED: its output is only used after `check` verifies it. Completeness
    of the solver is not proved; a failed check is reported as "not verified".
  * EC7. An element z ∈ Z is given by its coefficients c over the spanning list
    (z = Zgen·c), so z ∈ Z holds by construction.
  * EC8. Admissibility of a matrix A between two checked systems is also checked by
    certificates (A·Zgenⱼ = Zgenᵢ·X, A·Bgenⱼ = Bgenᵢ·Y).
  * EC9. Linear maps Vⱼ → Vᵢ are nᵢ × nⱼ matrices.
  No default system is defined; every entry point takes all of (n, P, Zgen, Bgen).
-/
import OcsCompress.System

namespace OCS.Exec

set_option linter.unusedSimpArgs false

open Matrix

/-- EC2–EC4: the raw presentation of a candidate system (V = ℚⁿ, P, Z, B). -/
structure MatData (n kZ kB : ℕ) where
  P : Matrix (Fin n) (Fin n) ℚ
  Zgen : Matrix (Fin n) (Fin kZ) ℚ
  Bgen : Matrix (Fin n) (Fin kB) ℚ
deriving Repr

/-- EC5: coefficient certificates for B ⊂ Z, (i) and (ii). -/
structure Cert {n kZ kB : ℕ} (d : MatData n kZ kB) where
  XBZ : Matrix (Fin kZ) (Fin kB) ℚ   -- Bgen = Zgen · XBZ
  XPZ : Matrix (Fin kZ) (Fin kZ) ℚ   -- P · Zgen = Zgen · XPZ
  XPB : Matrix (Fin kB) (Fin kB) ℚ   -- P · Bgen = Bgen · XPB
  XII : Matrix (Fin kB) (Fin kZ) ℚ   -- (1 − P) · Zgen = Bgen · XII

variable {n kZ kB : ℕ}

def checkIdem (d : MatData n kZ kB) : Bool := decide (d.P * d.P = d.P)
def checkBZ (d : MatData n kZ kB) (c : Cert d) : Bool := decide (d.Bgen = d.Zgen * c.XBZ)
def checkPZ (d : MatData n kZ kB) (c : Cert d) : Bool := decide (d.P * d.Zgen = d.Zgen * c.XPZ)
def checkPB (d : MatData n kZ kB) (c : Cert d) : Bool := decide (d.P * d.Bgen = d.Bgen * c.XPB)
def checkII (d : MatData n kZ kB) (c : Cert d) : Bool :=
  decide ((1 - d.P) * d.Zgen = d.Bgen * c.XII)

/-- All conditions of Def 3.1, checked. -/
def check (d : MatData n kZ kB) (c : Cert d) : Bool :=
  checkIdem d && checkBZ d c && checkPZ d c && checkPB d c && checkII d c

/-- Column span. -/
def colSpan {m k : ℕ} (M : Matrix (Fin m) (Fin k) ℚ) : Submodule ℚ (Fin m → ℚ) :=
  LinearMap.range M.mulVecLin

theorem mem_colSpan {m k : ℕ} (M : Matrix (Fin m) (Fin k) ℚ) (v : Fin m → ℚ) :
    v ∈ colSpan M ↔ ∃ c, M *ᵥ c = v := by
  simp [colSpan, Matrix.mulVecLin_apply]

/-- If M·N₁ = N₂·X then M maps span N₁ into span N₂. -/
theorem colSpan_map {m m' k k' : ℕ} (M : Matrix (Fin m') (Fin m) ℚ)
    (N₁ : Matrix (Fin m) (Fin k) ℚ) (N₂ : Matrix (Fin m') (Fin k') ℚ)
    (X : Matrix (Fin k') (Fin k) ℚ) (h : M * N₁ = N₂ * X) :
    ∀ v ∈ colSpan N₁, M *ᵥ v ∈ colSpan N₂ := by
  intro v hv
  obtain ⟨c, rfl⟩ := (mem_colSpan _ _).1 hv
  refine (mem_colSpan _ _).2 ⟨X *ᵥ c, ?_⟩
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, h]

/-- **Soundness of the checker**: a passing check yields every condition of Def 3.1. -/
theorem check_sound (d : MatData n kZ kB) (c : Cert d) (h : check d c = true) :
    d.P * d.P = d.P ∧ d.Bgen = d.Zgen * c.XBZ ∧ d.P * d.Zgen = d.Zgen * c.XPZ ∧
      d.P * d.Bgen = d.Bgen * c.XPB ∧ (1 - d.P) * d.Zgen = d.Bgen * c.XII := by
  simp only [check, checkIdem, checkBZ, checkPZ, checkPB, checkII, Bool.and_eq_true,
    decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩ := h
  exact ⟨h1, h2, h3, h4, h5⟩

/-- A checked system: data, certificate, and the proof that the check passed. -/
structure Checked (n kZ kB : ℕ) where
  d : MatData n kZ kB
  c : Cert d
  ok : check d c = true

/-- The Def 3.1 system presented by checked data. -/
def Checked.toSystem (s : Checked n kZ kB) : System ℚ (Fin n → ℚ) :=
  have h := check_sound s.d s.c s.ok
  { P := s.d.P.mulVecLin
    Z := colSpan s.d.Zgen
    B := colSpan s.d.Bgen
    idem := by rw [← Matrix.mulVecLin_mul, h.1]
    B_le_Z := by
      intro v hv
      have := colSpan_map 1 s.d.Bgen s.d.Zgen s.c.XBZ (by rw [Matrix.one_mul, h.2.1]) v hv
      simpa using this
    PZ := fun z hz => by
      simpa [Matrix.mulVecLin_apply] using colSpan_map _ _ _ _ h.2.2.1 z hz
    PB := fun b hb => by
      simpa [Matrix.mulVecLin_apply] using colSpan_map _ _ _ _ h.2.2.2.1 b hb
    ii := fun z hz => by
      have := colSpan_map _ _ _ _ h.2.2.2.2 z hz
      simpa [Matrix.mulVecLin_apply, Matrix.sub_mulVec, Matrix.one_mulVec] using this }

@[simp] theorem Checked.toSystem_P (s : Checked n kZ kB) : s.toSystem.P = s.d.P.mulVecLin := rfl
@[simp] theorem Checked.toSystem_Z (s : Checked n kZ kB) : s.toSystem.Z = colSpan s.d.Zgen := rfl
@[simp] theorem Checked.toSystem_B (s : Checked n kZ kB) : s.toSystem.B = colSpan s.d.Bgen := rfl

/-! ### Untrusted certificate solver (EC6): exact Gaussian elimination over ℚ -/

/-- Reduced row echelon form of `A` on its first `nc` columns; returns the matrix and the
pivot columns. -/
def rref (A : Array (Array ℚ)) (nc : Nat) : Array (Array ℚ) × Array Nat := Id.run do
  let mut M := A
  let mut pivots : Array Nat := #[]
  let mut r := 0
  let nr := M.size
  for c in [0:nc] do
    if r < nr then
      let mut p : Option Nat := none
      for i in [r:nr] do
        if p.isNone && (M[i]!)[c]! != 0 then p := some i
      match p with
      | none => pure ()
      | some i =>
        let tmp := M[i]!
        M := M.set! i M[r]!
        M := M.set! r tmp
        let pv := (M[r]!)[c]!
        M := M.set! r (M[r]!.map (· / pv))
        for k in [0:nr] do
          if k != r then
            let f := (M[k]!)[c]!
            if f != 0 then
              let rowr := M[r]!
              M := M.set! k ((M[k]!.zip rowr).map fun (a, b) => a - f * b)
        pivots := pivots.push c
        r := r + 1
  return (M, pivots)

/-- Untrusted: some X with N·X = M if the elimination finds one (checked afterwards). -/
def solve {m k p : ℕ} (N : Matrix (Fin m) (Fin k) ℚ) (M : Matrix (Fin m) (Fin p) ℚ) :
    Matrix (Fin k) (Fin p) ℚ :=
  let rows : Array (Array ℚ) := (List.finRange m).toArray.map fun i =>
    ((List.finRange k).toArray.map fun j => N i j) ++ ((List.finRange p).toArray.map fun j => M i j)
  let (R, piv) := rref rows k
  let X : Array (Array ℚ) := Id.run do
    let mut X : Array (Array ℚ) := Array.replicate k (Array.replicate p 0)
    for r in [0:piv.size] do
      let col := piv[r]!
      X := X.set! col ((List.range p).toArray.map fun j => (R[r]!)[k + j]!)
    return X
  Matrix.of fun a j => (X[a.val]!)[j.val]!

/-- Untrusted certificate for given data. -/
def autoCert (d : MatData n kZ kB) : Cert d where
  XBZ := solve d.Zgen d.Bgen
  XPZ := solve d.Zgen (d.P * d.Zgen)
  XPB := solve d.Bgen (d.P * d.Bgen)
  XII := solve d.Bgen ((1 - d.P) * d.Zgen)

/-- Check the data against Def 3.1; report the first failing condition. Nothing is
defaulted: all of P, Zgen, Bgen are required. -/
def mkChecked (d : MatData n kZ kB) : Except String (Checked n kZ kB) :=
  let c := autoCert d
  if h : check d c = true then .ok ⟨d, c, h⟩
  else if !checkIdem d then .error "Def 3.1 fails: P² ≠ P"
  else if !checkBZ d c then .error "Def 3.1 not verified: B ⊂ Z"
  else if !checkPZ d c then .error "Def 3.1 (i) not verified: P Z ⊂ Z"
  else if !checkPB d c then .error "Def 3.1 (i) not verified: P B ⊂ B"
  else .error "Def 3.1 (ii) not verified: (1 − P) Z ⊂ B"

/-! ### Admissibility (Def 3.3), checked by certificates (EC8) -/

def checkAdm {nj kZj kBj ni kZi kBi : ℕ} (Sj : Checked nj kZj kBj) (Si : Checked ni kZi kBi)
    (A : Matrix (Fin ni) (Fin nj) ℚ) : Bool :=
  decide (A * Sj.d.Zgen = Si.d.Zgen * solve Si.d.Zgen (A * Sj.d.Zgen)) &&
  decide (A * Sj.d.Bgen = Si.d.Bgen * solve Si.d.Bgen (A * Sj.d.Bgen))

theorem checkAdm_sound {nj kZj kBj ni kZi kBi : ℕ} (Sj : Checked nj kZj kBj)
    (Si : Checked ni kZi kBi) (A : Matrix (Fin ni) (Fin nj) ℚ) (h : checkAdm Sj Si A = true) :
    Admissible Sj.toSystem Si.toSystem A.mulVecLin := by
  simp only [checkAdm, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨fun z hz => by simpa [Matrix.mulVecLin_apply] using colSpan_map _ _ _ _ h.1 z (by simpa using hz),
         fun b hb => by simpa [Matrix.mulVecLin_apply] using colSpan_map _ _ _ _ h.2 b (by simpa using hb)⟩

/-! ### The algorithm -/

/-- Compressed representative of z = Zgen·coeffs (EC7): returns P z. -/
def compressVecM (S : Checked n kZ kB) (coeffs : Fin kZ → ℚ) : Fin n → ℚ :=
  S.d.P *ᵥ (S.d.Zgen *ᵥ coeffs)

theorem compressVecM_mem (S : Checked n kZ kB) (coeffs : Fin kZ → ℚ) :
    S.d.Zgen *ᵥ coeffs ∈ S.toSystem.Z :=
  (mem_colSpan _ _).2 ⟨coeffs, rfl⟩

/-- The executable output is the abstract algorithm's output (Lemma 3.2 compression). -/
theorem compressVecM_eq (S : Checked n kZ kB) (coeffs : Fin kZ → ℚ) :
    compressVecM S coeffs = (compressVec S.toSystem ⟨_, compressVecM_mem S coeffs⟩ : Fin n → ℚ) :=
  rfl

theorem compressVecM_CR (S : Checked n kZ kB) (coeffs : Fin kZ → ℚ) :
    compressVecM S coeffs ∈ S.toSystem.CR := by
  rw [compressVecM_eq]; exact (compressVec S.toSystem _).2

/-- Lemma 3.2 on the executable output: q(P z) = q(z). -/
theorem compressVecM_class (S : Checked n kZ kB) (coeffs : Fin kZ → ℚ) :
    S.toSystem.q ⟨compressVecM S coeffs, S.toSystem.CR_le_Z (compressVecM_CR S coeffs)⟩ =
      S.toSystem.q ⟨_, compressVecM_mem S coeffs⟩ :=
  compressVec_class S.toSystem ⟨_, compressVecM_mem S coeffs⟩

/-- Output of the executable algorithm on a relation A E = C (EC9). -/
structure MatReport (n₁ n₂ n₃ : ℕ) where
  A_P : Matrix (Fin n₁) (Fin n₂) ℚ
  E_P : Matrix (Fin n₂) (Fin n₃) ℚ
  C_P : Matrix (Fin n₁) (Fin n₃) ℚ
  rawDefect : Matrix (Fin n₁) (Fin n₃) ℚ
  compressedDefect : Matrix (Fin n₁) (Fin n₃) ℚ
  /-- P₁ D P₃ -/
  splitMain : Matrix (Fin n₁) (Fin n₃) ℚ
  /-- P₁ A (1 − P₂) E P₃ -/
  compressionTerm : Matrix (Fin n₁) (Fin n₃) ℚ
  /-- Def 3.3 checks (EC8); needed only for the observable statements of Thm 3.7. -/
  A_admissible : Bool
  E_admissible : Bool
  C_admissible : Bool
deriving Repr

variable {n₁ k₁ l₁ n₂ k₂ l₂ n₃ k₃ l₃ : ℕ}

/-- **The algorithm (executable).** Requires three checked systems and A, E, C. -/
def compressRelationM (S₁ : Checked n₁ k₁ l₁) (S₂ : Checked n₂ k₂ l₂) (S₃ : Checked n₃ k₃ l₃)
    (A : Matrix (Fin n₁) (Fin n₂) ℚ) (E : Matrix (Fin n₂) (Fin n₃) ℚ)
    (C : Matrix (Fin n₁) (Fin n₃) ℚ) : MatReport n₁ n₂ n₃ where
  A_P := S₁.d.P * A * S₂.d.P
  E_P := S₂.d.P * E * S₃.d.P
  C_P := S₁.d.P * C * S₃.d.P
  rawDefect := A * E - C
  compressedDefect := (S₁.d.P * A * S₂.d.P) * (S₂.d.P * E * S₃.d.P) - S₁.d.P * C * S₃.d.P
  splitMain := S₁.d.P * (A * E - C) * S₃.d.P
  compressionTerm := S₁.d.P * A * (1 - S₂.d.P) * E * S₃.d.P
  A_admissible := checkAdm S₂ S₁ A
  E_admissible := checkAdm S₃ S₂ E
  C_admissible := checkAdm S₃ S₁ C

section correctness
variable (S₁ : Checked n₁ k₁ l₁) (S₂ : Checked n₂ k₂ l₂) (S₃ : Checked n₃ k₃ l₃)
  (A : Matrix (Fin n₁) (Fin n₂) ℚ) (E : Matrix (Fin n₂) (Fin n₃) ℚ)
  (C : Matrix (Fin n₁) (Fin n₃) ℚ)

/-- The executable A_P is Def 3.5's A_P for the presented systems. -/
theorem A_P_correct : (compressRelationM S₁ S₂ S₃ A E C).A_P.mulVecLin =
    compressL S₂.toSystem S₁.toSystem A.mulVecLin := by
  refine LinearMap.ext fun v => ?_
  simp only [compressRelationM, compressedDefect, splitMain, compressionTerm, rawDefect, compressL,
    Checked.toSystem_P, LinearMap.comp_apply, LinearMap.sub_apply, LinearMap.id_apply,
    Matrix.mulVecLin_apply, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.mulVec_sub,
    Matrix.one_mulVec]

/-- The executable compressed defect is Def 3.5's compressed defect. -/
theorem compressedDefect_correct :
    (compressRelationM S₁ S₂ S₃ A E C).compressedDefect.mulVecLin =
      compressedDefect S₁.toSystem S₂.toSystem S₃.toSystem A.mulVecLin E.mulVecLin
        C.mulVecLin := by
  refine LinearMap.ext fun v => ?_
  simp only [compressRelationM, compressedDefect, splitMain, compressionTerm, rawDefect, compressL,
    Checked.toSystem_P, LinearMap.comp_apply, LinearMap.sub_apply, LinearMap.id_apply,
    Matrix.mulVecLin_apply, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.mulVec_sub,
    Matrix.one_mulVec]

/-- The executable raw defect is Def 3.5's raw defect. -/
theorem rawDefect_correct :
    (compressRelationM S₁ S₂ S₃ A E C).rawDefect.mulVecLin =
      rawDefect A.mulVecLin E.mulVecLin C.mulVecLin := by
  refine LinearMap.ext fun v => ?_
  simp only [compressRelationM, compressedDefect, splitMain, compressionTerm, rawDefect, compressL,
    Checked.toSystem_P, LinearMap.comp_apply, LinearMap.sub_apply, LinearMap.id_apply,
    Matrix.mulVecLin_apply, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.mulVec_sub,
    Matrix.one_mulVec]

/-- The two executable split terms are those of identity (1). -/
theorem split_correct :
    (compressRelationM S₁ S₂ S₃ A E C).splitMain.mulVecLin =
        splitMain S₁.toSystem S₃.toSystem A.mulVecLin E.mulVecLin C.mulVecLin ∧
      (compressRelationM S₁ S₂ S₃ A E C).compressionTerm.mulVecLin =
        compressionTerm S₁.toSystem S₂.toSystem S₃.toSystem A.mulVecLin E.mulVecLin := by
  constructor <;> refine LinearMap.ext fun v => ?_ <;>
  simp only [compressRelationM, compressedDefect, splitMain, compressionTerm, rawDefect, compressL,
    Checked.toSystem_P, LinearMap.comp_apply, LinearMap.sub_apply, LinearMap.id_apply,
    Matrix.mulVecLin_apply, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.mulVec_sub,
    Matrix.one_mulVec]

/-- **Theorem 3.7, identity (1), on the executable output.** -/
theorem split_identity :
    (compressRelationM S₁ S₂ S₃ A E C).compressedDefect =
      (compressRelationM S₁ S₂ S₃ A E C).splitMain -
        (compressRelationM S₁ S₂ S₃ A E C).compressionTerm := by
  have hP := (check_sound S₂.d S₂.c S₂.ok).1
  simp only [compressRelationM, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc S₂.d.P S₂.d.P, hP]
  abel

/-- **Theorem 3.7, observable part, on the executable output.** If the three admissibility
checks pass, then for z ∈ Z₃ the compressed defect and the raw defect have the same class. -/
theorem observable_correct
    (hA : (compressRelationM S₁ S₂ S₃ A E C).A_admissible = true)
    (hE : (compressRelationM S₁ S₂ S₃ A E C).E_admissible = true)
    (hC : (compressRelationM S₁ S₂ S₃ A E C).C_admissible = true)
    (z : Fin n₃ → ℚ) (hz : z ∈ S₃.toSystem.Z) :
    (compressRelationM S₁ S₂ S₃ A E C).compressedDefect *ᵥ z -
        (compressRelationM S₁ S₂ S₃ A E C).rawDefect *ᵥ z ∈ S₁.toSystem.B := by
  have h := thm_3_7_observable (checkAdm_sound _ _ _ hA) (checkAdm_sound _ _ _ hE)
    (checkAdm_sound _ _ _ hC) z hz
  rw [System.q_eq_iff] at h
  have e1 := congrArg (fun f => f z) (compressedDefect_correct S₁ S₂ S₃ A E C)
  have e2 := congrArg (fun f => f z) (rawDefect_correct S₁ S₂ S₃ A E C)
  simp only [Matrix.mulVecLin_apply] at e1 e2
  rw [e1, e2]; exact h

end correctness

end OCS.Exec
