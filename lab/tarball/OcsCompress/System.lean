/-
  Observed Compressions — §3, Definitions 3.1–3.5, Lemmas 3.2/3.4,
  Theorems 3.6–3.8, Corollaries 3.9–3.10, and the compression algorithm.

  Author: Gregory Disney-Leugers, Encryptid Systems.
  Source: "Observed Compressions", Gregory Disney-Leugers, Encryptid Systems,
  10 November 2026, §3 (PDF p. 14–16).

  IMPLEMENTER CHOICES in this file (not the paper's):
  * IC1. The paper's quadruple S = (V, P, Z, B) is a Lean structure `System F V`.
    V is the carrier type (an explicit parameter, so it cannot be omitted);
    P, Z, B are structure fields with no default values. No instance, no
    `Inhabited`, no default system is declared anywhere.
  * IC2. "F a field of characteristic 0" is the hypothesis `[Field F] [CharZero F]`
    carried by `System`. The proofs in §3 do not use characteristic 0; it is kept
    only because the paper states it as its convention.
  * IC3. "PZ ⊂ Z", "PB ⊂ B", "(1−P)Z ⊂ B", "B ⊂ Z", "P² = P" are stated
    elementwise / as an equation of linear maps.
  * IC4. The observable O = Z/B is the Mathlib quotient of the subtype Z by
    B pulled back to Z (`B.comap Z.subtype`); q is its `mkQ`.
  * IC5. An r-linear map V^r → V is a Mathlib `MultilinearMap (RingHom.id F) (fun _ : Fin r => V) V`.
  * IC6. The induced r-linear map [m] of Lemma 3.4 is defined by choosing a
    compressed representative of each class (classical choice); Lemma 3.4's
    well-definedness is the theorem `inducedM_spec`, and multilinearity is
    `inducedM_add`/`inducedM_smul`.
  * IC7. "Bilinear m" in Thm 3.8 / Cor 3.9 is the case r = 2, written m ![x, y].
-/
import Mathlib

namespace OCS

open Submodule

/-- **Definition 3.1 (Observed compression system).** All four entries are required
inputs: the carrier `V` (type parameter) and the fields `P`, `Z`, `B`. -/
structure System (F : Type*) [Field F] [CharZero F] (V : Type*) [AddCommGroup V]
    [Module F V] where
  /-- the linear map P : V → V -/
  P : V →ₗ[F] V
  /-- the subspace Z ⊂ V -/
  Z : Submodule F V
  /-- the subspace B ⊂ Z -/
  B : Submodule F V
  /-- P² = P -/
  idem : P ∘ₗ P = P
  /-- B ⊂ Z -/
  B_le_Z : B ≤ Z
  /-- (i) P Z ⊂ Z -/
  PZ : ∀ z ∈ Z, P z ∈ Z
  /-- (i) P B ⊂ B -/
  PB : ∀ b ∈ B, P b ∈ B
  /-- (ii) (1 − P) Z ⊂ B -/
  ii : ∀ z ∈ Z, z - P z ∈ B

set_option linter.unusedSectionVars false
variable {F : Type*} [Field F] [CharZero F]
variable {V V₁ V₂ V₃ : Type*}
  [AddCommGroup V] [Module F V] [AddCommGroup V₁] [Module F V₁]
  [AddCommGroup V₂] [Module F V₂] [AddCommGroup V₃] [Module F V₃]

namespace System

variable (S : System F V)

theorem P_P (x : V) : S.P (S.P x) = S.P x := by
  have := congrArg (fun f => f x) S.idem; simpa using this

/-- x ∈ im P ↔ P x = x (uses P² = P). -/
theorem mem_range_P {x : V} : x ∈ LinearMap.range S.P ↔ S.P x = x := by
  constructor
  · rintro ⟨y, rfl⟩; exact S.P_P y
  · intro h; exact ⟨x, h⟩

/-- B viewed inside Z. -/
abbrev BZ : Submodule F S.Z := S.B.comap S.Z.subtype

/-- The observable O = Z / B. -/
abbrev O := S.Z ⧸ S.BZ

/-- The quotient map q : Z → O. -/
abbrev q : S.Z →ₗ[F] S.O := S.BZ.mkQ

/-- Compressed representatives: Z ∩ im P. -/
def CR : Submodule F V := S.Z ⊓ LinearMap.range S.P

theorem mem_CR {x : V} : x ∈ S.CR ↔ x ∈ S.Z ∧ S.P x = x := by
  simp [CR, Submodule.mem_inf, S.mem_range_P]

theorem CR_le_Z : S.CR ≤ S.Z := inf_le_left

theorem q_eq_iff (a b : S.Z) : S.q a = S.q b ↔ (a : V) - b ∈ S.B := by
  simp [Submodule.Quotient.eq]

/-- P restricted to Z, as a map Z → Z (well defined by (i)). -/
def PZmap : S.Z →ₗ[F] S.Z :=
  (S.P.domRestrict S.Z).codRestrict S.Z (fun z => S.PZ z z.2)

@[simp] theorem PZmap_coe (z : S.Z) : ((S.PZmap z : S.Z) : V) = S.P z := rfl

/-! ### Lemma 3.2 -/

/-- **Lemma 3.2 (a).** q(P z) = q(z) for z ∈ Z. -/
theorem lemma_3_2_qP (z : S.Z) : S.q (S.PZmap z) = S.q z := by
  rw [q_eq_iff]
  have := S.ii z z.2
  have h : (S.P z : V) - z = -((z : V) - S.P z) := by abel
  simp only [PZmap_coe]; rw [h]; exact S.B.neg_mem this

theorem PZ_mem_CR (z : V) (hz : z ∈ S.Z) : S.P z ∈ S.CR :=
  (S.mem_CR).2 ⟨S.PZ z hz, S.P_P z⟩

/-- **Lemma 3.2 (b).** Every class in O has a compressed representative. -/
theorem lemma_3_2_exists (o : S.O) :
    ∃ x : V, ∃ hx : x ∈ S.CR, S.q ⟨x, S.CR_le_Z hx⟩ = o := by
  obtain ⟨z, rfl⟩ := Submodule.mkQ_surjective _ o
  exact ⟨S.P z, S.PZ_mem_CR z z.2, S.lemma_3_2_qP z⟩

/-- **Lemma 3.2 (c).** Two compressed representatives of one class differ by an
element of B ∩ im P. -/
theorem lemma_3_2_diff {x x' : V} (hx : x ∈ S.CR) (hx' : x' ∈ S.CR)
    (h : S.q ⟨x, S.CR_le_Z hx⟩ = S.q ⟨x', S.CR_le_Z hx'⟩) :
    x - x' ∈ S.B ⊓ LinearMap.range S.P := by
  refine Submodule.mem_inf.2 ⟨(S.q_eq_iff _ _).1 h, ?_⟩
  exact Submodule.sub_mem _ (Submodule.mem_inf.1 hx).2 (Submodule.mem_inf.1 hx').2

/-- A chosen compressed representative of a class (used only to *define* the induced
multilinear map, IC6; every statement about it holds for any representative). -/
noncomputable def rep (o : S.O) : V := Classical.choose (S.lemma_3_2_exists o)

theorem rep_mem (o : S.O) : S.rep o ∈ S.CR :=
  (Classical.choose_spec (S.lemma_3_2_exists o)).1

theorem q_rep (o : S.O) : S.q ⟨S.rep o, S.CR_le_Z (S.rep_mem o)⟩ = o :=
  (Classical.choose_spec (S.lemma_3_2_exists o)).2

end System

/-! ### Definition 3.3 (Admissible operations) -/

/-- A linear map A : Vⱼ → Vᵢ is admissible if A Zⱼ ⊂ Zᵢ and A Bⱼ ⊂ Bᵢ. -/
structure Admissible (Sj : System F V₁) (Si : System F V₂) (A : V₁ →ₗ[F] V₂) : Prop where
  mapZ : ∀ z ∈ Sj.Z, A z ∈ Si.Z
  mapB : ∀ b ∈ Sj.B, A b ∈ Si.B

namespace Admissible

variable {Sj : System F V₁} {Si : System F V₂} {A : V₁ →ₗ[F] V₂}

/-- A restricted to Zⱼ → Zᵢ. -/
def onZ (h : Admissible Sj Si A) : Sj.Z →ₗ[F] Si.Z :=
  (A.domRestrict Sj.Z).codRestrict Si.Z (fun z => h.mapZ z z.2)

/-- The induced map [A] : Oⱼ → Oᵢ. -/
def induced (h : Admissible Sj Si A) : Sj.O →ₗ[F] Si.O :=
  Sj.BZ.mapQ Si.BZ h.onZ (fun b hb => by
    simp only [Submodule.mem_comap, Submodule.coe_subtype] at hb ⊢
    exact h.mapB _ hb)

@[simp] theorem induced_q (h : Admissible Sj Si A) (z : Sj.Z) :
    h.induced (Sj.q z) = Si.q ⟨A z, h.mapZ z z.2⟩ := rfl

end Admissible

theorem Admissible.sub {Sj : System F V₁} {Si : System F V₂} {A A' : V₁ →ₗ[F] V₂}
    (h : Admissible Sj Si A) (h' : Admissible Sj Si A') : Admissible Sj Si (A - A') :=
  ⟨fun z hz => by simpa using Si.Z.sub_mem (h.mapZ z hz) (h'.mapZ z hz),
   fun b hb => by simpa using Si.B.sub_mem (h.mapB b hb) (h'.mapB b hb)⟩

theorem Admissible.comp {S₁ : System F V₁} {S₂ : System F V₂} {S₃ : System F V₃}
    {A : V₂ →ₗ[F] V₁} {E : V₃ →ₗ[F] V₂} (hA : Admissible S₂ S₁ A) (hE : Admissible S₃ S₂ E) :
    Admissible S₃ S₁ (A ∘ₗ E) :=
  ⟨fun z hz => hA.mapZ _ (hE.mapZ z hz), fun b hb => hA.mapB _ (hE.mapB b hb)⟩

/-- An r-linear m : V^r → V is admissible if m (Z ∩ im P)^r ⊂ Z and m(x) ∈ B whenever one
argument lies in B ∩ im P and the others lie in Z ∩ im P. -/
structure AdmissibleM (S : System F V) {r : ℕ} (m : MultilinearMap (RingHom.id F) (fun _ : Fin r => V) V) :
    Prop where
  mapCR : ∀ x : Fin r → V, (∀ i, x i ∈ S.CR) → m x ∈ S.Z
  mapB : ∀ (x : Fin r → V) (k : Fin r), x k ∈ S.B ⊓ LinearMap.range S.P →
    (∀ i, i ≠ k → x i ∈ S.CR) → m x ∈ S.B

/-! ### Lemma 3.4 -/

namespace AdmissibleM

variable {S : System F V} {r : ℕ} {m : MultilinearMap (RingHom.id F) (fun _ : Fin r => V) V}

/-- Changing representatives does not change the class of m(x). -/
theorem well_defined (h : AdmissibleM S m) (x x' : Fin r → V)
    (hx : ∀ i, x i ∈ S.CR) (hx' : ∀ i, x' i ∈ S.CR)
    (hq : ∀ i, S.q ⟨x i, S.CR_le_Z (hx i)⟩ = S.q ⟨x' i, S.CR_le_Z (hx' i)⟩) :
    m x - m x' ∈ S.B := by
  classical
  -- change one argument at a time
  have main : ∀ s : Finset (Fin r), m x - m (s.piecewise x' x) ∈ S.B := by
    intro s
    induction s using Finset.induction_on with
    | empty => simp
    | @insert i s hi ih =>
      set y := s.piecewise x' x with hy
      have hyi : y i = x i := by simp [hy, Finset.piecewise_eq_of_notMem _ _ _ hi]
      have hpw : (insert i s).piecewise x' x = Function.update y i (x' i) := by
        rw [Finset.piecewise_insert]
      have hyself : Function.update y i (x i) = y := by rw [← hyi]; simp
      have hd : x i - x' i ∈ S.B ⊓ LinearMap.range S.P := S.lemma_3_2_diff (hx i) (hx' i) (hq i)
      have hyCR : ∀ j, y j ∈ S.CR := by
        intro j; by_cases hj : j ∈ s
        · simp [hy, Finset.piecewise_eq_of_mem _ _ _ hj, hx' j]
        · simp [hy, Finset.piecewise_eq_of_notMem _ _ _ hj, hx j]
      have hB : m (Function.update y i (x i - x' i)) ∈ S.B := by
        apply h.mapB _ i (by simpa using hd)
        intro j hj; simpa [Function.update_of_ne hj] using hyCR j
      have hsplit : m (Function.update y i (x i - x' i)) =
          m (Function.update y i (x i)) - m (Function.update y i (x' i)) :=
        m.map_update_sub y i (x i) (x' i)
      rw [hyself] at hsplit
      rw [hpw]
      have : m x - m (Function.update y i (x' i)) =
          (m x - m y) + m (Function.update y i (x i - x' i)) := by rw [hsplit]; abel
      rw [this]; exact S.B.add_mem ih hB
  simpa using main Finset.univ

/-- The induced map [m] : O^r → O (IC6: defined through chosen representatives). -/
noncomputable def induced (h : AdmissibleM S m) (o : Fin r → S.O) : S.O :=
  S.q ⟨m (fun i => S.rep (o i)), h.mapCR _ (fun i => S.rep_mem (o i))⟩

/-- **Lemma 3.4.** [m](q x₁, …, q x_r) = q(m(x₁, …, x_r)) for compressed representatives. -/
theorem inducedM_spec (h : AdmissibleM S m) (x : Fin r → V) (hx : ∀ i, x i ∈ S.CR) :
    h.induced (fun i => S.q ⟨x i, S.CR_le_Z (hx i)⟩) = S.q ⟨m x, h.mapCR x hx⟩ := by
  unfold induced
  rw [S.q_eq_iff]
  exact h.well_defined _ _ (fun i => S.rep_mem _) hx (fun i => S.q_rep _)

/-- Lemma 3.4: [m] is additive in each argument. -/
theorem inducedM_add [DecidableEq (Fin r)] (h : AdmissibleM S m) (o : Fin r → S.O) (k : Fin r)
    (a b : S.O) :
    h.induced (Function.update o k (a + b)) =
      h.induced (Function.update o k a) + h.induced (Function.update o k b) := by
  let x : Fin r → V := fun i => S.rep (o i)
  have hx : ∀ i, x i ∈ S.CR := fun i => S.rep_mem _
  have mk : ∀ (c : V) (hc : c ∈ S.CR) (o' : S.O), S.q ⟨c, S.CR_le_Z hc⟩ = o' →
      h.induced (Function.update o k o') = S.q ⟨m (Function.update x k c), h.mapCR _ (by
        intro i; by_cases hi : i = k
        · subst hi; simpa using hc
        · simpa [Function.update_of_ne hi] using hx i)⟩ := by
    intro c hc o' hq
    have hu : ∀ i, Function.update x k c i ∈ S.CR := by
      intro i; by_cases hi : i = k
      · subst hi; simpa using hc
      · simpa [Function.update_of_ne hi] using hx i
    rw [← h.inducedM_spec _ hu]
    congr 1; funext i; by_cases hi : i = k
    · subst hi; simpa using hq.symm
    · simp [Function.update_of_ne hi, x, S.q_rep]
  have hab : S.rep a + S.rep b ∈ S.CR := S.CR.add_mem (S.rep_mem a) (S.rep_mem b)
  rw [mk _ hab (a + b) (by
        conv_rhs => rw [← S.q_rep a, ← S.q_rep b]
        exact map_add S.q ⟨S.rep a, S.CR_le_Z (S.rep_mem a)⟩ ⟨S.rep b, S.CR_le_Z (S.rep_mem b)⟩),
      mk _ (S.rep_mem a) a (S.q_rep a), mk _ (S.rep_mem b) b (S.q_rep b),
      ← map_add]
  congr 1; ext; simp [m.map_update_add]

/-- Lemma 3.4: [m] is homogeneous in each argument. -/
theorem inducedM_smul [DecidableEq (Fin r)] (h : AdmissibleM S m) (o : Fin r → S.O) (k : Fin r)
    (c : F) (a : S.O) :
    h.induced (Function.update o k (c • a)) = c • h.induced (Function.update o k a) := by
  let x : Fin r → V := fun i => S.rep (o i)
  have hx : ∀ i, x i ∈ S.CR := fun i => S.rep_mem _
  have mk : ∀ (v : V) (hv : v ∈ S.CR) (o' : S.O), S.q ⟨v, S.CR_le_Z hv⟩ = o' →
      h.induced (Function.update o k o') = S.q ⟨m (Function.update x k v), h.mapCR _ (by
        intro i; by_cases hi : i = k
        · subst hi; simpa using hv
        · simpa [Function.update_of_ne hi] using hx i)⟩ := by
    intro v hv o' hq
    have hu : ∀ i, Function.update x k v i ∈ S.CR := by
      intro i; by_cases hi : i = k
      · subst hi; simpa using hv
      · simpa [Function.update_of_ne hi] using hx i
    rw [← h.inducedM_spec _ hu]
    congr 1; funext i; by_cases hi : i = k
    · subst hi; simpa using hq.symm
    · simp [Function.update_of_ne hi, x, S.q_rep]
  have hca : c • S.rep a ∈ S.CR := S.CR.smul_mem c (S.rep_mem a)
  rw [mk _ hca (c • a) (by
        conv_rhs => rw [← S.q_rep a]
        exact map_smul S.q c ⟨S.rep a, S.CR_le_Z (S.rep_mem a)⟩),
      mk _ (S.rep_mem a) a (S.q_rep a), ← map_smul]
  congr 1; ext; simp [m.map_update_smul]

end AdmissibleM

/-! ### Definition 3.5 (Compression and defects) -/

/-- A_P := Pᵢ A Pⱼ for linear A : Vⱼ → Vᵢ. -/
def compressL (Sj : System F V₁) (Si : System F V₂) (A : V₁ →ₗ[F] V₂) : V₁ →ₗ[F] V₂ :=
  Si.P ∘ₗ A ∘ₗ Sj.P

@[simp] theorem compressL_apply (Sj : System F V₁) (Si : System F V₂) (A : V₁ →ₗ[F] V₂)
    (x : V₁) : compressL Sj Si A x = Si.P (A (Sj.P x)) := rfl

/-- m_P(x₁,…,x_r) := P m(P x₁, …, P x_r). -/
def compressM (S : System F V) {r : ℕ} (m : MultilinearMap (RingHom.id F) (fun _ : Fin r => V) V) :
    MultilinearMap (RingHom.id F) (fun _ : Fin r => V) V :=
  S.P.compMultilinearMap (m.compLinearMap (fun _ => S.P))

@[simp] theorem compressM_apply (S : System F V) {r : ℕ}
    (m : MultilinearMap (RingHom.id F) (fun _ : Fin r => V) V) (x : Fin r → V) :
    compressM S m x = S.P (m (fun i => S.P (x i))) := rfl

/-- Raw defect D = A E − C of the relation A E = C. -/
def rawDefect (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) (C : V₃ →ₗ[F] V₁) : V₃ →ₗ[F] V₁ :=
  A ∘ₗ E - C

/-- Compressed defect A_P E_P − C_P. -/
def compressedDefect (S₁ : System F V₁) (S₂ : System F V₂) (S₃ : System F V₃)
    (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) (C : V₃ →ₗ[F] V₁) : V₃ →ₗ[F] V₁ :=
  compressL S₂ S₁ A ∘ₗ compressL S₃ S₂ E - compressL S₃ S₁ C

/-- First term of (1): P₁ D P₃. -/
def splitMain (S₁ : System F V₁) (S₃ : System F V₃)
    (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) (C : V₃ →ₗ[F] V₁) : V₃ →ₗ[F] V₁ :=
  S₁.P ∘ₗ rawDefect A E C ∘ₗ S₃.P

/-- Compression term of (1): P₁ A (1 − P₂) E P₃. -/
def compressionTerm (S₁ : System F V₁) (S₂ : System F V₂) (S₃ : System F V₃)
    (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) : V₃ →ₗ[F] V₁ :=
  S₁.P ∘ₗ A ∘ₗ (LinearMap.id - S₂.P) ∘ₗ E ∘ₗ S₃.P

/-! ### Theorem 3.6 (Observable faithfulness) -/

section T36
variable {Sj : System F V₁} {Si : System F V₂} {A : V₁ →ₗ[F] V₂}

/-- **Theorem 3.6 (linear part).** If A is admissible then A_P is admissible … -/
theorem thm_3_6_admissible (h : Admissible Sj Si A) : Admissible Sj Si (compressL Sj Si A) :=
  ⟨fun z hz => Si.PZ _ (h.mapZ _ (Sj.PZ z hz)),
   fun b hb => Si.PB _ (h.mapB _ (Sj.PB b hb))⟩

/-- **Theorem 3.6 (linear part).** … and [A_P] = [A]. -/
theorem thm_3_6_induced (h : Admissible Sj Si A) :
    (thm_3_6_admissible h).induced = h.induced := by
  apply Submodule.linearMap_qext
  ext z
  simp only [LinearMap.coe_comp, Function.comp_apply, Admissible.induced_q]
  rw [Si.q_eq_iff]
  simp only [compressL_apply]
  -- Pᵢ A Pⱼ z − A z = (Pᵢ A Pⱼ z − A Pⱼ z) + A(Pⱼ z − z)
  have h1 : Si.P (A (Sj.P z)) - A (Sj.P z) ∈ Si.B := by
    have := Si.ii _ (h.mapZ _ (Sj.PZ z z.2))
    simpa using Si.B.neg_mem this
  have h2 : A (Sj.P z) - A z ∈ Si.B := by
    have := h.mapB _ (Sj.B.neg_mem (Sj.ii z z.2))
    simpa [map_sub, map_neg] using this
  have := Si.B.add_mem h1 h2
  simpa using this

end T36

section T36M
variable {S : System F V} {r : ℕ} {m : MultilinearMap (RingHom.id F) (fun _ : Fin r => V) V}

/-- **Theorem 3.6 (multilinear part).** m_P(x) = P m(x) for compressed representatives. -/
theorem thm_3_6_mP_eq (x : Fin r → V) (hx : ∀ i, x i ∈ S.CR) :
    compressM S m x = S.P (m x) := by
  simp only [compressM_apply]
  congr 2; funext i; exact ((S.mem_CR).1 (hx i)).2

/-- **Theorem 3.6 (multilinear part).** m_P is admissible. -/
theorem thm_3_6_admissibleM (h : AdmissibleM S m) : AdmissibleM S (compressM S m) := by
  refine ⟨fun x hx => ?_, fun x k hk hx => ?_⟩
  · rw [thm_3_6_mP_eq x hx]; exact S.PZ _ (h.mapCR x hx)
  · have hP : ∀ i, S.P (x i) = x i := by
      intro i; by_cases hi : i = k
      · subst hi; exact (S.mem_range_P).1 (Submodule.mem_inf.1 hk).2
      · exact ((S.mem_CR).1 (hx i hi)).2
    simp only [compressM_apply, hP]
    exact S.PB _ (h.mapB x k hk hx)

/-- **Theorem 3.6 (multilinear part).** [m_P] = [m]. -/
theorem thm_3_6_inducedM (h : AdmissibleM S m) :
    (thm_3_6_admissibleM h).induced = h.induced := by
  funext o
  let x : Fin r → V := fun i => S.rep (o i)
  have hx : ∀ i, x i ∈ S.CR := fun i => S.rep_mem _
  have ho : o = fun i => S.q ⟨x i, S.CR_le_Z (hx i)⟩ := by funext i; exact (S.q_rep _).symm
  rw [ho, AdmissibleM.inducedM_spec _ x hx, AdmissibleM.inducedM_spec _ x hx, S.q_eq_iff]
  simp only [thm_3_6_mP_eq x hx]
  have := S.ii _ (h.mapCR x hx)
  simpa using S.B.neg_mem this

end T36M

/-! ### Theorem 3.7 (Defect decomposition) -/

section T37
variable (S₁ : System F V₁) (S₂ : System F V₂) (S₃ : System F V₃)
  (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) (C : V₃ →ₗ[F] V₁)

/-- **Theorem 3.7, identity (1).** A_P E_P − C_P = P₁ D P₃ − P₁ A (1 − P₂) E P₃. -/
theorem thm_3_7_identity :
    compressedDefect S₁ S₂ S₃ A E C =
      splitMain S₁ S₃ A E C - compressionTerm S₁ S₂ S₃ A E := by
  ext x
  simp only [compressedDefect, splitMain, compressionTerm, rawDefect, compressL,
    LinearMap.sub_apply, LinearMap.comp_apply, LinearMap.id_apply, map_sub, S₂.P_P]
  abel

variable {S₁ S₂ S₃ A E C}

/-- **Theorem 3.7.** If A, E (and C) are admissible, the compression term maps Z₃ into B₁. -/
theorem thm_3_7_term_mem (hA : Admissible S₂ S₁ A) (hE : Admissible S₃ S₂ E)
    (z : V₃) (hz : z ∈ S₃.Z) : compressionTerm S₁ S₂ S₃ A E z ∈ S₁.B := by
  simp only [compressionTerm, LinearMap.comp_apply, LinearMap.sub_apply, LinearMap.id_apply]
  exact S₁.PB _ (hA.mapB _ (S₂.ii _ (hE.mapZ _ (S₃.PZ z hz))))

theorem rawDefect_mem (hA : Admissible S₂ S₁ A) (hE : Admissible S₃ S₂ E)
    (hC : Admissible S₃ S₁ C) (z : V₃) (hz : z ∈ S₃.Z) : rawDefect A E C z ∈ S₁.Z :=
  ((hA.comp hE).sub hC).mapZ z hz

theorem compressedDefect_mem (hA : Admissible S₂ S₁ A) (hE : Admissible S₃ S₂ E)
    (hC : Admissible S₃ S₁ C) (z : V₃) (hz : z ∈ S₃.Z) :
    compressedDefect S₁ S₂ S₃ A E C z ∈ S₁.Z :=
  (((thm_3_6_admissible hA).comp (thm_3_6_admissible hE)).sub
    (thm_3_6_admissible hC)).mapZ z hz

/-- **Theorem 3.7.** q₁((A_P E_P − C_P) z) = q₁(D z) for z ∈ Z₃. -/
theorem thm_3_7_observable (hA : Admissible S₂ S₁ A) (hE : Admissible S₃ S₂ E)
    (hC : Admissible S₃ S₁ C) (z : V₃) (hz : z ∈ S₃.Z) :
    S₁.q ⟨compressedDefect S₁ S₂ S₃ A E C z, compressedDefect_mem hA hE hC z hz⟩ =
      S₁.q ⟨rawDefect A E C z, rawDefect_mem hA hE hC z hz⟩ := by
  have hD : Admissible S₃ S₁ (rawDefect A E C) := (hA.comp hE).sub hC
  -- q₁(P₁ D P₃ z) = q₁(D z) by Theorem 3.6
  have h36 := congrArg (fun f => f (S₃.q ⟨z, hz⟩)) (thm_3_6_induced hD)
  simp only [Admissible.induced_q] at h36
  rw [S₁.q_eq_iff] at h36 ⊢
  have hT := thm_3_7_term_mem hA hE z hz
  show compressedDefect S₁ S₂ S₃ A E C z - rawDefect A E C z ∈ S₁.B
  rw [thm_3_7_identity]
  simp only [LinearMap.sub_apply]
  have : splitMain S₁ S₃ A E C z - compressionTerm S₁ S₂ S₃ A E z - rawDefect A E C z =
      (compressL S₃ S₁ (rawDefect A E C) z - rawDefect A E C z) -
        compressionTerm S₁ S₂ S₃ A E z := by
    simp [splitMain, compressL]; abel
  rw [this]; exact S₁.B.sub_mem h36 hT

/-- **Theorem 3.7 (in particular).** If the raw defect is unobservable on z ∈ Z₃
(D z ∈ B₁), so is the compressed defect. -/
theorem thm_3_7_unobservable (hA : Admissible S₂ S₁ A) (hE : Admissible S₃ S₂ E)
    (hC : Admissible S₃ S₁ C) (z : V₃) (hz : z ∈ S₃.Z) (hD : rawDefect A E C z ∈ S₁.B) :
    compressedDefect S₁ S₂ S₃ A E C z ∈ S₁.B := by
  have h := thm_3_7_observable hA hE hC z hz
  rw [S₁.q_eq_iff] at h
  have := S₁.B.add_mem h hD
  simpa using this

end T37

/-! ### Theorem 3.8, Corollaries 3.9 and 3.10 -/

section T38
variable (S : System F V) (m : MultilinearMap (RingHom.id F) (fun _ : Fin 2 => V) V)

theorem m2_sub_left (a a' b : V) : m ![a - a', b] = m ![a, b] - m ![a', b] := by
  have := m.map_update_sub ![a, b] 0 a a'
  have e : ∀ c : V, Function.update ![a, b] 0 c = ![c, b] := by
    intro c; funext i; fin_cases i <;> rfl
  simpa [e] using this

theorem m2_sub_right (a b b' : V) : m ![a, b - b'] = m ![a, b] - m ![a, b'] := by
  have := m.map_update_sub ![a, b] 1 b b'
  have e : ∀ c : V, Function.update ![a, b] 1 c = ![a, c] := by
    intro c; funext i; fin_cases i <;> rfl
  simpa [e] using this

theorem compressM2 (a b : V) : compressM S m ![a, b] = S.P (m ![S.P a, S.P b]) := by
  simp only [compressM_apply]; congr 2; funext i; fin_cases i <;> rfl

/-- **Theorem 3.8 (identity).** For x, y, w ∈ im P. -/
theorem thm_3_8_identity (x y w : V) (hx : S.P x = x) (hy : S.P y = y) (hw : S.P w = w) :
    compressM S m ![compressM S m ![x, y], w] - compressM S m ![x, compressM S m ![y, w]] =
      S.P (m ![m ![x, y], w] - m ![x, m ![y, w]])
        - S.P (m ![m ![x, y] - S.P (m ![x, y]), w])
        + S.P (m ![x, m ![y, w] - S.P (m ![y, w])]) := by
  simp only [compressM2, hx, hy, hw, S.P_P, m2_sub_left, m2_sub_right, map_sub]
  abel

variable {S m}

/-- **Theorem 3.8 (class).** If m is admissible and x, y, w ∈ Z ∩ im P, the associator of
m_P lies in Z and its class is [m]([m](qx,qy),qw) − [m](qx,[m](qy,qw)). -/
theorem thm_3_8_class (h : AdmissibleM S m) (x y w : V)
    (hx : x ∈ S.CR) (hy : y ∈ S.CR) (hw : w ∈ S.CR) :
    ∃ hmem : compressM S m ![compressM S m ![x, y], w] -
        compressM S m ![x, compressM S m ![y, w]] ∈ S.Z,
      S.q ⟨_, hmem⟩ =
        h.induced ![h.induced ![S.q ⟨x, S.CR_le_Z hx⟩, S.q ⟨y, S.CR_le_Z hy⟩],
            S.q ⟨w, S.CR_le_Z hw⟩] -
        h.induced ![S.q ⟨x, S.CR_le_Z hx⟩,
            h.induced ![S.q ⟨y, S.CR_le_Z hy⟩, S.q ⟨w, S.CR_le_Z hw⟩]] := by
  have fam : ∀ a b : V, a ∈ S.CR → b ∈ S.CR → ∀ i, (![a, b] : Fin 2 → V) i ∈ S.CR := by
    intro a b ha hb i; fin_cases i
    · exact ha
    · exact hb
  have fq : ∀ a b (ha : a ∈ S.CR) (hb : b ∈ S.CR),
      (fun i => S.q ⟨(![a, b] : Fin 2 → V) i, S.CR_le_Z (fam a b ha hb i)⟩) =
        ![S.q ⟨a, S.CR_le_Z ha⟩, S.q ⟨b, S.CR_le_Z hb⟩] := by
    intro a b ha hb; funext i; fin_cases i <;> rfl
  -- u := m_P(x,y) = P m(x,y) is a compressed representative of [m](qx,qy)
  have hP := thm_3_6_admissibleM h
  have huCR : ∀ a b, a ∈ S.CR → b ∈ S.CR → compressM S m ![a, b] ∈ S.CR := by
    intro a b ha hb
    rw [thm_3_6_mP_eq _ (fam a b ha hb)]
    exact S.PZ_mem_CR _ (h.mapCR _ (fam a b ha hb))
  have cls : ∀ a b (ha : a ∈ S.CR) (hb : b ∈ S.CR),
      S.q ⟨compressM S m ![a, b], S.CR_le_Z (huCR a b ha hb)⟩ =
        h.induced ![S.q ⟨a, S.CR_le_Z ha⟩, S.q ⟨b, S.CR_le_Z hb⟩] := by
    intro a b ha hb
    rw [← fq a b ha hb, ← thm_3_6_inducedM h, AdmissibleM.inducedM_spec _ _ (fam a b ha hb)]
  have h1 := huCR _ _ (huCR x y hx hy) hw
  have h2 := huCR _ _ hx (huCR y w hy hw)
  refine ⟨S.Z.sub_mem (S.CR_le_Z h1) (S.CR_le_Z h2), ?_⟩
  have e : (⟨_, S.Z.sub_mem (S.CR_le_Z h1) (S.CR_le_Z h2)⟩ : S.Z) =
      ⟨_, S.CR_le_Z h1⟩ - ⟨_, S.CR_le_Z h2⟩ := rfl
  rw [e, map_sub, cls _ _ (huCR x y hx hy) hw, cls _ _ hx (huCR y w hy hw),
    cls x y hx hy, cls y w hy hw]

/-- **Corollary 3.9.** If m is admissible and [m] is associative, the associator of m_P maps
(Z ∩ im P)³ into B. -/
theorem cor_3_9 (h : AdmissibleM S m)
    (hassoc : ∀ a b c : S.O, h.induced ![h.induced ![a, b], c] = h.induced ![a, h.induced ![b, c]])
    (x y w : V) (hx : x ∈ S.CR) (hy : y ∈ S.CR) (hw : w ∈ S.CR) :
    compressM S m ![compressM S m ![x, y], w] - compressM S m ![x, compressM S m ![y, w]] ∈ S.B := by
  obtain ⟨hmem, hcl⟩ := thm_3_8_class h x y w hx hy hw
  rw [hassoc, sub_self, Submodule.mkQ_apply, Submodule.Quotient.mk_eq_zero] at hcl
  simpa using hcl

end T38

/-- **Corollary 3.10 (Vanishing criterion).** If E(im P₃) ⊂ im P₂, the compression term of (1)
is 0 and A_P E_P − C_P = P₁ D P₃. -/
theorem cor_3_10 (S₁ : System F V₁) (S₂ : System F V₂) (S₃ : System F V₃)
    (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) (C : V₃ →ₗ[F] V₁)
    (hE : ∀ x ∈ LinearMap.range S₃.P, E x ∈ LinearMap.range S₂.P) :
    compressionTerm S₁ S₂ S₃ A E = 0 ∧
      compressedDefect S₁ S₂ S₃ A E C = splitMain S₁ S₃ A E C := by
  have h0 : compressionTerm S₁ S₂ S₃ A E = 0 := by
    ext x
    have := (S₂.mem_range_P).1 (hE _ ⟨x, rfl⟩)
    simp [compressionTerm, this]
  exact ⟨h0, by rw [thm_3_7_identity, h0, sub_zero]⟩

/-! ### The compression algorithm

Takes the required inputs — three systems S₁, S₂, S₃ (each a full (V, P, Z, B)) and linear
maps A : V₂ → V₁, E : V₃ → V₂, C : V₃ → V₁ — and returns the compressed operators and the two
terms of the split (1). No system is defaulted. -/

/-- Output of the compression of a relation A E = C. -/
structure DefectReport (V₁ V₃ : Type*) [AddCommGroup V₁] [Module F V₁]
    [AddCommGroup V₃] [Module F V₃] (V₂ : Type*) [AddCommGroup V₂] [Module F V₂] where
  A_P : V₂ →ₗ[F] V₁
  E_P : V₃ →ₗ[F] V₂
  C_P : V₃ →ₗ[F] V₁
  rawDefect : V₃ →ₗ[F] V₁
  compressedDefect : V₃ →ₗ[F] V₁
  /-- P₁ D P₃ -/
  splitMain : V₃ →ₗ[F] V₁
  /-- P₁ A (1 − P₂) E P₃ -/
  compressionTerm : V₃ →ₗ[F] V₁

/-- The algorithm on a relation A E = C between three required systems. -/
def compressRelation (S₁ : System F V₁) (S₂ : System F V₂) (S₃ : System F V₃)
    (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) (C : V₃ →ₗ[F] V₁) :
    DefectReport (F := F) V₁ V₃ V₂ where
  A_P := compressL S₂ S₁ A
  E_P := compressL S₃ S₂ E
  C_P := compressL S₃ S₁ C
  rawDefect := rawDefect A E C
  compressedDefect := compressedDefect S₁ S₂ S₃ A E C
  splitMain := splitMain S₁ S₃ A E C
  compressionTerm := compressionTerm S₁ S₂ S₃ A E

/-- Correctness of the algorithm's output: the split (1) holds. -/
theorem compressRelation_split (S₁ : System F V₁) (S₂ : System F V₂) (S₃ : System F V₃)
    (A : V₂ →ₗ[F] V₁) (E : V₃ →ₗ[F] V₂) (C : V₃ →ₗ[F] V₁) :
    (compressRelation S₁ S₂ S₃ A E C).compressedDefect =
      (compressRelation S₁ S₂ S₃ A E C).splitMain -
        (compressRelation S₁ S₂ S₃ A E C).compressionTerm :=
  thm_3_7_identity S₁ S₂ S₃ A E C

/-- The algorithm on a vector: z ∈ Z ↦ P z, a compressed representative of the same class. -/
def compressVec (S : System F V) (z : S.Z) : S.CR :=
  ⟨S.P z, S.PZ_mem_CR z z.2⟩

theorem compressVec_class (S : System F V) (z : S.Z) :
    S.q ⟨(compressVec S z : V), S.CR_le_Z (compressVec S z).2⟩ = S.q z :=
  S.lemma_3_2_qP z

end OCS
