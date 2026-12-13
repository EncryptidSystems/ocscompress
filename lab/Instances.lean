/-
  Observed Compressions — constructors for Propositions 3.12, 3.13, 3.14.

  Author: Gregory Disney-Leugers, Encryptid Systems.
  Source: "Observed Compressions", Gregory Disney-Leugers, Encryptid Systems,
  10 November 2026, §3, Props 3.12–3.14 (PDF p. 16).

  Every input is required; nothing (mesh, group, metric, complex) is chosen here.

  IMPLEMENTER CHOICES:
  * IC11. A cochain complex (A•, d) is encoded as one F-vector space A with a linear
    d : A → A, d ∘ d = 0 (the total complex; the grading is not recorded). Cochain map =
    linear map commuting with d.
  * IC12. "H(P) = id" is stated as: for every cocycle z, z − P z ∈ im d.
  * IC13. "H(R) an isomorphism" (Prop 3.13) is used only through injectivity of H(R):
    a cocycle a with R a ∈ im d_C lies in im d_A. That is the only part the proof uses.
  * IC14. Prop 3.14: the projection π_G and B_G are required inputs, given as an idempotent
    π with B_G := ker π. Constructing π_G from a group action (isotypic decomposition,
    Schur) is NOT formalised; the transfractal mesh/tower, the multi-radix projection
    and P_Hdg are NOT constructed (their inputs are not defined in §3).
-/
import OcsCompress.System

namespace OCS

set_option linter.unusedSectionVars false

variable {F : Type*} [Field F] [CharZero F]
variable {A C : Type*} [AddCommGroup A] [Module F A] [AddCommGroup C] [Module F C]

/-- **Proposition 3.12 (Cohomological systems).** For a complex (A, d) and an idempotent
cochain map P with H(P) = id, (A, P, ker d, im d) is a system. -/
def cohSystem (d : A →ₗ[F] A) (hd : d ∘ₗ d = 0) (P : A →ₗ[F] A) (hP : P ∘ₗ P = P)
    (hPd : P ∘ₗ d = d ∘ₗ P) (hH : ∀ z, d z = 0 → z - P z ∈ LinearMap.range d) :
    System F A where
  P := P
  Z := LinearMap.ker d
  B := LinearMap.range d
  idem := hP
  B_le_Z := by
    rintro _ ⟨y, rfl⟩
    show d (d y) = 0
    simpa using congrArg (fun f => f y) hd
  PZ := fun z hz => by
    show d (P z) = 0
    have := congrArg (fun f => f z) hPd
    simp only [LinearMap.comp_apply] at this
    rw [← this, LinearMap.mem_ker.1 hz, map_zero]
  PB := by
    rintro _ ⟨y, rfl⟩
    exact ⟨P y, by simpa using (congrArg (fun f => f y) hPd).symm⟩
  ii := fun z hz => hH z hz

/-- Prop 3.12: a cochain map between two cohomological systems is admissible. -/
theorem cochain_admissible {d : A →ₗ[F] A} {hd : d ∘ₗ d = 0} {P : A →ₗ[F] A}
    {hP : P ∘ₗ P = P} {hPd : P ∘ₗ d = d ∘ₗ P} {hH : ∀ z, d z = 0 → z - P z ∈ LinearMap.range d}
    {d' : C →ₗ[F] C} {hd' : d' ∘ₗ d' = 0} {P' : C →ₗ[F] C} {hP' : P' ∘ₗ P' = P'}
    {hPd' : P' ∘ₗ d' = d' ∘ₗ P'} {hH' : ∀ z, d' z = 0 → z - P' z ∈ LinearMap.range d'}
    (Φ : A →ₗ[F] C) (hΦ : Φ ∘ₗ d = d' ∘ₗ Φ) :
    Admissible (cohSystem d hd P hP hPd hH) (cohSystem d' hd' P' hP' hPd' hH') Φ := by
  refine ⟨fun z hz => ?_, ?_⟩
  · show d' (Φ z) = 0
    have := congrArg (fun f => f z) hΦ
    simp only [LinearMap.comp_apply] at this
    rw [← this, LinearMap.mem_ker.1 hz, map_zero]
  · rintro _ ⟨y, rfl⟩
    exact ⟨Φ y, by simpa using (congrArg (fun f => f y) hΦ).symm⟩

/-- **Proposition 3.13 (Whitney pairs).** R : A → C, W : C → A cochain maps with R W = id and
H(R) injective (IC13). Then P = W R gives a cohomological system on A. -/
def whitneySystem (dA : A →ₗ[F] A) (hdA : dA ∘ₗ dA = 0) (dC : C →ₗ[F] C)
    (R : A →ₗ[F] C) (W : C →ₗ[F] A) (hR : R ∘ₗ dA = dC ∘ₗ R) (hW : W ∘ₗ dC = dA ∘ₗ W)
    (hRW : R ∘ₗ W = LinearMap.id)
    (hHR : ∀ a, dA a = 0 → R a ∈ LinearMap.range dC → a ∈ LinearMap.range dA) :
    System F A :=
  cohSystem dA hdA (W ∘ₗ R)
    (by
      rw [LinearMap.comp_assoc, ← LinearMap.comp_assoc R W R, hRW, LinearMap.id_comp])
    (by rw [LinearMap.comp_assoc, hR, ← LinearMap.comp_assoc, hW, LinearMap.comp_assoc])
    (by
      intro z hz
      apply hHR
      · show dA (z - W (R z)) = 0
        have h3 := congrArg (fun f => f (R z)) hW
        have h2 := congrArg (fun f => f z) hR
        simp only [LinearMap.comp_apply] at h2 h3
        rw [map_sub, ← h3, ← h2, hz, map_zero, map_zero, sub_zero]
      · have : R (z - W (R z)) = 0 := by
          have := congrArg (fun f => f (R z)) hRW
          simp only [LinearMap.comp_apply, LinearMap.id_apply] at this
          rw [map_sub, this, sub_self]
        simp only [LinearMap.comp_apply]
        rw [this]; exact Submodule.zero_mem _)

/-- Identity (2) of Prop 3.13: Φ♯Ψ♯ − (ΦΨ)♯ = −RΦ(1 − W′R′)ΨW″, with Φ♯ := RΦW′. -/
theorem whitney_identity {A' C' A'' C'' : Type*}
    [AddCommGroup A'] [Module F A'] [AddCommGroup C'] [Module F C']
    [AddCommGroup A''] [Module F A''] [AddCommGroup C''] [Module F C'']
    (R : A →ₗ[F] C) (R' : A' →ₗ[F] C') (W' : C' →ₗ[F] A') (W'' : C'' →ₗ[F] A'')
    (Φ : A' →ₗ[F] A) (Ψ : A'' →ₗ[F] A') :
    (R ∘ₗ Φ ∘ₗ W') ∘ₗ (R' ∘ₗ Ψ ∘ₗ W'') - R ∘ₗ (Φ ∘ₗ Ψ) ∘ₗ W'' =
      -(R ∘ₗ Φ ∘ₗ (LinearMap.id - W' ∘ₗ R') ∘ₗ Ψ ∘ₗ W'') := by
  ext x
  simp only [LinearMap.sub_apply, LinearMap.comp_apply, LinearMap.neg_apply,
    LinearMap.id_apply, map_sub]
  abel

/-- **Proposition 3.14 (Reynolds-shaped systems), with π_G and B_G = ker π_G required
(IC14).** (V, π, V, ker π) is a system with compressed representatives im π. -/
def reynoldsSystem (π : A →ₗ[F] A) (hπ : π ∘ₗ π = π) : System F A where
  P := π
  Z := ⊤
  B := LinearMap.ker π
  idem := hπ
  B_le_Z := le_top
  PZ := fun _ _ => trivial
  PB := fun b hb => by
    show π (π b) = 0
    rw [LinearMap.mem_ker.1 hb, map_zero]
  ii := fun z _ => by
    show π (z - π z) = 0
    have := congrArg (fun f => f z) hπ
    simp only [LinearMap.comp_apply] at this
    rw [map_sub, this, sub_self]

/-- Prop 3.14: B ∩ V^G = 0, i.e. ker π ∩ im π = 0. -/
theorem reynolds_B_inf_CR (π : A →ₗ[F] A) (hπ : π ∘ₗ π = π) :
    (reynoldsSystem π hπ).B ⊓ LinearMap.range π = ⊥ := by
  rw [eq_bot_iff]
  rintro x ⟨hx, ⟨y, rfl⟩⟩
  have := congrArg (fun f => f y) hπ
  simp only [LinearMap.comp_apply] at this
  have hx' : π (π y) = 0 := hx
  rw [this] at hx'
  simp [hx']

/-- Prop 3.14: every π-equivariant linear map (commuting with the projections) between
Reynolds-shaped systems is admissible. -/
theorem reynolds_admissible (π : A →ₗ[F] A) (hπ : π ∘ₗ π = π) (π' : C →ₗ[F] C)
    (hπ' : π' ∘ₗ π' = π') (T : A →ₗ[F] C) (hT : T ∘ₗ π = π' ∘ₗ T) :
    Admissible (reynoldsSystem π hπ) (reynoldsSystem π' hπ') T := by
  refine ⟨fun _ _ => trivial, fun b hb => ?_⟩
  show π' (T b) = 0
  have := congrArg (fun f => f b) hT
  simp only [LinearMap.comp_apply] at this
  rw [← this, LinearMap.mem_ker.1 hb, map_zero]

end OCS
