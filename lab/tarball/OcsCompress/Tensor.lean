/-
  Observed Compressions — Theorem 3.11 (Layering in width).

  Author: Gregory Disney-Leugers, Encryptid Systems.
  Source: "Observed Compressions", Gregory Disney-Leugers, Encryptid Systems,
  10 November 2026, §3, Theorem 3.11 (PDF p. 16).

  IMPLEMENTER CHOICES in this file (not the paper's):
  * IC8. "Z₁ ⊗ Z₂ ⊂ V₁ ⊗ V₂" is the range of `map Z₁.subtype Z₂.subtype`
    (injective over a field: `TensorProduct.map_injective_of_flat_flat`).
  * IC9. "B₁ ⊗ Z₂ + Z₁ ⊗ B₂" is the image in V₁ ⊗ V₂ of
    range(B₁ ⊗ Z₂ → Z₁ ⊗ Z₂) ⊔ range(Z₁ ⊗ B₂ → Z₁ ⊗ Z₂), with B₁, B₂ viewed inside
    Z₁, Z₂ (IC4). This is the paper's subspace, written as a sum of two images.
  * IC10. "Linear Aᵢ on Vᵢ" is generalised to Aᵢ : Vᵢ → Vᵢ' between systems Sᵢ → Sᵢ';
    the paper's case is Sᵢ' = Sᵢ.
  * NOT FORMALISED: the Hilbert-space norm identity ‖P₁ ⊗ P₂‖ = ‖P₁‖‖P₂‖ (the paper
    itself cites it from [92, 2.3]; Mathlib has no Hilbert tensor product norm for it).
-/
import OcsCompress.System

namespace OCS

open TensorProduct

set_option linter.unusedSectionVars false

variable {F : Type*} [Field F] [CharZero F]
variable {V₁ V₂ W₁ W₂ : Type*}
  [AddCommGroup V₁] [Module F V₁] [AddCommGroup V₂] [Module F V₂]
  [AddCommGroup W₁] [Module F W₁] [AddCommGroup W₂] [Module F W₂]

namespace Admissible

variable {Sj : System F V₁} {Si : System F V₂} {A : V₁ →ₗ[F] V₂}

/-- A restricted to B (inside Z) → B (inside Z). -/
def onBZ (h : Admissible Sj Si A) : Sj.BZ →ₗ[F] Si.BZ :=
  (h.onZ.domRestrict Sj.BZ).codRestrict Si.BZ (fun b => h.mapB _ b.2)

end Admissible

variable (S₁ : System F V₁) (S₂ : System F V₂)

/-- The inclusion Z₁ ⊗ Z₂ → V₁ ⊗ V₂. -/
def tZincl : S₁.Z ⊗[F] S₂.Z →ₗ[F] V₁ ⊗[F] V₂ := map S₁.Z.subtype S₂.Z.subtype

/-- B₁ ⊗ Z₂ + Z₁ ⊗ B₂ inside Z₁ ⊗ Z₂. -/
def tK : Submodule F (S₁.Z ⊗[F] S₂.Z) :=
  LinearMap.range (map S₁.BZ.subtype LinearMap.id) ⊔
    LinearMap.range (map LinearMap.id S₂.BZ.subtype)

/-- Z₁ ⊗ Z₂ ⊂ V₁ ⊗ V₂. -/
def tZ : Submodule F (V₁ ⊗[F] V₂) := LinearMap.range (tZincl S₁ S₂)

/-- B₁ ⊗ Z₂ + Z₁ ⊗ B₂ ⊂ V₁ ⊗ V₂. -/
def tB : Submodule F (V₁ ⊗[F] V₂) := (tK S₁ S₂).map (tZincl S₁ S₂)

theorem tZincl_injective : Function.Injective (tZincl S₁ S₂) :=
  map_injective_of_flat_flat _ _ Subtype.val_injective Subtype.val_injective

theorem tmul_mem_tB_left (b : V₁) (hb : b ∈ S₁.B) (z : V₂) (hz : z ∈ S₂.Z) :
    b ⊗ₜ[F] z ∈ tB S₁ S₂ :=
  ⟨⟨b, S₁.B_le_Z hb⟩ ⊗ₜ ⟨z, hz⟩, Submodule.mem_sup_left ⟨⟨⟨b, S₁.B_le_Z hb⟩, hb⟩ ⊗ₜ ⟨z, hz⟩, rfl⟩, rfl⟩

theorem tmul_mem_tB_right (z : V₁) (hz : z ∈ S₁.Z) (b : V₂) (hb : b ∈ S₂.B) :
    z ⊗ₜ[F] b ∈ tB S₁ S₂ :=
  ⟨⟨z, hz⟩ ⊗ₜ ⟨b, S₂.B_le_Z hb⟩, Submodule.mem_sup_right ⟨⟨z, hz⟩ ⊗ₜ ⟨⟨b, S₂.B_le_Z hb⟩, hb⟩, rfl⟩, rfl⟩

section maps
variable {S₁ S₂} {S₁' : System F W₁} {S₂' : System F W₂}
  {A₁ : V₁ →ₗ[F] W₁} {A₂ : V₂ →ₗ[F] W₂}

theorem tZincl_comm (h₁ : Admissible S₁ S₁' A₁) (h₂ : Admissible S₂ S₂' A₂) :
    map A₁ A₂ ∘ₗ tZincl S₁ S₂ = tZincl S₁' S₂' ∘ₗ map h₁.onZ h₂.onZ := by
  apply TensorProduct.ext'; intro a b; rfl

theorem tK_preserved (h₁ : Admissible S₁ S₁' A₁) (h₂ : Admissible S₂ S₂' A₂)
    (k : S₁.Z ⊗[F] S₂.Z) (hk : k ∈ tK S₁ S₂) : map h₁.onZ h₂.onZ k ∈ tK S₁' S₂' := by
  suffices hle : tK S₁ S₂ ≤ (tK S₁' S₂').comap (map h₁.onZ h₂.onZ) from hle hk
  refine sup_le (fun x hx => ?_) (fun x hx => ?_)
  · obtain ⟨t, rfl⟩ := hx
    have e : map h₁.onZ h₂.onZ ∘ₗ map S₁.BZ.subtype LinearMap.id =
        map S₁'.BZ.subtype LinearMap.id ∘ₗ map h₁.onBZ h₂.onZ := by
      apply TensorProduct.ext'; intro a b; rfl
    show (map h₁.onZ h₂.onZ ∘ₗ map S₁.BZ.subtype LinearMap.id) t ∈ tK S₁' S₂'
    rw [e]; exact Submodule.mem_sup_left ⟨_, rfl⟩
  · obtain ⟨t, rfl⟩ := hx
    have e : map h₁.onZ h₂.onZ ∘ₗ map LinearMap.id S₂.BZ.subtype =
        map LinearMap.id S₂'.BZ.subtype ∘ₗ map h₁.onZ h₂.onBZ := by
      apply TensorProduct.ext'; intro a b; rfl
    show (map h₁.onZ h₂.onZ ∘ₗ map LinearMap.id S₂.BZ.subtype) t ∈ tK S₁' S₂'
    rw [e]; exact Submodule.mem_sup_right ⟨_, rfl⟩

theorem tZ_preserved (h₁ : Admissible S₁ S₁' A₁) (h₂ : Admissible S₂ S₂' A₂)
    (z : V₁ ⊗[F] V₂) (hz : z ∈ tZ S₁ S₂) : map A₁ A₂ z ∈ tZ S₁' S₂' := by
  obtain ⟨t, rfl⟩ := hz
  rw [← LinearMap.comp_apply, tZincl_comm h₁ h₂]; exact ⟨_, rfl⟩

theorem tB_preserved (h₁ : Admissible S₁ S₁' A₁) (h₂ : Admissible S₂ S₂' A₂)
    (z : V₁ ⊗[F] V₂) (hz : z ∈ tB S₁ S₂) : map A₁ A₂ z ∈ tB S₁' S₂' := by
  obtain ⟨t, ht, rfl⟩ := hz
  rw [← LinearMap.comp_apply, tZincl_comm h₁ h₂]
  exact ⟨_, tK_preserved h₁ h₂ t ht, rfl⟩

end maps

theorem P_admissible (S : System F V₁) : Admissible S S S.P := ⟨S.PZ, S.PB⟩

/-- **Theorem 3.11.** S₁ ⊗ S₂ := (V₁ ⊗ V₂, P₁ ⊗ P₂, Z₁ ⊗ Z₂, B₁ ⊗ Z₂ + Z₁ ⊗ B₂) is a system. -/
def tensor : System F (V₁ ⊗[F] V₂) where
  P := map S₁.P S₂.P
  Z := tZ S₁ S₂
  B := tB S₁ S₂
  idem := by rw [← map_comp, S₁.idem, S₂.idem]
  B_le_Z := LinearMap.map_le_range
  PZ := tZ_preserved (P_admissible S₁) (P_admissible S₂)
  PB := tB_preserved (P_admissible S₁) (P_admissible S₂)
  ii := by
    rintro _ ⟨t, rfl⟩
    have hc := tZincl_comm (P_admissible S₁) (P_admissible S₂)
    have e : tZincl S₁ S₂ t - map S₁.P S₂.P (tZincl S₁ S₂ t) =
        tZincl S₁ S₂ (t - map S₁.PZmap S₂.PZmap t) := by
      rw [← LinearMap.comp_apply (map S₁.P S₂.P), hc, map_sub]; rfl
    rw [e]
    refine ⟨_, ?_, rfl⟩
    clear e hc
    induction t using TensorProduct.induction_on with
    | zero => simp
    | tmul a b =>
      have ha : a - S₁.PZmap a ∈ S₁.BZ := by
        simpa using S₁.ii a a.2
      have hb : b - S₂.PZmap b ∈ S₂.BZ := by
        simpa using S₂.ii b b.2
      have split : a ⊗ₜ[F] b - map S₁.PZmap S₂.PZmap (a ⊗ₜ[F] b) =
          (a - S₁.PZmap a) ⊗ₜ b + S₁.PZmap a ⊗ₜ (b - S₂.PZmap b) := by
        rw [map_tmul, sub_tmul, tmul_sub]; abel
      rw [split]
      exact Submodule.add_mem _ (Submodule.mem_sup_left ⟨⟨_, ha⟩ ⊗ₜ b, rfl⟩)
        (Submodule.mem_sup_right ⟨S₁.PZmap a ⊗ₜ ⟨_, hb⟩, rfl⟩)
    | add x y hx hy =>
      have : x + y - map S₁.PZmap S₂.PZmap (x + y) =
          (x - map S₁.PZmap S₂.PZmap x) + (y - map S₁.PZmap S₂.PZmap y) := by
        rw [map_add]; abel
      rw [this]; exact Submodule.add_mem _ hx hy

/-- Z₁ ⊗ Z₂ ≅ (the subspace Z₁ ⊗ Z₂ of V₁ ⊗ V₂). -/
noncomputable def tZequiv : S₁.Z ⊗[F] S₂.Z ≃ₗ[F] (tensor S₁ S₂).Z :=
  LinearEquiv.ofInjective (tZincl S₁ S₂) (tZincl_injective S₁ S₂)

theorem tK_map_eq : (tK S₁ S₂).map (tZequiv S₁ S₂ : S₁.Z ⊗[F] S₂.Z →ₗ[F] (tensor S₁ S₂).Z) =
    (tensor S₁ S₂).BZ := by
  ext x
  rw [Submodule.mem_map_equiv, Submodule.mem_comap]
  have hx : (x : V₁ ⊗[F] V₂) = tZincl S₁ S₂ ((tZequiv S₁ S₂).symm x) := by
    conv_lhs => rw [← (tZequiv S₁ S₂).apply_symm_apply x]
    rfl
  constructor
  · intro h; rw [Submodule.coe_subtype, hx]; exact ⟨_, h, rfl⟩
  · rintro ⟨k, hk, hk'⟩
    rw [Submodule.coe_subtype, hx] at hk'
    rwa [← tZincl_injective S₁ S₂ hk']

/-- **Theorem 3.11 (observable).** The observable of S₁ ⊗ S₂ is canonically ≅ O₁ ⊗ O₂. -/
noncomputable def obsEquiv : (tensor S₁ S₂).O ≃ₗ[F] S₁.O ⊗[F] S₂.O :=
  (Submodule.Quotient.equiv (tK S₁ S₂) (tensor S₁ S₂).BZ (tZequiv S₁ S₂)
      (tK_map_eq S₁ S₂)).symm.trans
    (quotientTensorQuotientEquiv S₁.BZ S₂.BZ).symm

/-- Canonicity: q(z₁ ⊗ z₂) ↦ q₁ z₁ ⊗ q₂ z₂. -/
theorem obsEquiv_tmul (z₁ : S₁.Z) (z₂ : S₂.Z) :
    obsEquiv S₁ S₂ ((tensor S₁ S₂).q ⟨(z₁ : V₁) ⊗ₜ (z₂ : V₂), ⟨z₁ ⊗ₜ z₂, rfl⟩⟩) =
      S₁.q z₁ ⊗ₜ S₂.q z₂ := by
  have : (⟨(z₁ : V₁) ⊗ₜ (z₂ : V₂), ⟨z₁ ⊗ₜ z₂, rfl⟩⟩ : (tensor S₁ S₂).Z) =
      tZequiv S₁ S₂ (z₁ ⊗ₜ z₂) := rfl
  rw [this]
  simp only [obsEquiv, Submodule.Quotient.equiv_symm, Submodule.mkQ_apply]
  erw [LinearEquiv.trans_apply, Submodule.Quotient.equiv_apply]
  rw [Submodule.mapQ_apply, LinearEquiv.coe_coe, LinearEquiv.symm_apply_apply]
  exact quotientTensorQuotientEquiv_symm_apply_mk_tmul _ _ _ _

/-- **Theorem 3.11 (compression).** (A₁ ⊗ A₂)_{P₁⊗P₂} = (A₁)_{P₁} ⊗ (A₂)_{P₂} exactly. -/
theorem thm_3_11_compress (A₁ : V₁ →ₗ[F] V₁) (A₂ : V₂ →ₗ[F] V₂) :
    compressL (tensor S₁ S₂) (tensor S₁ S₂) (map A₁ A₂) =
      map (compressL S₁ S₁ A₁) (compressL S₂ S₂ A₂) := by
  apply TensorProduct.ext'; intro a b; rfl

/-- **Theorem 3.11 (admissibility).** If A₁, A₂ are admissible, so is A₁ ⊗ A₂. -/
theorem thm_3_11_admissible {S₁' : System F W₁} {S₂' : System F W₂}
    {A₁ : V₁ →ₗ[F] W₁} {A₂ : V₂ →ₗ[F] W₂}
    (h₁ : Admissible S₁ S₁' A₁) (h₂ : Admissible S₂ S₂' A₂) :
    Admissible (tensor S₁ S₂) (tensor S₁' S₂') (map A₁ A₂) :=
  ⟨tZ_preserved h₁ h₂, tB_preserved h₁ h₂⟩

/-- **Theorem 3.11 (induced map).** [A₁ ⊗ A₂] = [A₁] ⊗ [A₂] under the identification of
observables. -/
theorem thm_3_11_induced {S₁' : System F W₁} {S₂' : System F W₂}
    {A₁ : V₁ →ₗ[F] W₁} {A₂ : V₂ →ₗ[F] W₂}
    (h₁ : Admissible S₁ S₁' A₁) (h₂ : Admissible S₂ S₂' A₂) (o : (tensor S₁ S₂).O) :
    obsEquiv S₁' S₂' ((thm_3_11_admissible S₁ S₂ h₁ h₂).induced o) =
      map h₁.induced h₂.induced (obsEquiv S₁ S₂ o) := by
  obtain ⟨z, rfl⟩ := Submodule.mkQ_surjective _ o
  obtain ⟨t, rfl⟩ := (tZequiv S₁ S₂).surjective z
  induction t using TensorProduct.induction_on with
  | zero => simp
  | tmul a b =>
    have e1 := obsEquiv_tmul S₁ S₂ a b
    have e2 := obsEquiv_tmul S₁' S₂' (h₁.onZ a) (h₂.onZ b)
    have : (tZequiv S₁ S₂ (a ⊗ₜ b)) = ⟨(a : V₁) ⊗ₜ (b : V₂), ⟨a ⊗ₜ b, rfl⟩⟩ := rfl
    rw [this, e1, Admissible.induced_q]
    exact e2
  | add x y hx hy =>
    simp only [map_add] at hx hy ⊢
    rw [hx, hy]
