/-
  Radix–Reynolds price profile: finite verifications.
  Gregory Disney-Leugers, Encryptid Systems, 3 December 2026.

  Encoding (implementer choice E1): a matrix a ∈ Mat_μ(F₂) is the
  multi-radix-heap key κ(a) = Σ a_{il} π_{iμ+l} for the radix tuple
  (2,…,2) of length μ², π_j = 2^j (row-major digit places).  The digit
  δ_{iμ+l}(κ) is the entry a_{il}; addition of parties is digitwise
  addition mod 2, i.e. `Nat.xor` on keys.
  Core Lean 4 only; no Mathlib; no `sorry`; no `native_decide`.
-/
namespace RadixReynolds

/-- popcount of the low `f` digits -/
def popc : Nat → Nat → Nat
  | 0, _ => 0
  | f+1, x => (x % 2) + popc f (x / 2)

/-- trace pairing ⟨Λ,W⟩ = Σ Λ_{il}W_{il} mod 2 on keys with `n` digits -/
def pair (n Λ W : Nat) : Bool := popc n (Λ &&& W) % 2 == 1

/-- the character χ_Λ(W) = (-1)^{⟨Λ,W⟩} -/
def chi (n Λ W : Nat) : Int := if pair n Λ W then -1 else 1

/-- row `i` of the matrix with key `a` (digits iμ … iμ+μ-1) -/
def row (μ a i : Nat) : Nat := (a >>> (i*μ)) % (2^μ)

/-- insert a row vector into an echelon basis indexed by leading digit -/
def insAux : Nat → List Nat → Nat → (List Nat × Bool)
  | 0, b, _ => (b, false)
  | f+1, b, x =>
    if x = 0 then (b, false) else
    let h := Nat.log2 x
    let s := b.getD h 0
    if s = 0 then (b.set h x, true) else insAux f b (x ^^^ s)

def rankAux (μ : Nat) : Nat → List Nat → Nat → Nat → Nat
  | 0, _, _, r => r
  | f+1, b, a, r =>
    let x := row μ a (μ - (f+1))
    let p := insAux (μ+1) b x
    rankAux μ f p.1 a (if p.2 then r+1 else r)

/-- rank over F₂ of the matrix with key `a` -/
def rk (μ a : Nat) : Nat := rankAux μ μ (List.replicate μ 0) a 0

/-- key of diag(I_k, 0) -/
def diagI (μ k : Nat) : Nat := (List.range k).foldl (fun acc i => acc + 2^(i*μ+i)) 0

/-- number of matrices of rank r -/
def N (μ r : Nat) : Nat :=
  (List.range (2^(μ*μ))).foldl (fun acc W => if rk μ W = r then acc+1 else acc) 0

/-- K_r(Λ) = Σ_{rk W = r} χ_Λ(W) -/
def KL (μ r Λ : Nat) : Int :=
  (List.range (2^(μ*μ))).foldl (fun acc W =>
    if rk μ W = r then acc + chi (μ*μ) Λ W else acc) 0

/-- K_r(k) at the representative diag(I_k,0) -/
def K (μ r k : Nat) : Int := KL μ r (diagI μ k)

/-! ### μ = 2 -/

/-- Lean-verified: rank census of Mat₂(F₂) is 1, 9, 6. -/
theorem census2 : (N 2 0, N 2 1, N 2 2) = (1, 9, 6) := by decide

/-- Lean-verified: the character sums K_r(k), μ = 2 (rows r, columns k). -/
theorem table2 :
    [[K 2 0 0, K 2 0 1, K 2 0 2],
     [K 2 1 0, K 2 1 1, K 2 1 2],
     [K 2 2 0, K 2 2 1, K 2 2 2]] =
    [[1, 1, 1], [9, 1, -3], [6, -2, 2]] := by decide

/-- Lean-verified: for every Λ ∈ Mat₂(F₂) and every r, K_r(Λ) depends only
on rk Λ (the GL₂×GL₂ orbit invariance used in Theorem 4.3). -/
theorem orbit2 : ∀ Λ : Fin 16, ∀ r : Fin 3,
    KL 2 r.val Λ.val = K 2 r.val (rk 2 Λ.val) := by decide


/-! ### Digit-place cuts (MRH places) -/

/-- number of rank-r matrices whose MRH digit `j` equals 1 -/
def C (μ r j : Nat) : Nat :=
  (List.range (2^(μ*μ))).foldl (fun acc W =>
    if rk μ W = r ∧ (W >>> j) % 2 = 1 then acc+1 else acc) 0

/-- Lean-verified (μ = 2): every digit place j, every rank r ≥ 1:
C_r(j)·(2^μ-1)² = N_r·(2^μ-2^{μ-r})·2^{μ-1}  (Proposition 4.2). -/
theorem digit2 : ∀ j : Fin 4, ∀ r : Fin 2,
    C 2 (r.val+1) j.val * 9 = N 2 (r.val+1) * (4 - 2^(2-(r.val+1))) * 2 := by decide

/-- the ratio inequality of Theorem 4.4, cross-multiplied, at (μ,k) -/
def ratioOK (μ k : Nat) : Bool :=
  (2^(μ-1) : Int) * (N μ 1) * ((N μ μ : Int) - K μ μ k)
    ≤ ((2^μ : Int) - 1) * (N μ μ) * ((N μ 1 : Int) - K μ 1 k)

def ratioEq (μ k : Nat) : Bool :=
  (2^(μ-1) : Int) * (N μ 1) * ((N μ μ : Int) - K μ μ k)
    == ((2^μ : Int) - 1) * (N μ μ) * ((N μ 1 : Int) - K μ 1 k)

/-- Lean-verified: ρ₂ = 3/2, attained at k = 1, strict at k = 2. -/
theorem rho2 : ratioEq 2 1 = true ∧ ratioOK 2 2 = true ∧ ratioEq 2 2 = false := by decide

/-- Lean-verified (μ = 2): |K_μ(k)|·(2^μ-1) ≤ N_μ for k ≥ 1 (Lemma 4.5). -/
theorem kappa2 : ∀ k : Fin 2, (K 2 2 (k.val+1)).natAbs * 3 ≤ N 2 2 := by decide

/-! ### μ = 3 -/

set_option maxRecDepth 1000000

theorem census3 : (N 3 0, N 3 1, N 3 2, N 3 3) = (1, 49, 294, 168) := by decide

theorem table3 :
    [[K 3 1 1, K 3 1 2, K 3 1 3],
     [K 3 2 1, K 3 2 2, K 3 2 3],
     [K 3 3 1, K 3 3 2, K 3 3 3]] =
    [[17, 1, -7], [6, -10, 14], [-24, 8, -8]] := by decide +kernel

theorem digit3 : ∀ j : Fin 9, ∀ r : Fin 3,
    C 3 (r.val+1) j.val * 49 = N 3 (r.val+1) * (8 - 2^(3-(r.val+1))) * 4 := by decide +kernel

/-- Lean-verified: ρ₃ = 7/4, attained at k = 1, strict at k = 2, 3. -/
theorem rho3 : ratioEq 3 1 = true ∧ ratioOK 3 2 = true ∧ ratioOK 3 3 = true
    ∧ ratioEq 3 2 = false ∧ ratioEq 3 3 = false := by decide +kernel

theorem kappa3 : ∀ k : Fin 3, (K 3 3 (k.val+1)).natAbs * 7 ≤ N 3 3 := by decide +kernel


/-! ### MRH digit law and MRH level ultrametric -/

/-- Party addition is digitwise addition mod 2 of MRH keys (radix 2 places). -/
theorem digit_add (a b j : Nat) :
    (a ^^^ b).testBit j = (a.testBit j != b.testBit j) := Nat.testBit_xor a b j

/-- MRH level of two keys in one block: 1 + most significant differing digit,
and 0 for equal keys (implementer choice E3). -/
def lev (a b : Nat) : Nat := if a = b then 0 else Nat.log2 (a ^^^ b) + 1

/-- Lean-verified (μ = 2, keys < 16): the MRH level is an ultrametric. -/
theorem lev_ultra2 : ∀ a b c : Fin 16,
    lev a.val c.val ≤ max (lev a.val b.val) (lev b.val c.val) := by decide

/-- Lean-verified (μ = 2): the MRH level is translation invariant. -/
theorem lev_transl2 : ∀ a b c : Fin 16,
    lev (a.val ^^^ c.val) (b.val ^^^ c.val) = lev a.val b.val := by decide

/-- The arithmetic step of Theorem 4.4: with Q = 2^μ and R = 2^k ≥ 2,
Q·R ≤ 2·Q·(R-1), with equality iff R = 2. -/
theorem ratio_step (Q R : Nat) (hR : 2 ≤ R) : Q * R ≤ 2 * Q * (R - 1) := by
  have h : R ≤ 2 * (R - 1) := by omega
  calc Q * R ≤ Q * (2 * (R - 1)) := Nat.mul_le_mul_left Q h
    _ = 2 * Q * (R - 1) := by rw [← Nat.mul_assoc, Nat.mul_comm Q 2]

theorem ratio_step_strict (Q R : Nat) (hQ : 1 ≤ Q) (hR : 3 ≤ R) :
    Q * R < 2 * Q * (R - 1) := by
  have h : R < 2 * (R - 1) := by omega
  calc Q * R < Q * (2 * (R - 1)) := Nat.mul_lt_mul_of_pos_left h hQ
    _ = 2 * Q * (R - 1) := by rw [← Nat.mul_assoc, Nat.mul_comm Q 2]

end RadixReynolds
