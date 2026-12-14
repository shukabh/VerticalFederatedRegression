# Adversarial review of `one_release_theorem.md` (Lemma 0, Theorem A, Theorem B / B', tables)

Reviewer scripts: `review/rv_core.py`, `review/rv_L.py` (path-length and containment checks), `review/rv_mc.py` (Monte Carlo on adversarial designs). I also re-ran `tables.py`, `thmB.py`, `rice.py` and `rice_check.py`. No repository file was edited and nothing was committed.

## Overall verdict

**Theorem B holds, with small fixes.** None of them changes the statement for k = 1. The Rice/sup argument is sound, and the remainder is uniform. Ω_E is accounted for correctly. The path-length bound is correct and I re-derived it. The claim that "k = 2 doubles α_CI" is a valid bound but it is not forced: a spherical connector gives a cheaper k = 1 bound (fix 4). **Lemma 0 and Theorem A hold as stated.** The table numbers reproduce. Two presentation points need correcting: the footing of the comparisons, and entries above 1, which mean nothing.

## Lemma 0: correct

- (a) Correct, a.s. The rule (`stage1_vec`, `solve.stage1_rule`) computes λ_O by the exact Schur-complement formula of S3(c), so λ_O = 0 ⇔ Ĝ − γI ⪰ 0 ⇔ λ_I = 0. Then useO is decided between two zeros, and λ̂ = 0 either way. The interlacing sentence in the proof is not needed.
- (b) Correct. `stage2_solve` gates on λ_min(Ĝ + λ̂Ψ̂) on the same release, so the SSP1 gate is vacuous. This is true whenever ϑ* + q/(2√p) ≥ 1.
- (c) and (d): correct (Weyl).
- **Sharpening, worth stating.** A is exact, so λ_min(Ĝ + λΠ_O) ≤ λ_min(A) for every λ. The O-branch is therefore possible only if λ_min(A) > γ∘, and this is **deterministic**. R knows A, so R knows it. The note's condition "λ_min(A) ≤ γ∘ − σ∘e" is sufficient but not sharp.

## Theorem A: correct

- The union bound {miss} ⊆ {θ_0,j ∉ I⁰_j} ∪ {λ̂ ≠ 0} is valid and needs no independence. On {λ̂ = 0} the interval and both targets coincide.
- S5(a)(i)–(iii) at λ ≡ 0 is a verbatim specialization, with deterministic M = 0, exact Gaussianity, and S2(c) at scale σ∘.
- π_on bounds:
  - The Weyl/F_{d_A,d_O} bound is correct.
  - The closed form follows from S2(b) with E λ_max ≤ 2σ√p: t = σ(2√p(ϑ° − ϑ* − 1) − q).
  - 2F_{μ,σ∘}(γ∘) is S8b(a) at x = γ∘.
- Numbers reproduce:
  - λ_max 0.9975-quantile = 7.40.
  - B + π_on = 0.974 / 0.736 / 0.937 (closed form) at ϑ° = 4.5 / 5 / 5.
  - Same-data row: 0.838, 0.617, 0.302, 0.175.
- The claim "never worse than two-release for the same data" is literally false at ϑ_G ≤ 3.5, where both bounds are above 1 and so meaningless. It is true wherever either bound is below 1: I scanned ϑ_G ∈ [3.9, 4.7].
- Minor: the two-release side could drop α_L when ϑ_G ≥ ϑ*, because λ_min(G + λΨ) ≥ λ_min(G) holds deterministically. The difference is 0.0025.

## Theorem B: step by step

1. **Localization, M(e) ⊆ Γ: correct.**
   - I-branch: λ_I ∈ [(γ − σe − λ_min G)_+, (γ + σe − λ_min G)_+] by Weyl.
   - O-branch: λ_O^- ≤ λ_O ≤ λ_O^+ needs Weyl in both directions, hence ‖E‖_op. In addition, λ_O ≤ κ_Ψ λ_I ≤ κ_Ψ λ_I^+.
   - Checked numerically: **0 violations in 159,602 draws** with ‖E‖ ≤ σe, over 40 random designs (`rv_L.py`).
2. **Decomposition: correct, with a fixable misstatement.** "For any M, (G_M + E)(θ̃ − θ_M) = f − Eθ_M" is false for M ≠ M̂, because θ̃ is solved at M̂. It is true at M = M̂, and that is the only place it is used.
   - **Fix:** state it at M̂ only.
   - The bound |R_j| ≤ q/(1−q) √P_jj ‖G_M^{-1/2}(f − Eθ_M)‖ is deterministic and correct.
3. **Remainder: correct and uniform.**
   - On Ω_E: q_M̂ ≤ ‖E‖/λ_min(G_M̂) ≤ e/(γ/σ − e) = η_e, with s_j ≥ σ P_jj and ‖Eθ‖ ≤ σeΘ. The resulting bound depends on M only through sup-quantities over M(e), so it holds at the random M̂.
   - Markov needs only E(‖f‖/σ + Θe)² ≤ (√p + Θe)². Independence of f and E is not needed.
   - **Fix:** add the hypothesis e < γ∘/(2σ∘), so that η_e < 1.
4. **Leading term (Rice): correct.** The questions to settle:
   - *Is the process Gaussian?* Yes, with no conditioning. X(M) = ξ_j(M)/s_j(M) = ĥ_j(M)ᵀζ is linear in the joint standard coordinates ζ of (f, E). It is indexed by the **deterministic** set Γ, which depends only on (G, c, σ∘, e, γ∘). The dependence of M̂ on E is handled by inclusion: on Ω_E, |X(M̂)| ≤ sup_Γ |X|. Nothing requires X(M̂) itself to be Gaussian.
   - *Smoothness:* G + M ≻ 0 on all of Γ, since λ_min ≥ γ − σe > 0, the connector included (λ_min is concave). This holds even if G is singular. ĥ_j is rational in λ and a = P_M e_j ≠ 0, so the paths are C^∞ on each piece.
   - *Formula:* Var X = 1, so X′(t) is independent of X(t). E[X′⁺ | X = u] = sd(X′)/√(2π), with sd(X′) = ‖ĥ′‖, so E U_u = φ(u)L/√(2π). Two-sided, E U_u + E D_{−u} = 2φ(u)L/√(2π). The bound P(sup > u) ≤ Σ_starts P(|X(s)| > u) + E U_u + E D_{−u} is the standard Rice upper bound (Azaïs–Wschebor), and it is applied correctly.
   - 2Q(z − ϖ) ≤ α + 2ϖφ(z − ϖ) is correct.
   - Empirically (`rice_check.py`, re-run): P(sup|X| > z) = 0.056–0.060 against the bound 0.063–0.064 at ϑ_G = 2.5, and 0.049–0.052 against 0.052 at ϑ_G = 3.5. The bound is nearly tight for the sup.
5. **Path length: correct. I re-derived it independently.**
   - Setup: h = (a, w(a, θ_M)) with a = P_M e_j and w bilinear. ‖w(a, b)‖² = aᵀK(b)a ≤ ‖a‖²‖b‖² + (a·b)² ≤ 2‖a‖²‖b‖² (masking only removes terms).
   - Derivatives: a′ = −P_MΨa and θ′ = −P_MΨθ, with ‖Ψ‖ = 1. So ‖h′‖ ≤ ‖P_M‖‖a‖(1 + 2√2‖θ_M‖). Also ‖h‖ ≥ ‖a‖ and ‖ĥ′‖ ≤ ‖h′‖/‖h‖.
   - I-branch: ‖P_M‖ = 1/(λ_min G + λ). Integrating gives (1 + 2√2Θ) ln((γ + σe)/max(λ_min G, γ − σe)) ≤ (1 + 2√2Θ) ln((γ/σ + e)/(γ/σ − e)), which is 0.6577 at ϑ* = 2.5 and e = 7.619.
   - O-branch: ‖P_M‖ ≤ 1/(γ − σe). The concave chord bound gives a range of at most 2σe/π₀, with π₀ the left derivative at the actual top of the range.
   - Numerically, over 300 random designs (`rv_L.py`): max L_I/bound = 0.26, max pointwise ratio = 0.28, max L_O/bound = 0.16 (202 O cases).
   - Remark: "≤ 0.028(1 + 2.83Θ)" uses φ(z), i.e. ϖ = 0. At the optimizing ϖ the factor is φ(z − ϖ).
6. **Combination: correct.** {miss} ⊆ Ω_E^c ∪ {sup_Γ|X| > z − ϖ} ∪ (Ω_E ∩ {|R_j(M̂)| > ϖ s_j(M̂)}). Ω_E is paid once (α_R). The Rice term is unconditional, and the Markov term is on Ω_E. Minimizing over the deterministic (e, ϖ) is legitimate.

### Branches and the k = 2 "doubling"

- k = 1 when only one branch is live (sharp version: λ_min(A) ≤ γ∘). It is also k = 1 when both branches start at M = 0, i.e. λ_min G ≥ γ − σe. Both are correct.
- k = 2 with two start terms is a **valid** bound. But **doubling α_CI is not necessary.** The Rice bound applies to any Gaussian process whose index set contains Γ. So join the two branch starts by the **great-circle arc on the unit sphere** between ĥ_j(s₁) and ĥ_j(s₂). On that arc, X = u(t)ᵀζ is unit-variance and C^∞, and its length is the angle ∠_j ≤ π. This gives:

  **k = 2 penalty = min{ α + 2ϖφ(z−ϖ),  2φ(z−ϖ)∠_j/√(2π) }**, with ∠_j = arccos⟨ĥ_j(s₁), ĥ_j(s₂)⟩.

  - The geodesic is never longer than the note's matrix segment.
  - On a k = 2 design where both branches really occur (P(O) = 0.72, `rv_mc.py`), ∠_j = 0.04–0.22, so the extra cost is ≤ 0.009 instead of 0.045.
  - Worst case (∠ = π) the cost is √(2π)φ ≈ 0.135, so the min matters.
  - The note's "connector is O(1), not o(1)" is right in general, so the k = 2 asymptotics stay open unless ∠_j → 0.

### Corollary B′ (asymptotic): follows, with qualifications

- Choose e = 2√p + 2√(ln ϑ*). Then:
  - α_R ≤ 2/ϑ*.
  - η_e ≈ e/(2√p ϑ*) → 0.
  - Selection term = O((1 + Θ)(1 + √(ln ϑ*/p))/ϑ*).
  - Remainder, optimized over ϖ: C^{1/3} with C ≍ η_e² κ_j(√p + Θe)². That is O(ϑ*^{−2/3}) up to logs, the same order as S5(v), whose 2e^{−p(ηϑ₀−1)²} term also forces a log.
- For fixed data, κ_j → 1, Θ → 0 and k = 1 hold automatically (λ_min(A) < γ∘ eventually).
- Qualifications:
  - (i) This is rigorous for the **oracle** interval. For the bootstrap interval it is first order, the same status as S5(iv)/(v). The uniformity of S6 over M̂ is not proved.
  - (ii) Unlike S5(v), B′ is not uniform over data with bounded constants. It needs k = 1 (or ∠_j → 0).
  - (iii) "No α_L term" is **not an SSP1 advantage.** S5(v)'s α_L is an artifact of its proof. Using λ_min(G_λ) ≥ γ − λ_max(E₁) with a growing analysis radius removes it in exactly the same way. Both asymptotic statements are α_CI + o(1).

## Tables and numbers

- `tables.py` and `thmB.py` reproduce every entry: 2.1439, 0.7361, 0.3445 and 0.1937; B: 1.53/1.89, 1.24/1.50 (closed 1.31), 0.62/1.29 (closed 1.06), 0.335/0.86 (closed 0.51); S5 at ω = 11: 4.86, 2.12, 0.958, 0.482.
- Presentation corrections:
  - (a) Every entry above 1 is meaningless. B's minima at ϑ₀ = 2.5 and 5 sit in the α_R ≈ 1 corner (e ≤ 2√p), so do not rank them against S5.
  - (b) B's headline numbers use the **Monte Carlo** law of ‖E‖ ([numerical]), while the S5 column uses the closed form. On equal footing (closed form, ω = p, Θ = 0) B is slightly **worse** than S5: 1.06 vs 0.958 at 10, and 0.51 vs 0.48 at 20. It is not better.
  - (c) B's remainder constant κ_j(√p + Θe)² grows much faster in Θ than S5's ω_j ≤ (1 + 2Θ²)tr P/P_jj. At Θ = 1 and e ≈ 7.6 it is (3.3 + 7.6)² ≈ 119, against ≈ 33. On an adversarial design with Θ ≈ 2.5, B is still ≈ 0.93 (MC law) or 1.9 (closed form) at ϑ* = 50. B is non-vacuous only for large ϑ* and small Θ.

## Monte Carlo (`rv_mc.py`, 4×10⁴ releases per design, oracle s_j at M̂)

| design | regime | miss (j = 0, 5, 7, 10) | k·α + selection (e = 7.62) |
|---|---|---|---|
| ill-conditioned, Θ ≈ 2.7, ϑ* = 2.5 | ridge on, I | 0.046–0.047 | 0.118–0.126 (k = 2 by M(e), O never chosen) |
| same, transition | P(on) = 0.55, O | 0.044–0.047 | 0.057–0.058 |
| both branches live, starts ≠ 0 | P(O) = 0.72 | 0.045–0.048 | 0.100 (k = 2); 0.055 with the geodesic connector |
| Θ ≈ 2.5, ϑ* = 50 | ridge on | 0.045–0.046 | 0.046; full B ≈ 0.9 |

- The bound holds everywhere. The selection inflation at the selected point is tiny, ≤ 0.002 over nominal, because λ̂ moves by about σ while Γ spans ±σe. So the sup bound is near tight for sup_Γ but conservative for X(M̂).
- No Monte Carlo can make the full bound tight, because the Markov remainder dominates.

## Corrected statement of Theorem B

Assume e < γ∘/(2σ∘). Let Γ ⊇ M(e) be built as in the note, with the O-curve empty unless λ_min(A) > γ∘. With k ∈ {1, 2}, for every ϖ ∈ (0, z):

P[|θ̃_j − θ_{λ̂,j}| > z s_j(M̂)] ≤ α_CI + 2ϖφ(z−ϖ) + (k−1)·min{α_CI + 2ϖφ(z−ϖ), 2φ(z−ϖ)∠_j/√(2π)} + 2φ(z−ϖ)L_j/√(2π) + α_R(e) + (η_e/(1−η_e))² κ_j(√p + Θe)²/ϖ².

The decomposition identity is stated at M̂ only.

## What can safely be claimed

- **Theorem A:** "With one release, the oracle Wald interval covers the least-squares coefficient θ₀ (and θ_{λ̂}) with probability at least 1 − B_S5(ϑ°_G) − Pr[λ̂ ≠ 0], where Pr[λ̂ ≠ 0] ≤ 1 − F(2√p(ϑ°_G − ϑ*) − q). This is a rigorous finite-sample bound that is useful once the data switch the ridge off (ϑ°_G ≳ 4.6)."
- **Theorem B:** "In any regime, the one-release oracle interval for θ_{λ̂} has an explicit finite-sample miss bound: S5's terms plus a Rice selection term 2φ(z−ϖ)L_j/√(2π) and a branch-switch term at most α_CI. It tends to α_CI at rate ϑ*^{−2/3} (up to logs) when the penalty branch is determined (e.g. λ_min(A) ≤ γ∘), and it is vacuous at the operating point ϑ* = 2.5, as S5(iii) is."
