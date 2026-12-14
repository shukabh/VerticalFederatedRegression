# When does one-release SSP beat the two-stage protocol? A noise-ratio proposition

Scratch note, 2026-12-14. No paper was edited and nothing was committed. The scripts are in this folder:
- `setup_info.py`: per-dataset σ1, σ2, mode, p, d_A and q at fold 0, ε = 1 (`setup_info.json`).
- `per_dataset.py`: Monte Carlo of both ridge rules, eigenvalue shifts, first-order risks, the critical ratios and a direct fold-0 Monte Carlo of both procedures (`per_dataset.json`, `per_dataset.log`).
- `brackets.py`: universal brackets and concentration bounds.
- `table.py`: the comparison table and hit rates (`table.md`).

The whole run takes under 30 s of CPU under `nice -n 19`, with R = 300 draws.

Status labels:
- **[rigorous]**: a complete proof.
- **[uses S…]**: rigorous given the named lemma of Appendix E.
- **[first order]**: a linearization in E/λ_min(G + λΨ), with the dropped terms of relative order η = ‖E‖/λ_min(G + λΨ).
- **[heuristic]**: an argument without a proof.
- **[numerical]**: Monte Carlo.

---

## 0. Setup

The data are fixed and every probability is over the mechanism's noise. G = XᵀX and c = Xᵀy. R's block A (d_A × d_A) is exact, and p is the dimension. W denotes a **unit masked symmetric Gaussian matrix**: independent N(0, 1) entries on and above the diagonal outside A, mirrored, and zero on A. Setting I uses ϑ* = 2.5, α_L = 0.0025, κ_Ψ = 2 and f1 = 0.25.

Notation:
- a := 2ϑ*√p.
- q = q(p, d_A) is the exact radius unit (an upper confidence bound on the (1 − α_L) quantile of λ_max(W)).
- ρ := σ2/σ1.
- s := σ∘/σ2. Joint y'y mode gives s = √(1 − f1) = 0.8660; separate mode gives s = √((1 − f1 − f_y)/(1 − f_y)) = 0.8498 (f_y = 0.1).
- σ∘ = sσ2 = ρsσ1.

**Two-stage (I).** Ĝ1 = G + σ1W1 and γ = 2ϑ*σ2√p + qσ1 = σ1(aρ + q). On the Ψ = I branch, λ = (γ − L1)_+ with L1 := λ_min(Ĝ1). Stage 2 is independent: Ĝ2 = G + σ2W2, ĉ2 = c + σ2 z2, and θ̃ = (Ĝ2 + λΨ)⁻¹ĉ2.

**One release (SSP1).** Ĝ = G + σ∘W and γ∘ = σ∘(a + q) = σ1ρs(a + q). On the Ψ = I branch, λ∘ = (γ∘ − L∘)_+ with L∘ := λ_min(Ĝ). The estimate uses the same release.

Write λ_u := γ − L1 and λ_u∘ := γ∘ − L∘ for the *unclipped* ridges. Then λ = (λ_u)_+, and t ↦ t_+ is nondecreasing.

**Eigenvalue shift.** h(σ) := E λ_min(G + σW), δ(σ) := λ_min(G) − h(σ) and m(σ) := δ(σ)/σ. Also m_W := E λ_max(W), and m1 := m(σ1), m∘ := m(σ∘).

---

## 1. Thresholds [rigorous]

**Proposition 1.**
γ∘ − γ = σ1 [ρ(s(a + q) − a) − q].

Hence, when s(a + q) > a (true in every case below), γ∘ ≥ γ if and only if

  **ρ ≥ ρ*_γ := q / (s(a + q) − a).**

Moreover ρ*_γ > 1/s always, because ρ*_γ ≥ 1/s ⟺ sq ≥ s(a + q) − a ⟺ a ≥ sa.

*Proof.* Substitute σ∘ = ρsσ1 and σ2 = ρσ1. The expression is affine and increasing in ρ. □

**Values** (q from `vfr/r1_quantiles.json`):

| configuration | 1/s | ρ*_γ |
|---|---|---|
| p = 11, d_A = 5, joint (synthetic) | 1.155 | **1.766** |
| real datasets | 1.155 (joint), 1.177 (separate) | 1.70 (p = 4) to 2.17 (gas, p = 129) |

On the real datasets ρ*_γ is per dataset (see the table in §6).

The threshold alone is not the right object. The one-release rule also reads its eigenvalue from a noisier matrix whenever σ∘ > σ1 (ρ > 1/s). That eigenvalue is biased further down, so the ridge is larger again.

---

## 2. The downward bias of λ_min grows with the noise scale [rigorous]

**Lemma 2.** For any symmetric G and any masked W (any mask, any variances, as long as W is symmetric in law, W =ᵈ −W):
- (a) h is concave and even on ℝ, so h is nonincreasing on [0, ∞) and δ(σ) ≥ 0 is nondecreasing.
- (b) m(σ) = δ(σ)/σ is nondecreasing on (0, ∞).
- (c) 0 ≤ m(σ) ≤ m_W, with m(σ) → m_W as σ → ∞. If λ_min(G) is simple, m(σ) → 0 as σ → 0.
- (d) If 0 < σ ≤ σ', then δ(σ') − δ(σ) ≥ (σ' − σ) m(σ) ≥ 0 and δ(σ') − δ(σ) ≤ σ' m_W − σ m(σ).

*Proof.*
- (a) σ ↦ λ_min(G + σW) = min_{‖v‖=1} (vᵀGv + σ vᵀWv) is a minimum of affine functions, so it is concave for each W, and h is concave. Since W =ᵈ −W, h(σ) = h(−σ). A concave even function is maximized at 0 and nonincreasing on [0, ∞).
- (b) By concavity, the chord slope (h(σ) − h(0))/σ = −m(σ) is nonincreasing in σ > 0.
- (c) The lower bound is (a). Weyl gives λ_min(G + σW) ≥ λ_min(G) + σλ_min(W). Taking expectations and using λ_min(W) =ᵈ −λ_max(W) gives δ(σ) ≤ σm_W. As σ → ∞, λ_min(G + σW)/σ → λ_min(W), and dominated convergence applies (|λ_min| ≤ ‖G‖ + σ‖W‖). For a simple λ_min(G) with eigenvector v, h'(0) = E vᵀWv = 0.
- (d) δ(σ') = σ'm(σ') ≥ σ'm(σ) by (b). The upper bound follows from (c). □

In words, the downward bias of λ_min per unit noise rises from 0 (well-separated λ_min(G), small noise) to m_W (G negligible against the noise, the "isotropic" limit).

**Values** [numerical]:
- m_W = 4.98 at p = 11, d_A = 5. On the real data m_W runs from 2.4 (p = 5) to 20.1 (p = 129).
- The ridge-on real datasets have m1 between 0.13 (protein, λ_min(G) = 74) and 19.8 (gas, λ_min(G) ≈ 0).

---

## 3. Ordering of the selected ridges (Ψ = I branch)

**Proposition 3 (means).** E λ_u∘ − E λ_u = σ1 D(ρ), where

  **D(ρ) = ρs(a + q + m∘) − aρ − q − m1**, with m∘ = m(ρsσ1) and m1 = m(σ1).

Define

  **ρ*(m) := (q + m) / (s(a + q + m) − a),**

which is decreasing in m and satisfies 1/s < ρ*(m_W) ≤ ρ*(m) ≤ ρ*(0) = ρ*_γ. Then the following hold.

- (i) **Universal, one release has the smaller ridge.** If ρ ≤ 1/s (that is, σ∘ ≤ σ1), then D(ρ) ≤ −a(1/s − 1) < 0 for every G.
- (ii) **Universal, one release has the larger ridge.** If ρ ≥ ρ*_γ, then D(ρ) ≥ 0 for every G.
- (iii) **Data-dependent.** If ρ ≥ ρ*(m1), then D(ρ) ≥ 0. If ρ ≤ ρ_low(m1) := (q + m1)/(s(a + q + m_W) − a), then D(ρ) ≤ 0. So the crossing ρ_λ(G) lies in [max(1/s, ρ_low(m1)), ρ*(m1)] ⊂ (1/s, ρ*_γ].
- (iv) **Isotropic limit.** As λ_min(G)/σ1 → 0 with G/σ1 → 0, the crossing tends to ρ*(m_W). That is **1.456** at p = 11, and 1.46–1.57 on the real configurations.

On the event that both ridges are on, E λ = E λ_u, so the same statements hold for the selected λ. In general E λ ≥ E λ_u and the clipping only helps the larger-γ design; λ = (λ_u)_+ preserves stochastic order.

*Proof.*
- [rigorous] E λ_u = γ − h(σ1) = γ − λ_min(G) + σ1m1 and E λ_u∘ = γ∘ − λ_min(G) + σ∘m∘. Subtract and use Proposition 1.
- ρ*(m) is decreasing because d/dm has the sign of (s − 1)a < 0.
- (i) If ρs ≤ 1, then Lemma 2(b) gives m∘ ≤ m1, so ρs·m∘ − m1 ≤ 0. Also ρ(s(a + q) − a) − q is increasing in ρ and equals −a(1/s − 1) at ρ = 1/s.
- (ii) and (iii) For ρ > 1/s, Lemma 2(b) gives m∘ ≥ m1, so D ≥ ρs(a + q + m1) − aρ − q − m1. This is ≥ 0 iff ρ ≥ ρ*(m1) ≤ ρ*_γ. The upper bound uses m∘ ≤ m_W.
- (iv) Lemma 2(c). □

**Proposition 4 (stochastic ordering) [rigorous].** Take the two releases independent (any coupling works). If D(ρ) > 0, then

  Pr[λ∘ < λ] ≤ exp(−σ1²D(ρ)² / (4(σ1² + σ∘²))),

and symmetrically Pr[λ∘ > λ] ≤ exp(−σ1²D² / (4(σ1² + σ∘²))) if D < 0. On the Ψ = I branch this holds with λ_u; for (·)_+ it holds because {λ∘ < λ} ⊆ {λ_u∘ < λ_u}.

*Proof.*
- λ_min is 1-Lipschitz in operator norm, and ‖ΔW‖_op ≤ ‖ΔW‖_F ≤ √2‖Δz‖₂ in the iid coordinates z.
- So (z1, z∘) ↦ λ_u∘ − λ_u is Lipschitz with constant L = √2·√(σ1² + σ∘²).
- Gaussian concentration (Tsirelson–Ibragimov–Sudakov) gives Pr[f − Ef ≤ −t] ≤ e^{−t²/2L²}. Take t = σ1D. □

**Values.**
- *Synthetic*, ρ = 0.644 < 1/s: the threshold part alone gives D ≤ −4.708, and the eigenvalue part has the same sign (Lemma 2). So **Pr[λ∘ > λ] ≤ 0.0146 in every cell**. The observed λ∘/λ is about 0.69 at n = 1000 and decreases with n.
- *Real data*: the bound is loose because the Lipschitz constant √2σ overstates the actual s.d. of λ, which is ≈ 0.8σ. It gives 8·10⁻¹¹ for gas and 0.03 for elevators and forest, but 0.13 for housing. The Monte Carlo Pr[λ∘ ≥ λ] is 1.00 for every ridge-on dataset with ρ ≥ 2.17, and 0.85–0.99 for ρ in [1.66, 1.97].

---

## 4. Translation to accuracy

The risk is E‖θ̃ − θ0‖²_H for a PSD weight H. Two choices:
- H = G/n with θ0 = G⁻¹c gives the fixed-design (in-sample) prediction risk.
- H = Ĥ_test with the test response gives the held-out test MSE, which is what is reported.

### 4a. Ridge off (λ = λ∘ = 0)

**Theorem 5.** Let ξ(σ) := (G)⁻¹(f − Eθ0), with E = σW and f = σz. This is the linear part of θ̃ − θ0 at λ = 0 [uses S5(i), S5(ii)].
- (i) [rigorous] ξ∘ =ᵈ s·ξ2 exactly. For every H ⪰ 0 and every t, Pr[‖ξ∘‖_H > t] = Pr[‖ξ2‖_H > t/s] ≤ Pr[‖ξ2‖_H > t]. Hence E‖ξ∘‖²_H = s² E‖ξ2‖²_H = s²σ2² tr(HG⁻¹(I + K(θ0))G⁻¹).
- (ii) [uses S5(ii)] The remainder R satisfies |R_j| ≤ (η/(1 − η))·√(G⁻¹)_jj·‖G^{-1/2}(f − Eθ0)‖ with η = ‖E‖/λ_min(G). It is of relative order η and scales with the same σ.
- (iii) [uses S9, first order] The mechanism bias −σ²B(G)θ0 + O(σ⁴) also scales by s².

So, at first order, **the mechanism part of the error of SSP1 is exactly s² = 0.75 (joint) or 0.72 (separate) times that of the two-stage protocol, for every ρ.**

The test-MSE ratio is (S + s²M)/(S + M), where S is the sampling error and M the mechanism error.
- The huge-n datasets have M/S ≈ 10⁻⁴, hence a tie; kin40k shows 0.9999, significant "lower".
- The synthetic ridge-off cells have slope-RMSE ratios of 0.87–0.95.

The proof of (i) is that (W, z) ↦ (sW, sz) maps the law at σ2 to the law at σ∘ and ξ is linear in (E, f). The event {λ∘ = 0} is reached earlier (at smaller λ_min(G)) iff γ∘ − σ∘m∘ < γ − σ1m1, roughly iff ρ < ρ_λ (Proposition 3). Theorem A of `reports/onerelease/one_release_theorem.md` covers the transition: the union bound with π_on.

### 4b. Ridge on

**Risk functional** [first order]. For a fixed penalty λΨ with P = (G + λΨ)⁻¹ and θ_λ = Pc:

  R(λ, σ) := B(λ) + σ²V(λ),  B(λ) = ‖θ_λ − θ0‖²_H = λ²θ0ᵀΨPHPΨθ0,  V(λ) = tr(PHP(I + K)),

with K := K(θ_λ) (S5's Cov(Eθ)/σ²).
- For the two-stage protocol, λ is independent of the stage-2 noise. So E‖θ̃ − θ0‖²_H = R(λ, σ2) + (cross and remainder terms of relative order η) [uses S5(i)–(ii); first order]. The cross term is 2(θ_λ − θ0)ᵀH·E[R], where E[ξ] = 0.
- For SSP1, λ∘ depends on the same E. The cross term E[(θ_λ∘ − θ0)ᵀHξ(λ∘)] is a selection effect and is **[heuristic]**: it is not bounded here.
- The fold-0 Monte Carlo of the actual procedures agrees with the first-order prediction to within 0.5% in ratio on every dataset (table columns "predicted" and "MC fold 0").

**Lemma 6 [rigorous].** Let Ψ = I, let H be a function of G (H = G/n or H = I), and freeze K at one value K₀ ⪰ 0 for both designs. Then:
- B(λ) is nondecreasing in λ.
- V(λ) is nonincreasing in λ.
- For λ' ≥ λ, (λ/λ')²V(λ) ≤ V(λ') ≤ V(λ).

*Proof.* Let μ_k and u_k be the eigenpairs of G and h_k = h(μ_k). Then B(λ) = Σ h_k(u_kᵀθ0)² λ²/(μ_k + λ)², which is increasing in λ. Also PHP = Σ h_k(μ_k + λ)⁻² u_ku_kᵀ decreases in Loewner order, so tr(PHPK₀') with K₀' = I + K₀ ⪰ 0 decreases. Finally ((μ + λ)/(μ + λ'))² ≥ (λ/λ')² for μ ≥ 0. □

**Theorem 7 (comparison at given ridges) [first order; rigorous for the risk functional under Lemma 6's conditions].** Let Δ := R(λ∘, σ∘) − R(λ, σ2). Then

  Δ = [B(λ∘) − B(λ)] − σ2²[V(λ) − s²V(λ∘)],

and:
- (a) If λ∘ ≥ λ, the two-stage protocol is better (Δ > 0) **iff** B(λ∘) − B(λ) > σ2²[V(λ) − s²V(λ∘)]. A sufficient condition is B(λ∘) − B(λ) > (1 − s²λ²/λ∘²)·σ2²V(λ). A necessary condition is B(λ∘) − B(λ) > (1 − s²)σ2²V(λ).
- (b) If sλ ≤ λ∘ ≤ λ, then **Δ ≤ −(B(λ) − B(λ∘)) ≤ 0**: one release is better. Smaller ridge and less noise both help, because s²V(λ∘) ≤ s²(λ/λ∘)²V(λ) ≤ V(λ).
- (c) If λ∘ < sλ, one release is better iff B(λ) − B(λ∘) ≥ σ2²[s²V(λ∘) − V(λ)]. It suffices that B(λ) − B(λ∘) ≥ (s²λ²/λ∘² − 1)σ2²V(λ), which is the bias-dominated case.

*Proof.* This is algebra and Lemma 6. □

**Corollary 8 (risk-critical ratio) [first order].** Insert the mean ridges of Proposition 3: λ∘ − λ ≈ σ1D(ρ), with both on and the Ψ = I branch. By the mean-value theorem, B(λ∘) − B(λ) = σ1D(ρ)B'(λ̄). With V(λ∘) = V(λ) + O(Δλ·V'), the condition Δ > 0 becomes

  **D(ρ) > (1 − s²)·ρ²·κ, κ := σ1V(λ)/B'(λ̄).**

So:
- The risk-critical ratio ρ*_R solves D(ρ) = (1 − s²)ρ²κ.
- ρ*_R ≥ ρ_λ, and ρ*_R − ρ_λ = O(κ).
- In the **bias-dominated regime** (κ → 0: signal ‖θ0‖ and the penalty large relative to σ²V, which is where both ridges are large), ρ*_R → ρ_λ ∈ [ρ*(m_W), ρ*(m1)] ⊂ [1.46, ρ*_γ].
- If B'(λ) ≤ 0, which can happen for the *test* risk (H, θ0 from held-out data, where extra shrinkage helps out of sample), Theorem 7 gives "one release better" whatever the ordering, and ρ*_R = ∞.

On the real data the variance term σ²V is at most 2.3% of the first-order test risk, so the regime is bias-dominated and ρ*_R ≈ ρ_λ + 0.02–0.1.

---

## 5. The critical ratio

| quantity | formula | setting I, p = 11, d_A = 5 (joint) | real datasets |
|---|---|---|---|
| below this, one release has the smaller ridge for every G | 1/s | 1.155 | 1.155 / 1.177 |
| isotropic-limit crossing | ρ*(m_W) = (q + m_W)/(s(a + q + m_W) − a) | 1.456 | 1.46–1.57 |
| data-dependent ridge crossing ρ_λ | root of D(ρ) = 0 (Monte Carlo of m) | – | 1.45–1.72 (median 1.55) |
| risk crossing ρ*_R | root of Corollary 8 (grid, first-order risk) | – | 1.48–1.84 (median 1.58); ∞ on 5 datasets |
| threshold crossing; above it, one release has the larger ridge for every G | ρ*_γ = q/(s(a + q) − a) | 1.766 | 1.70–2.17 |

The empirical "tie or win below about 1.5, worse above about 1.8" is the interval [ρ*(m_W), ρ*_γ].

---

## 6. Numerical check (29 datasets, fold 0, ε = 1, setting I; observed = 10 folds × 50 draws, `baselines_real.json`)

Column notes:
- "predicted ratio" is R(λ∘, σ∘)/R(λ, σ2) for the first-order test risk, averaged over 100 Monte Carlo ridge draws.
- "MC ratio fold 0" is a direct 300-draw simulation of both procedures on fold 0.
- The observed verdict is the Nadeau–Bengio paired test on test MSE (SSP1 vs I).
- "(small)" marks a predicted |log ratio| < 0.3%.

| dataset | p | ρ=σ2/σ1 | ρ*_γ | ρ_λ (data) | ρ*_R (data) | E λ two / one (MC) | median λ two / one (obs.) | Pr[λ∘≥λ] | predicted ratio (1st order) | MC ratio fold 0 | observed ratio | observed verdict | predicted winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pol | 27 | 1.21 | 1.85 | 1.57 | 1.58 | 1136 / 1044 | 1138 / 1048 | 0.00 | 0.9793 | 0.9799 | 0.9806 | one release | one |
| servo | 5 | 1.22 | 1.75 | 1.52 | >4.5 | 484 / 450 | 595 / 606 | 0.15 | 0.9892 | 0.9974 | 0.9979 | n.s. | one |
| tamielectric | 4 | 1.22 | 1.70 | – | – | 0 / 0 | 0 / 0 | 1.00 | 1.0000 | 1.0000 | 1.0000 | n.s. | one (ridge off, ~0) |
| autos | 26 | 1.25 | 1.84 | 1.45 | 1.50 | 1292 / 1221 | 1401 / 1385 | 0.00 | 0.9949 | 0.9998 | 0.9973 | n.s. | one |
| concreteslump | 8 | 1.32 | 1.75 | 1.48 | >4.5 | 722 / 696 | 728 / 705 | 0.21 | 0.9975 | 0.9950 | 0.9996 | n.s. | one (small) |
| energy | 9 | 1.36 | 1.78 | 1.54 | 1.56 | 739 / 710 | 748 / 723 | 0.15 | 0.9740 | 0.9863 | 0.9817 | one release | one |
| breastcancer | 34 | 1.37 | 1.86 | 1.45 | >4.5 | 1574 / 1538 | 1522 / 1467 | 0.11 | 0.9998 | 0.9997 | 0.9984 | n.s. | one (small) |
| sml | 27 | 1.48 | 1.85 | 1.50 | 1.50 | 1405 / 1402 | 1400 / 1389 | 0.45 | 0.9976 | 0.9989 | 0.9990 | n.s. | one (small) |
| machine | 8 | 1.49 | 1.75 | 1.46 | 1.48 | 767 / 770 | 767 / 771 | 0.55 | 0.9995 | 1.0012 | 0.9918 | n.s. | one (small) |
| yacht | 7 | 1.63 | 1.76 | 1.52 | 1.55 | 729 / 746 | 670 / 654 | 0.68 | 1.0032 | 1.0055 | 1.0047 | n.s. | two |
| parkinsons | 21 | 1.66 | 1.83 | 1.52 | 1.54 | 1328 / 1366 | 1345 / 1390 | 0.85 | 1.0019 | 1.0028 | 1.0029 | two-stage | two (small) |
| protein | 10 | 1.73 | 1.77 | 1.72 | 1.75 | 812 / 812 | 811 / 810 | 0.47 | 1.0000 | 1.0000 | 1.0000 | n.s. | one (small) |
| airfoil | 6 | 1.77 | 1.73 | 1.65 | 1.69 | 646 / 661 | 662 / 673 | 0.60 | 1.0021 | 1.0028 | 1.0027 | n.s. | two (small) |
| concrete | 9 | 1.77 | 1.78 | 1.59 | 1.63 | 864 / 895 | 876 / 908 | 0.77 | 1.0056 | 1.0040 | 1.0087 | n.s. | two |
| fertility | 10 | 1.78 | 1.77 | 1.48 | 1.52 | 1000 / 1059 | 873 / 878 | 0.96 | 1.0013 | 0.9977 | 1.0005 | n.s. | two (small) |
| wine | 12 | 1.82 | 1.78 | 1.56 | 1.58 | 1018 / 1081 | 1082 / 1167 | 0.94 | 1.0056 | 1.0080 | 1.0091 | two-stage | two |
| autompg | 8 | 1.84 | 1.75 | 1.49 | 1.52 | 882 / 939 | 828 / 863 | 0.92 | 1.0171 | 1.0203 | 1.0041 | n.s. | two |
| bike | 18 | 1.91 | 1.81 | 1.63 | 1.65 | 1302 / 1349 | 1514 / 1604 | 0.94 | 1.0090 | 1.0107 | 1.0173 | two-stage | two |
| pendulum | 10 | 1.97 | 1.77 | 1.50 | 1.57 | 1010 / 1104 | 1235 / 1409 | 0.99 | 1.0020 | 1.0009 | 1.0015 | n.s. | two (small) |
| kin40k | 9 | 2.15 | 1.96 | – | – | 0 / 0 | 0 / 0 | 1.00 | 1.0000 | 1.0000 | 0.9999 | one release | one (ridge off, ~0) |
| pumadyn32nm | 33 | 2.17 | 2.08 | 1.55 | >4.5 | 1738 / 1952 | 1529 / 1682 | 1.00 | 0.9993 | 0.9989 | 0.9994 | one release | one (small) |
| stock | 12 | 2.23 | 1.97 | 1.58 | 1.63 | 1268 / 1396 | 1180 / 1278 | 1.00 | 1.0126 | 1.0131 | 1.0134 | two-stage | two |
| skillcraft | 20 | 2.26 | 2.02 | 1.61 | 1.64 | 1593 / 1748 | 1559 / 1703 | 1.00 | 1.0159 | 1.0183 | 1.0163 | two-stage | two |
| housing | 14 | 2.29 | 1.99 | 1.57 | 1.59 | 1412 / 1574 | 1418 / 1571 | 1.00 | 1.0143 | 1.0103 | 1.0113 | two-stage | two |
| gas | 129 | 2.34 | 2.17 | 1.55 | 1.55 | 4477 / 5027 | 4264 / 4712 | 1.00 | 1.0311 | 1.0337 | 1.0323 | two-stage | two |
| 3droad | 4 | 2.61 | 1.86 | – | – | 0 / 0 | 0 / 0 | 1.00 | 1.0000 | 1.0000 | 1.0000 | n.s. | one (ridge off, ~0) |
| forest | 13 | 2.74 | 2.00 | 1.58 | >4.5 | 1554 / 1797 | 1242 / 1352 | 1.00 | 0.9982 | 0.9998 | 1.0007 | n.s. | one (small) |
| elevators | 19 | 2.79 | 2.03 | 1.64 | 1.65 | 1892 / 2141 | 1850 / 2087 | 1.00 | 1.0071 | 1.0073 | 1.0066 | two-stage | two |
| solar | 11 | 3.95 | 1.98 | 1.60 | 1.84 | 1931 / 2361 | 1720 / 2037 | 1.00 | 1.0025 | 1.0019 | 1.0025 | n.s. | two (small) |

**Agreement.**

Hit rates against the 12 datasets with a significant verdict:

| predictor | hits | misses |
|---|---|---|
| sign of the first-order risk difference (Theorem 7 with the Monte Carlo ridges) | **12/12** | – |
| ρ > ρ*_R(data) | 12/12 | – |
| ρ > ρ_λ(data) | 11/12 | pumadyn32nm: ρ = 2.17, the test risk is decreasing in λ, so a larger ridge helps |
| universal ρ > ρ*_γ(p) | 9/12 | parkinsons (1.66, which lies between ρ_λ and ρ*_γ), kin40k (ridge off, Theorem 5), pumadyn32nm |
| fixed cut ρ > 1.55 | 10/12 | kin40k, pumadyn32nm |

- **Ranking.** Spearman(predicted ratio, observed ratio) = **0.94**; Pearson on log ratios = 0.92. For comparison, Spearman(ρ, observed) = 0.64.
- **Non-significant datasets.** The median predicted |log ratio| is 0.21%. The largest is autompg, predicted 1.7% against an observed 0.4% that is n.s.
- **Observed medians of λ.** The medians are reproduced (housing 1412/1574 against 1418/1571; gas 4477/5027 against 4264/4712). The excess of λ∘ over λ splits into the threshold part σ1[ρ(s(a + q) − a) − q] and the eigenvalue part σ∘m∘ − σ1m1. For housing these are +31 and +128, so **most of the gap comes from the noisier eigenvalue estimate, not the threshold**. This is why the critical ratio is about 1.55 rather than ρ*_γ ≈ 1.8–2.

**Synthetic population (`synthetic.json`).** ρ = 0.644 < 1/s = 1.155 in every cell.
- Proposition 3(i) gives E λ∘ < E λ for every G, and Proposition 4 gives Pr[λ∘ > λ] ≤ 0.015. Observed: the median λ∘ is below λ in all 35 cells, with λ∘/λ ≈ 0.69 at n = 1000 and smaller at larger n.
- Ridge-off cells: Theorem 5 predicts one release is better.
- Ridge-on cells: one release is better if bias-dominated (Theorem 7(c)), or by Theorem 7(b) where λ∘ ≥ sλ.
- Observed: one release is better in 70/70 (35 cells × {prediction, coefficient}). The prediction matches, but Theorem 7's bias-domination condition was **not** checked numerically on the synthetic population, because the population θ0 and test design were not loaded.

---

## 7. What is not proved

1. **The O-branch (Ψ = Π_O).** Not covered. Every ridge-on real cell and the synthetic cells used Ψ = I (Ψ_O frequency 0). Lemma 2 extends to λ_min(Ĝ + λΠ_O), but the closed form of λ_O does not.
2. **Values of m1 and m∘.** Lemma 2 brackets them rigorously in [0, m_W]. The point values in the table are Monte Carlo (300 draws), so ρ_λ(data) and ρ*_R(data) are [numerical]. Only 1/s, ρ*(m_W) (up to the Monte Carlo of m_W) and ρ*_γ are closed form.
3. **The risk statements are first order.**
   - B and V come from the linearization θ̃ − θ_λ ≈ P(f − Eθ_λ).
   - For SSP1 the selection cross term E[(θ_λ∘ − θ0)ᵀHξ(λ∘)], caused by λ∘ depending on E, is not bounded. Theorem B of the earlier note bounds a related sup only for coverage.
   - The S9 mechanism bias at a noise-dependent λ is not included.
   - Agreement with the direct Monte Carlo (within 0.5% in ratio) is the only evidence that these omissions are small.
4. **Lemma 6** needs Ψ = I, H a function of G, and K frozen. The held-out test risk satisfies none of these; there B'(λ) can be negative (pumadyn32nm, forest, servo, concreteslump, breastcancer: ρ*_R = ∞). No dominance theorem covers an arbitrary H.
5. **Expectations, not distributions.** Proposition 3 compares means, and Proposition 4 turns the comparison into a probability only through a loose Lipschitz bound. There is no exact stochastic dominance λ∘ ≥_st λ: λ_min(G + σW) is not pathwise monotone in σ.
6. **No full MSE dominance theorem.** Theorem 7 is an identity plus sufficient conditions. Which side wins in the ridge-on regime depends on B'(λ) and V(λ), so on θ0 and H. The critical ratio is a function of the data, bracketed by [ρ*(m_W), ρ*_γ] only for the *ridge* ordering. For the *risk*, ρ*_R ≥ ρ_λ, with no upper bound unless B' > 0.
7. **Scope of the check.** One fold and one ε (= 1). σ1 = 25.63 is the same across datasets, so ρ varies only through σ2.
