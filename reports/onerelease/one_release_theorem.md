# A coverage theorem for one-release SSP (SSP1), and a comparison with Theorem S5

Scratch note, 2026-12-14. Nothing in the papers was edited and nothing was committed. Scripts are in this directory:
`referee.py` (step 1), `core.py`, `laws.py` (Monte Carlo laws of $\lambda_{\max}(\mathbf E)/\sigma$ and $\|\mathbf E\|_{\rm op}/\sigma$, $10^6$ draws, $p=11$, $d_A=5$), `tables.py`, `thmB.py`, `thresh.py` (bound values), `mc.py`, `rice.py`, `rice_check.py` (Monte Carlo sanity checks).

Status labels are those of the appendix: **[rigorous]**; **[S5 lemma: …]** (rigorous because it reuses a proved statement of Appendix E, named); **[first order]**; **[asymptotic]**; **[numerical]** (Monte Carlo); **[open]**.

---

## (a) Setup and notation

The notation follows Appendix E. $\mathbf G=\mathbf X^\top\mathbf X$ and $\mathbf c=\mathbf X^\top\mathbf y$ are fixed (all statements are conditional on the data). The $\mathcal R$ block $\mathbf A$ ($d_A\times d_A$) is exact. A *masked symmetric noise matrix of scale $\sigma$* has independent $\mathcal N(0,\sigma^2)$ entries outside $\mathbf A$, the $\mathcal O$ diagonal included, and is zero on $\mathbf A$. $\mathbf K(\boldsymbol\theta)=\sigma^{-2}\mathrm{Cov}(\mathbf E\boldsymbol\theta)$, $0\preceq\mathbf K(\boldsymbol\theta)$, $\|\mathbf K(\boldsymbol\theta)\|\le2\|\boldsymbol\theta\|^2$. $F_{d_A,d_O}$ is the law of $\lambda_{\max}(\mathbf E)/\sigma$ (Prop. S7(a)), and $q=7.415$ is setting I's exact radius unit ($\alpha_L=0.0025$, $p=11$, $d_A=5$).

**Two-release procedure (v3.1, setting I).** Stage 1 releases $\hat{\mathbf G}_1=\mathbf G+\mathbf E_1$ (scale $\sigma_1$). The rule $\Lambda$ (Sec. 6.1, Lemma S3) gives $(\lambda,\Psi)$ with $r_1=q\sigma_1$, $g^\star=2\vartheta^\star\sigma_2\sqrt p$ and $\gamma=g^\star+r_1$. Stage 2 releases $\hat{\mathbf G}_2=\mathbf G+\mathbf E_2$ and $\hat{\mathbf c}_2=\mathbf c+\mathbf f_2$ (scale $\sigma_2$), applies the gate and computes $\tilde{\boldsymbol\theta}=(\hat{\mathbf G}_2+\lambda\Psi)^{-1}\hat{\mathbf c}_2$. The interval is $\tilde\theta_j\pm z\sqrt{(\mathbf V_{\rm mech})_{jj}}$ with $z=z_{1-\alpha_{\rm CI}/2}$, $\alpha_{\rm CI}=0.045$, $z=2.00465$. The target is $\boldsymbol\theta_\lambda=(\mathbf G+\lambda\Psi)^{-1}\mathbf c$, and $\vartheta_0=\lambda_{\min}(\mathbf G+\lambda\Psi)/(2\sigma_2\sqrt p)$.

**One-release procedure SSP1.** This is the exact definition, from `experiments/v2_stats/common2.py: ssp1_sigmas, ssp1_estimate`, `v31_settings/scommon.py: stage1_vec`, `v31_eval/common.py: stage2_solve` and `implementation/vfr/solve.py: stage2_infer`.
- **Noise.** One release $\hat{\mathbf G}=\mathbf G+\mathbf E$, $\hat{\mathbf c}=\mathbf c+\mathbf f$, with $\mathbf E$ masked of scale $\sigma_\circ$ and $\mathbf f\sim\mathcal N(0,\sigma_\circ^2\mathbf I)$, independent. Here $\sigma_\circ=\sigma_2\sqrt{1-f_1}$, which is $0.866\,\sigma_2$ at $f_1=0.25$ (joint $y^\top y$ mode; in separate mode $\sigma_2\sqrt{(1-f_1-f_y)/(1-f_y)}$; nothing below depends on which).
- **Rule.** $(\hat\lambda,\hat\Psi)=\Lambda(\mathbf A,\hat{\mathbf B},\hat{\mathbf C})$, the same rule with $\sigma_1=\sigma_2=\sigma_\circ$. So $r=q\sigma_\circ$, $g^\star_\circ=2\vartheta^\star\sigma_\circ\sqrt p$ and $\gamma_\circ=g^\star_\circ+q\sigma_\circ$, which is $23.998\,\sigma_\circ$ at $\vartheta^\star=2.5$.
- **Gate, estimate, interval.** The gate is $\hat\vartheta=\lambda_{\min}(\hat{\mathbf G}+\hat\lambda\hat\Psi)/(2\sigma_\circ\sqrt p)\ge1$. The estimate is $\tilde{\boldsymbol\theta}=\tilde{\mathbf P}\hat{\mathbf c}$ with $\tilde{\mathbf P}=(\hat{\mathbf G}+\hat\lambda\hat\Psi)^{-1}$. The Wald interval is $\tilde\theta_j\pm z\sqrt{(\mathbf V_{\rm mech})_{jj}}$, with the bootstrap at s.d. $\sigma_\circ$ around the same release and $\hat\lambda$ treated as fixed.
- **Targets.** (T0) $\boldsymbol\theta_0=\mathbf G^{-1}\mathbf c$, the non-private least-squares coefficient. (T$\lambda$) $\boldsymbol\theta_{\hat\lambda}=(\mathbf G+\hat\lambda\hat\Psi)^{-1}\mathbf c$, a ridge target that depends on the release noise.

Write $\mathbf G_M=\mathbf G+M$ and $\mathbf P_M=\mathbf G_M^{-1}$ for a penalty matrix $M=\lambda\Psi$. Then $\boldsymbol\theta_M=\mathbf P_M\mathbf c$, $\boldsymbol\xi(M)=\mathbf P_M(\mathbf f-\mathbf E\boldsymbol\theta_M)$, $s_j(M)^2=\sigma_\circ^2(\mathbf P_M(\mathbf I+\mathbf K(\boldsymbol\theta_M))\mathbf P_M)_{jj}$ and $\vartheta_G^\circ=\lambda_{\min}(\mathbf G)/(2\sigma_\circ\sqrt p)$. The same data in two-release units give $\vartheta_G=\lambda_{\min}(\mathbf G)/(2\sigma_2\sqrt p)=\sqrt{1-f_1}\,\vartheta^\circ_G$.

### Lemma 0 (structure of SSP1) [rigorous]
(a) $\hat\lambda=0$ if and only if $\lambda_{\min}(\hat{\mathbf G})\ge\gamma_\circ$, almost surely.

(b) $\lambda_{\min}(\hat{\mathbf G}+\hat\lambda\hat\Psi)\ge\gamma_\circ$ always. Hence $\hat\vartheta\ge\vartheta^\star+q/(2\sqrt p)>1$, and **the SSP1 gate never refuses**.

(c) $(\hat\lambda,\hat\Psi)$ is a function of $(\mathbf G,\mathbf E)$ only. It does not depend on $\mathbf f$ or $\mathbf c$.

(d) On $\Omega_E(e)=\{\|\mathbf E\|_{\rm op}\le\sigma_\circ e\}$, $\lambda_{\min}(\mathbf G+\hat\lambda\hat\Psi)\ge\gamma_\circ-\sigma_\circ e$. On $\Omega_L=\{\lambda_{\max}(\mathbf E)\le q\sigma_\circ\}$, it is $\ge g^\star_\circ$.

*Proof.*
(a) The $\Psi=\mathbf I$ branch gives $\lambda_I=0$ iff $\lambda_{\min}(\hat{\mathbf G})\ge\gamma_\circ$. In that case $\lambda_O=0$, because $\lambda_{\min}(\mathbf A)\ge\lambda_{\min}(\hat{\mathbf G})$ by interlacing, and $\lambda_O=0\le\kappa_\Psi\cdot0$. Conversely, $\lambda_O=0$ iff $\lambda_{\min}(\hat{\mathbf G})\ge\gamma_\circ$ (S3(c)). This is also the statement of S8.

(b) If $\hat\Psi=\mathbf I$, then $\lambda_{\min}(\hat{\mathbf G}+\lambda_I\mathbf I)=\max(\lambda_{\min}\hat{\mathbf G},\gamma_\circ)$. If $\hat\Psi=\Pi_O$, then $\lambda_O<\infty$ is the smallest $\lambda$ with $\lambda_{\min}(\hat{\mathbf G}+\lambda\Pi_O)\ge\gamma_\circ$, and that set is closed. The rule never returns $\lambda_O=\infty$, since $\lambda_I<\infty$.

(c) This is read off the code: `stage1_vec` sees only $\hat{\mathbf G}$.

(d) Weyl gives $\lambda_{\min}(\mathbf G_{\hat M})\ge\lambda_{\min}(\hat{\mathbf G}_{\hat M})-\lambda_{\max}(\mathbf E)$, and (b) bounds the first term. $\square$

Point (b) is in the Monte Carlo: SSP1 had 0 refusals in every cell. The SSP1 gate is therefore vacuous. Point (d) is the one-release analogue of S3(b), with the same $\alpha_L$, because $r=q\sigma_\circ$ is calibrated to the release's own scale.

---

## (b) Theorems and proofs

### Theorem A: SSP1 when the ridge is off (target $\boldsymbol\theta_0$, and $\boldsymbol\theta_{\hat\lambda}$)

Let $\mathrm{CI}_j=\tilde\theta_j\pm z\,s_j(\hat\lambda\hat\Psi)$ be the oracle interval, as in S5(iii). Let $B_{S5}(\vartheta;\omega)$ be the right side of S5(a)(iii) minimized over $\eta\in[1/\vartheta,1)$ and $\varpi\in(0,z)$, and let $\omega_j^0=(\mathbf G^{-1})_{jj}\,\sigma_\circ^2\,\mathrm{tr}((\mathbf I+\mathbf K(\boldsymbol\theta_0))\mathbf G^{-1})/s_j(0)^2$. Conditionally on the data,
$$
\Pr[\theta_{0,j}\notin \mathrm{CI}_j]\ \le\ B_{S5}(\vartheta_G^\circ;\omega^0_j)+\pi_{\rm on},\qquad \pi_{\rm on}:=\Pr[\hat\lambda\neq0].
$$
The same bound holds for $\Pr[\theta_{\hat\lambda,j}\notin\mathrm{CI}_j]$. Moreover:
$$
\pi_{\rm on}\le 1-F_{d_A,d_O}\big(2\sqrt p(\vartheta^\circ_G-\vartheta^\star)-q\big)\ \le\ \exp\!\Big(-\tfrac14\big(2\sqrt p(\vartheta^\circ_G-\vartheta^\star-1)-q\big)_+^2\Big)\ \ (\text{the last when the bracket}\ge0),
$$
and $\pi_{\rm on}\le2F_{\boldsymbol\mu,\sigma_\circ}(\gamma_\circ)$ (S8b, using the spectrum $\boldsymbol\mu$ of $\mathbf G$).

*Proof.*
1. **Union bound** [rigorous]. Let $I^0_j$ be the interval the procedure would report with $\lambda$ forced to $0$ on the same release. On $\{\hat\lambda=0\}$, $\mathrm{CI}_j=I^0_j$ and $\boldsymbol\theta_{\hat\lambda}=\boldsymbol\theta_0$. Hence $\{\text{miss}\}\subseteq\{\theta_{0,j}\notin I^0_j\}\cup\{\hat\lambda\ne0\}$. No independence between the event $\{\hat\lambda=0\}$ and the estimate is needed.
2. **$\Pr[\theta_{0,j}\notin I^0_j]\le B_{S5}(\vartheta^\circ_G;\omega^0_j)$** [S5 lemma: S5(a)(i)–(iii) with $\lambda\equiv0$ and $\sigma_2\to\sigma_\circ$].
   - S5 conditions on $\mathcal F_1$ only to make $(\lambda,\Psi)$ fixed and independent of the stage-2 noise. Here $\lambda\equiv0$ is deterministic, so (i) holds verbatim: $\boldsymbol\xi=\mathbf G^{-1}(\mathbf f-\mathbf E\boldsymbol\theta_0)\sim\mathcal N(0,\mathbf V_0)$ exactly.
   - (ii) is a deterministic inequality.
   - (iii) uses Lemma S2(a),(b) for $\|\mathbf E\|$ at scale $\sigma_\circ$, which holds for any masked scale, and Markov.
   - Nothing about the release being "stage 2" is used.
3. **$\pi_{\rm on}$** [rigorous].
   - By Lemma 0(a), $\pi_{\rm on}=\Pr[\lambda_{\min}(\mathbf G+\mathbf E)<\gamma_\circ]$. Weyl gives $\lambda_{\min}(\mathbf G+\mathbf E)\ge\lambda_{\min}(\mathbf G)-\lambda_{\max}(-\mathbf E)$, and $-\mathbf E\overset d=\mathbf E$ (S2(a)). So $\pi_{\rm on}\le1-F_{d_A,d_O}((\lambda_{\min}(\mathbf G)-\gamma_\circ)/\sigma_\circ)$, with $(\lambda_{\min}(\mathbf G)-\gamma_\circ)/\sigma_\circ=2\sqrt p(\vartheta^\circ_G-\vartheta^\star)-q$.
   - The closed form follows from S2(a),(b): $\Pr[\lambda_{\max}(\mathbf E)\ge2\sigma\sqrt p+t]\le e^{-t^2/4\sigma^2}$.
   - The spectral form is S8b(c), with $\sigma_1\to\sigma_\circ$ and $g_1^\star\to\gamma_\circ$.
   - The value of $F$ is **[numerical]**: Monte Carlo, $10^6$ draws. Prop. S7's order-statistic construction makes it an exact-level upper bound if needed. $\square$

**Reported interval** **[first order]**. On $\{\hat\lambda=0\}$, the bootstrap $\mathbf V_{\rm mech}$ is exactly the two-stage bootstrap at $\lambda=0$ with $\sigma_\circ$. So S5(a)(iv) and S6 carry over word for word: $(\mathbf V_{\rm mech})_{jj}=s_j^2(1+O_p(1/\vartheta^\circ_G)+O(\vartheta_G^{\circ\,-2})+O_p(B^{-1/2}))$.

**Corollary A' [asymptotic].** As $\vartheta^\circ_G\to\infty$ and $B\to\infty$ with $p$, $\|\boldsymbol\theta_0\|$ and $\mathrm{tr}(\mathbf G^{-1})/(\mathbf G^{-1})_{jj}$ bounded, $\Pr[\theta_{0,j}\notin\mathrm{CI}_j]\le\alpha_{\rm CI}+\epsilon_j$ with $\epsilon_j\to0$. The proof is as in S5(v), with $\pi_{\rm on}=\exp(-\Omega(p\,\vartheta_G^{\circ2}))$. There is **no $\alpha_L$ term**. The **regime** is "the ridge is switched off by the data": $\lambda_{\min}(\mathbf G)\gg\sigma_\circ\sqrt p$, i.e. $n\gg n_{\rm off}$. It is not "$\vartheta^\star$ large".

**Where SSP1 switches off.**
- SSP1's own threshold is $n^\circ_{\rm off}=\gamma_\circ/\ell=\sigma_\circ(2\vartheta^\star\sqrt p+q)/\ell$. Against the two-release $n_{\rm off}=(2\vartheta^\star\sigma_2\sqrt p+q\sigma_1)/\ell$, the ratio is $0.866\cdot23.998/(16.583+7.415\cdot1.551)=0.74$ under setting I (synthetic population, every $\varepsilon$, since $\sigma_1/\sigma_2=892/575$ is fixed). That is $n^\circ_{\rm off}\approx20.0$k against $27.0$k at $\varepsilon=1$.
- Theorem A gives $\pi_{\rm on}\le\alpha_L=0.0025$ once $\lambda_{\min}(\mathbf G)\ge\gamma_\circ+7.40\sigma_\circ$ (Weyl bracket; tight for $\mathbf G\propto\mathbf I$). That is $\vartheta^\circ_G\ge4.74$, i.e. $n\gtrsim0.97\,n_{\rm off}$ for $\mathbf G\approx n\ell\mathbf I$. S8b's spectral bound is sharper.

### Theorem B: SSP1 in any regime, including ridge on (target $\boldsymbol\theta_{\hat\lambda}$)

The obstacle is that $\boldsymbol\xi(\hat M)$ is not $\mathcal N(0,\mathbf V_0(\hat M))$, because $\hat M=\hat\lambda\hat\Psi$ is a function of $\mathbf E$ (Lemma 0(c)). The remedy is to bound uniformly over all $M$ the rule can return.

**Set-up.**
- Fix $e>0$ and let $\alpha_R(e)=\Pr[\|\mathbf E\|_{\rm op}>\sigma_\circ e]$. By S2(c), $\alpha_R(e)\le2e^{-(e-2\sqrt p)^2/4}$; the exact law is [numerical]. At $p=11$, $e(0.0025)=7.619$.
- Let $\mathcal M(e)$ be the set of $M=\lambda\Psi$ the rule can return when $\|\mathbf E\|\le\sigma_\circ e$. It is contained in two curves:
  - **I-branch.** $\lambda\in[\lambda_I^-,\lambda_I^+]$, with $\lambda_I^\pm=(\gamma_\circ\pm\sigma_\circ e-\lambda_{\min}\mathbf G)_+$.
  - **O-branch.** $\lambda\in[\lambda_O^-,\min(\lambda_O^+,\kappa_\Psi\lambda_I^+)]$, where $\lambda_O^\pm$ is the smallest $\lambda\ge0$ with $\lambda_{\min}(\mathbf G+\lambda\Pi_O)\ge\gamma_\circ\pm\sigma_\circ e$ ($+\infty$ if $\lambda_{\min}(\mathbf A)\le\gamma_\circ\pm\sigma_\circ e$; recall $\mathbf A$ is exact).
  - The proof that the selected point lies in these curves uses Weyl and the monotonicity of $\lambda\mapsto\lambda_{\min}(\hat{\mathbf G}+\lambda\Psi)$ [rigorous].
- Let $\Gamma$ be a piecewise-$C^1$ path of penalty matrices covering $\mathcal M(e)$, with $k$ starting points:
  - $k=1$ if only one branch is possible on $\Omega_E(e)$ (e.g. $\lambda_{\min}(\mathbf A)\le\gamma_\circ-\sigma_\circ e$, or $\kappa_\Psi=0$);
  - $k=1$ also if both curves start at $\lambda=0$, where they meet; this is the transition regime $\lambda_{\min}\mathbf G\ge\gamma_\circ-\sigma_\circ e$;
  - otherwise $k=2$, or $k=1$ with a connecting segment $M(t)=(1-t)\lambda_O^-\Pi_O+t\lambda_I^-\mathbf I$.
- Write $\mathbf h_j(M)$ for the coefficient vector of $\xi_j(M)/\sigma_\circ$ in the standard Gaussian coordinates of $(\mathbf f,\mathbf E)$, so that $\xi_j(M)=\sigma_\circ\mathbf h_j(M)^\top\boldsymbol\zeta$ and $s_j(M)=\sigma_\circ\|\mathbf h_j(M)\|$. Let $L_j=\int_\Gamma\|\tfrac{d}{dt}(\mathbf h_j/\|\mathbf h_j\|)\|\,dt$ be the arc length of the normalized curve on the sphere.
- Let $\kappa_j=\sup_{M\in\mathcal M(e)}\|\mathbf P_M\|/(\mathbf P_M)_{jj}$ ($\le$ the condition number), $\Theta=\sup_{M\in\mathcal M(e)}\|\boldsymbol\theta_M\|$, and $\eta_e=e/(\gamma_\circ/\sigma_\circ-e)<1$.

**Statement.** For every $\varpi\in(0,z)$,
$$
\Pr\big[|\tilde\theta_j-\theta_{\hat\lambda,j}|>z\,s_j(\hat M)\big]\le k\big(\alpha_{\rm CI}+2\varpi\phi(z-\varpi)\big)+\frac{2\phi(z-\varpi)}{\sqrt{2\pi}}L_j+\alpha_R(e)+\Big(\frac{\eta_e}{1-\eta_e}\Big)^2\frac{\kappa_j(\sqrt p+\Theta e)^2}{\varpi^2}.
$$

**Explicit bound on $L_j$.**
- **I-branch** [rigorous]: $L_j^{(I)}\le(1+2\sqrt2\,\Theta)\ln\frac{\gamma_\circ+\sigma_\circ e}{\max(\lambda_{\min}\mathbf G,\ \gamma_\circ-\sigma_\circ e)}\le(1+2\sqrt2\,\Theta)\ln\frac{\gamma_\circ/\sigma_\circ+e}{\gamma_\circ/\sigma_\circ-e}$. This is $0.658(1+2.83\Theta)$ at $\vartheta^\star=2.5$, and $O((1+\Theta)e/(\vartheta^\star\sqrt p))$ in general.
- **O-branch:** $L_j^{(O)}\le(1+2\sqrt2\,\Theta)\,2e/(\pi_0(\gamma_\circ/\sigma_\circ-e))$. Here $\pi_0=\|\Pi_O\mathbf v\|^2$ is the slope of the concave map $\lambda\mapsto\lambda_{\min}(\mathbf G+\lambda\Pi_O)$ at the top of the range, so $\lambda_O^+-\lambda_O^-\le2\sigma_\circ e/\pi_0$.

*Proof.*
1. **Localization** [rigorous]. On $\Omega_E(e)$, $\hat M\in\mathcal M(e)\subseteq\Gamma$. Pay $\alpha_R(e)$ for $\Omega_E^c$.
2. **Decomposition** [S5 lemma: S5(a)(i), algebraic part, (ii)]. For any $M$ with $\mathbf G_M+\mathbf E$ invertible, $(\mathbf G_M+\mathbf E)(\tilde{\boldsymbol\theta}-\boldsymbol\theta_M)=\mathbf f-\mathbf E\boldsymbol\theta_M$. Hence $\tilde{\boldsymbol\theta}-\boldsymbol\theta_M=\boldsymbol\xi(M)+\mathbf R(M)$ with $|R_j|\le\frac{q_M}{1-q_M}\sqrt{(\mathbf P_M)_{jj}}\,\|\mathbf G_M^{-1/2}(\mathbf f-\mathbf E\boldsymbol\theta_M)\|$. This is deterministic, so it holds at the random $\hat M$.
3. **Remainder** [rigorous].
   - On $\Omega_E(e)$, Lemma 0(d) gives $q_{\hat M}\le\|\mathbf E\|/\lambda_{\min}(\mathbf G_{\hat M})\le\eta_e$.
   - Use $s_j\ge\sigma_\circ(\mathbf P_M)_{jj}$ (as in S5(iii)), $\|\mathbf G_M^{-1/2}\mathbf v\|\le\|\mathbf P_M\|^{1/2}\|\mathbf v\|$ and $\|\mathbf E\boldsymbol\theta\|\le\sigma_\circ e\Theta$. Then $|R_j|/s_j\le\frac{\eta_e}{1-\eta_e}\sqrt{\kappa_j}(\|\mathbf f\|/\sigma_\circ+\Theta e)$, a bound that is uniform in $M\in\mathcal M(e)$.
   - $\mathbf f$ is independent of $\mathbf E$. Markov with $\mathbb E(\|\mathbf f\|/\sigma_\circ+\Theta e)^2\le(\sqrt p+\Theta e)^2$ then gives the last term.
4. **Leading term** [rigorous; standard Gaussian-process result]. $X(M)=\mathbf h_j(M)^\top\boldsymbol\zeta/\|\mathbf h_j(M)\|$ is a unit-variance Gaussian process with $C^\infty$ paths along each piece of $\Gamma$. On $\Omega_E$, $|\xi_j(\hat M)|/s_j(\hat M)\le\sup_\Gamma|X|$. The Rice upper bound (e.g. Azaïs and Wschebor, *Level Sets and Extrema of Random Processes and Fields*, 2009, Ch. 3–4) gives:
   - $\Pr[\sup_\Gamma|X|>u]\le k\cdot2Q(u)+\mathbb E[U_u]+\mathbb E[D_{-u}]$;
   - by Rice's formula, $\mathbb E U_u=\int\mathbb E[X'(t)^+\mid X(t)=u]\,\phi(u)\,dt$; unit variance makes $X'(t)$ independent of $X(t)$, so $\mathbb E[X'(t)^+]=\mathrm{sd}X'(t)/\sqrt{2\pi}$ with $\mathrm{sd}X'(t)=\|\tfrac d{dt}\hat{\mathbf h}_j\|$, giving $\mathbb E U_u=\mathbb E D_{-u}=\phi(u)L_j/\sqrt{2\pi}$.
   
   Take $u=z-\varpi$ and $2Q(z-\varpi)\le\alpha+2\varpi\phi(z-\varpi)$ (as in S5(iii)).
5. **Bound on $L_j$** [rigorous].
   - $\frac{d}{d\lambda}\mathbf P_M=-\mathbf P_M\Psi\mathbf P_M$ and $\frac{d}{d\lambda}\boldsymbol\theta_M=-\mathbf P_M\Psi\boldsymbol\theta_M$. $\mathbf h_j=(\mathbf a,\mathbf w(\mathbf a,\boldsymbol\theta_M))$ with $\mathbf a=\mathbf P_M\mathbf e_j$, and $\|\mathbf w(\mathbf a,\mathbf b)\|^2=\mathbf a^\top\mathbf K(\mathbf b)\mathbf a\le2\|\mathbf a\|^2\|\mathbf b\|^2$.
   - So $\|\mathbf h_j'\|\le\|\mathbf P_M\|\,\|\mathbf a\|(1+2\sqrt2\|\boldsymbol\theta_M\|)$ while $\|\mathbf h_j\|\ge\|\mathbf a\|$, and $\|\hat{\mathbf h}'\|\le\|\mathbf h'\|/\|\mathbf h\|$.
   - On the I-branch, $\|\mathbf P_M\|=1/(\lambda_{\min}\mathbf G+\lambda)$; integrate. On the O-branch, $\|\mathbf P_M\|\le1/(\gamma_\circ-\sigma_\circ e)$ over $[\lambda_O^-,\infty)$, and the length follows from concavity.
6. Combine the miss event as $\{|\xi_j|>(z-\varpi)s_j\}\cup\{|R_j|>\varpi s_j\}$. $\square$

**Reported interval** **[first order]**. The bootstrap at $\hat M$ treats $\hat M$ as fixed, so it estimates $s_j(\hat M)$, the oracle scale used above. S6's first-order statement is pointwise in $M$, with error controlled by $\|\mathbf E\|/\lambda_{\min}(\mathbf G_M)\le\eta_e$ on $\Omega_E$. Transferring it to the random $\hat M$ is first order, exactly as S5(iv).

**Corollary B' [asymptotic].** Let $\vartheta^\star\to\infty$ and $B\to\infty$, with $e=e(\vartheta^\star)\to\infty$ and $e/\vartheta^\star\to0$ (e.g. $e=2\sqrt p+2\sqrt{\ln\vartheta^\star}$). Hold $p$, $\kappa_j$ and $\Theta$ bounded, assume $k=1$ (branch determined, or the branches meet at $0$), and on the O-branch assume $\pi_0$ is bounded below. Then $\Pr[\theta_{\hat\lambda,j}\notin\mathrm{CI}_j]\le\alpha_{\rm CI}+\epsilon'_j$ with $\epsilon'_j\to0$.
- The selection term is $O((1+\Theta)\sqrt{\ln\vartheta^\star}/\vartheta^\star)$.
- The remainder term, optimized over $\varpi$, is $O((\kappa_j(\sqrt p+\Theta e)^2\eta_e^2)^{1/3})=O(\vartheta^{\star-2/3})$ up to logs. This is the same order as S5's $(\omega_j/\vartheta_0^2)^{1/3}$.
- There is again no $\alpha_L$ term, because $\Omega_E$ replaces $\Omega_L$.

For fixed data and $\vartheta^\star\to\infty$, $\gamma_\circ$ eventually exceeds $\lambda_{\min}(\mathbf A)$. Then $\lambda_O=\infty$ and $\Psi=\mathbf I$ deterministically, so $k=1$ holds automatically.

**What is not proved** [open].
- $k=2$ with no short connector: both branches possible and not meeting at $0$. The connector's length is $O(1)$, not $o(1)$, and the two-start version doubles $\alpha_{\rm CI}$.
- Conditional coverage given $\hat\lambda$, or given $\{\hat\lambda>0\}$. In the Monte Carlo, conditional miss given ridge-on is $0.053$ against $0.043$ given ridge-off in the transition cell, against $0.045$ nominal.
- S9's mechanism-bias expansion at a noise-dependent $\hat\lambda$. The selection adds a bias term heuristically of the same order $O(1/\vartheta)$ relative to $s_j$ [heuristic].
- The bias-aware interval for $\boldsymbol\beta$ (S5(b)) for SSP1 in the ridge-on regime. Its bias bound $|b_j|\le\hat\lambda\|\Psi\mathbf P\mathbf e_j\|\hat B_\beta$ holds for any $\hat\lambda$, and $S_j$ is independent of $\mathbf E$ given $\mathbf X$. But the sup argument would have to cover $S_j(M)+\xi_j(M)$ jointly, with Berry–Esseen uniform in $M$. Not done.
- In the ridge-off regime, the S5(b) interval with $\lambda=0$ and $\bar b_j=0$ carries over by the Theorem A union bound [S5 lemma: S5(b)(iv)–(vi) at $\lambda=0$], adding $\pi_{\rm on}$.

---

## (c) The referee's numbers (M3) are correct

I minimized S5(a)(iii) exactly as stated: $\alpha+2\varpi\phi(z-\varpi)+2e^{-p(\eta\vartheta_0-1)^2}+(\eta/(1-\eta))^2\omega_j/\varpi^2$, with $\alpha=\alpha_{\rm CI}=0.045$, $z=z_{0.9775}=2.00465$, $p=11$, $\omega_j=1$, $\eta\in[1/\vartheta_0,1)$ and $\varpi\in(0,z)$. I used a grid and then Nelder–Mead (`referee.py`).

| $\vartheta_0$ | min of (iii) (total, incl. $\alpha$) | argmin $(\eta,\varpi)$ | referee |
|---|---|---|---|
| 2.5 | **2.1439** | (0.565, 1.401) | 2.14 ✓ |
| 5 | **0.7361** | (0.317, 0.821) | 0.74 ✓ |
| 10 | **0.3445** | (0.168, 0.547) | 0.34 ✓ |
| 20 | **0.1937** | (0.087, 0.376) | 0.19 ✓ |
| 50 / 100 | 0.111 / 0.083 | | |

Parameter choices and remarks:
- The values are the **total** bound, $\alpha$ included; the excess over $\alpha$ is 2.099, 0.691, 0.300 and 0.149. $\alpha_{\rm CI}=\alpha-\alpha_L-\alpha_U=0.05-0.0025-0.0025$ as in the code.
- **$\omega_j=1$ really is the most favourable value.** $\omega_j\ge1$ always, since $(\mathbf P(\mathbf I+\mathbf K)\mathbf P)_{jj}\le\|\mathbf P^{1/2}(\mathbf I+\mathbf K)\mathbf P^{1/2}\|\,P_{jj}\le\mathrm{tr}((\mathbf I+\mathbf K)\mathbf P)P_{jj}$. For $p\ge2$ the value is not attained.
- At $\mathbf P\propto\mathbf I$, $\boldsymbol\theta=0$ one gets $\omega_j=p=11$, and the minima are 4.86, 2.12, 0.958 and 0.482.
- Even with $\omega_j=1$, (iii) is non-vacuous ($<1$) only from $\vartheta_0\approx3.99$. It is $\le0.10$ from $62.5$ and $\le0.055$ from $612$. With $\omega_j=11$ the thresholds are 9.6, 203 and 2026 (`thresh.py`).
- The appendix's "0.66" is $\sqrt p/(2\vartheta_0)=3.317/5=0.663$ ✓.
- **Conclusion.** S5(a)(iii) is vacuous at the operating point $\vartheta^\star=2.5$, $p=11$, whatever the design. The coverage claim at the operating point rests on (iv)–(v), which are first order or asymptotic, and on simulation.

---

## (d) Comparison table

$\vartheta_0\in\{2.5,5,10,20\}$ is used "as in step 1": each theorem's own noise-to-curvature ratio at its own noise level, with $\omega_j=1$ where S5's constant appears. SSP1's $\pi_{\rm on}$ uses the exact law of $\lambda_{\max}$ [numerical], with the closed form in brackets [rigorous].

| | Two-release (S5) | SSP1, Theorem A (ridge off) | SSP1, Theorem B (any regime) |
|---|---|---|---|
| Target | $\boldsymbol\theta_\lambda$, $\lambda$ independent of the estimate's noise | $\boldsymbol\theta_0=\mathbf G^{-1}\mathbf c$ (also $\boldsymbol\theta_{\hat\lambda}$) | $\boldsymbol\theta_{\hat\lambda}$, noise-dependent |
| Exact finite-sample statement | (iii), conditional on $\mathcal F_1$, any outcome of stage 1 | (iii) at $\lambda=0$ plus $\pi_{\rm on}$, conditional on data | Rice sup bound plus uniform remainder, conditional on data |
| Extra conditions | none | none (the bound is $\ge1$ unless $\vartheta^\circ_G\gtrsim4.7$) | $\mathcal M(e)$ coverable with $k=1$; $L_j$, $\kappa_j$, $\Theta$ enter |
| Conditional on the ridge decision? | yes (given $\mathcal F_1$) | no (marginal) | no (marginal) |
| Asymptotic statement | $\le\alpha_{\rm CI}+\alpha_L+o(1)$ as $\vartheta^\star\to\infty$: **any $n$** | $\le\alpha_{\rm CI}+o(1)$ as $\vartheta_G^\circ\to\infty$: **$n\gg n_{\rm off}$ only** | $\le\alpha_{\rm CI}+o(1)$ as $\vartheta^\star\to\infty$, if $k=1$ |
| Rate of the excess | $(\omega_j/\vartheta_0^2)^{1/3}$ | same at $\vartheta^\circ_G$, plus $e^{-\Omega(p\vartheta_G^{\circ2})}$ | $\vartheta^{\star-2/3}$ (remainder) plus $(1+\Theta)\sqrt{\ln\vartheta^\star}/\vartheta^\star$ (selection) |
| Bound at $\vartheta_0=2.5$ | **2.144** (+$\alpha_L$ = 2.146) | 3.144: vacuous ($\pi_{\rm on}$ bound $=1$) | 1.53 ($\Theta=0,\kappa_j=1$); 1.89 ($\Theta=1$) |
| $\vartheta_0=5$ | **0.736** | 0.736 [closed form 0.937] | 1.24; 1.50 (closed-form $\alpha_R$: 1.31) |
| $\vartheta_0=10$ | **0.345** | 0.345 | 0.62; 1.29 (closed form 1.06) |
| $\vartheta_0=20$ | **0.194** | 0.194 | 0.335; 0.86 (closed form 0.51) |
| Parity reference | S5 at $\omega_j=p$ ($\mathbf P\propto\mathbf I$, $\boldsymbol\theta=0$): 4.86 / 2.12 / 0.958 / 0.482 | | B's constant $\kappa_j(\sqrt p+\Theta e)^2$ equals $p$ in that case |
| Leading selection term at $\vartheta^\star=2.5$ | 0 | 0 | $\le0.028(1+2.83\Theta)$ explicit (I-branch); **0.002–0.020** computed for the MC design |
| Noise s.d. | $\sigma_1=1.551\sigma_2$ (stage 1), $\sigma_2$ (estimate) | $\sigma_\circ=0.866\,\sigma_2$ | same |
| $n_{\rm off}$ (setting I) | $n_{\rm off}$ (27.0k at $\varepsilon=1$) | $0.74\,n_{\rm off}$ ($\approx20.0$k) | same |
| Accuracy (papers) | baseline | slope error $2.16$ against $2.41\times$ least squares at (5k, 8); ties on real data | same |

**Same data, i.e. the same $\lambda_{\min}(\mathbf G)$.** Index by $\vartheta_G=\lambda_{\min}\mathbf G/(2\sigma_2\sqrt p)$.
- Two-release gives $\alpha_L+B_{S5}(\max(\vartheta^\star,\vartheta_G))$, since $\vartheta_0\ge\max(\vartheta^\star,\vartheta_G)$ on $\Omega_L$.
- SSP1 (A) gives $B_{S5}(\vartheta_G/0.866)+\pi_{\rm on}$.
- At $\vartheta_G=1,2.5,3,4,5,10,20$: two-release 2.15, 2.15, 1.56, 0.997, 0.739, 0.347, 0.196; SSP1 (A) vacuous, vacuous, vacuous, 0.838, 0.617, 0.302, 0.175.
- Once the data switch the ridge off, SSP1's bound is **smaller** than the two-release one, because it has less noise and no $\alpha_L$. Where the ridge is on, Theorem A gives nothing and Theorem B is needed.

**Monte Carlo** [numerical] (`mc.py`; fixed Gaussian design, $n=4000$, $p=11$, $d_A=5$, equicorrelated 0.5, $R^2=0.5$, $\|\boldsymbol\theta_0\|=0.68$, cond$(\mathbf G)=12$; $2\times10^4$ releases per cell; setting I rule; oracle $s_j$, slopes averaged; target miss rate 0.045):

| $\vartheta_G$ | 2-rel $P(\lambda>0)$ | 2-rel miss | SSP1 $P(\lambda>0)$ [Weyl bound, S8b bound] | SSP1 miss (oracle / plug-in $\mathbf V_0(\tilde{\mathbf P},\tilde{\boldsymbol\theta})$) | SSP1 miss given on / off |
|---|---|---|---|---|---|
| 1.0 | 1 | 0.047 | 1 | 0.048 / 0.043 | 0.048 / – |
| 2.5 | 1 | 0.047 | 1 | 0.048 / 0.043 | 0.048 / – |
| 3.5 | 1 | 0.047 | 0.506 [1.00, 1.00] | 0.048 / 0.043 | **0.053 / 0.043** |
| 4.0 | 1 | 0.047 | 0.0001 [0.022, 0.0014] | 0.048 / 0.044 | – / 0.048 |
| 5.0 | 0.41 | 0.047 | 0 [0, 0] | 0.047 / 0.044 | – / 0.047 |
| 20 | 0 | 0.045 | 0 | 0.046 / 0.046 | – / 0.046 |

- Every bound on $P(\lambda\ne0)$ holds. The Weyl bound is loose here and S8b is sharper.
- Neither gate refused.
- SSP1's marginal miss rate exceeds the two-release one by about 0.001. This is consistent with Theorem B's leading selection term: $L_j$ computed on this design gives $\le0.020$ at $\vartheta_G=2.5$ and $0.008$ at 3.5.
- `rice_check.py` simulates $\sup_\Gamma|X|$ directly. It exceeds $z$ with probability 0.056–0.060 at $\vartheta_G=2.5$, against the Rice bound 0.063–0.064, so the sup bound is nearly tight for the sup. The selected point is much better behaved (0.048).
- The counterfactual $\lambda=0$ interval for $\boldsymbol\theta_0$ misses 0.54 / 0.13 / 0.06 at $\vartheta^\circ_G=0.58/1.15/2.3$. This is why Theorem A needs $\vartheta^\circ_G$ large.

---

## (e) Verdict on "the second release buys the theorem"

**As stated, the claim does not survive.**

**Ridge off** (data with $\lambda_{\min}\mathbf G\gtrsim\gamma_\circ+7.4\sigma_\circ$, roughly $n\gtrsim n_{\rm off}$):
- SSP1 has a theorem of exactly S5's form, Theorem A. Its proof is a union bound plus S5(a)(i)–(iii) at $\lambda=0$. It needs no independence.
- Its target is more useful ($\boldsymbol\theta_0$, the least-squares coefficient). Its noise is lower. It has no $\alpha_L$ term.
- Its finite-sample bound is never worse than the two-release one for the same data.
- In this regime the second release buys nothing.

**Ridge on:**
- SSP1 still has an asymptotic guarantee of S5(v)'s type, Theorem B / B', at the same $\vartheta^{\star-2/3}$ rate.
- It costs an explicit selection term: $\le0.028(1+2.83\Theta)$ at the operating point for the I-branch, and 0.002–0.02 on a realistic design.
- It also needs a branch condition ($k=1$).
- Finite-sample, both designs are vacuous at $\vartheta^\star=2.5$: S5 at 2.14 (best case), B at $\ge1.5$. Neither has a usable finite-sample theorem there.

**What the two-stage design still has that SSP1 lacks.** All of it is in the ridge-on/transition regime.
1. **Coverage conditional on the ridge decision** $(\lambda,\Psi)$. S5 holds given $\mathcal F_1$. SSP1's guarantee is marginal only, and the Monte Carlo shows conditional miss 0.053 given ridge-on in the transition cell.
2. **No geometric conditions.** S5 holds for every stage-1 outcome. Theorem B needs the set of possible $(\lambda,\Psi)$ to be coverable by one short path ($k=1$). When both branches are live and do not meet at 0, the proved bound doubles $\alpha_{\rm CI}$, or carries an $O(1)$ connector term.
3. **The conditional exactness** that S5(iv), S6 and S9 (mechanism bias), and S5(b) (bias-aware interval for $\boldsymbol\beta$), are built on. For SSP1 in the ridge-on regime those transfers are not proved.
4. **A real gate.** The SSP1 gate is vacuous by construction (Lemma 0(b)).

A fair wording would be: *"The second release buys conditional validity given the ridge decision and a proof free of path-length and branch conditions in the ridge-on regime. Once the ridge is off, one release has the same theorem with less noise."*

---

## (f) Open gaps
1. **Branch switching** ($k=2$) in Theorem B: a short connector, or a direct argument that the $\kappa_\Psi$ comparison is determined with high probability, is missing.
2. **Uniform-in-$M$ version of S6** (bootstrap $\mathbf V_{\rm mech}$ at a noise-dependent $\hat M$): first order only, as is S5(iv) itself.
3. **S5(b) for SSP1 with the ridge on.** This needs a sup bound for $S_j(M)+\xi_j(M)$ with sampling non-normality, i.e. Berry–Esseen uniform over the path.
4. **Mechanism bias (S9) at $\hat M$.** The selection-induced bias is heuristically $O(1/\vartheta)$ relative to $s_j$; no explicit constant.
5. **$L_j$, $\kappa_j$ and $\Theta$ depend on $\mathbf G$ and $\mathbf c$,** which $\mathcal R$ does not know. A data-free bound needs $\Theta\le$ a public bound on $\|\boldsymbol\theta\|$, as S5's $\omega_j$ does. The I-branch bound $(1+2\sqrt2\Theta)\ln\frac{\gamma_\circ/\sigma_\circ+e}{\gamma_\circ/\sigma_\circ-e}$ is computable from public constants and $\Theta$.
6. **Finite-sample vacuity at $\vartheta^\star=2.5$,** common to both designs and driven by the Markov remainder. A sharper remainder bound, e.g. a Gaussian-chaos tail instead of Markov, would help both equally.
7. The Monte Carlo uses one fixed synthetic design and the closed-form plug-in variance, not the repository's bootstrap. It checks the qualitative predictions only.
