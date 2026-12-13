# Literature positioning: PPRL, DP regression, and what is new

Scope: where the PoPETs-style preprint (`popets/`) stands relative to privacy-preserving record linkage (PPRL), PSI-based linkage, differentially private regression and inference, and DP combined with secure computation for vertically partitioned data; and which of its contributions are new.

**How sources were checked.** arxiv.org, eprint.iacr.org, petsymposium.org and the NeurIPS/PMLR hosts were blocked from this environment. Everything was checked through search-result snippets of DBLP, ACM, USENIX, Springer, Project Euclid, PMC, NBER, university and author pages. No full text was read, so every statement about what a paper does is at abstract level.
- **[v]**: authors, venue and year seen in the results.
- **[unverified]**: given from memory or not confirmed.

## 1. Novelty assessment, claim by claim

The paper's own framing ("each ingredient has a precedent; we claim the combination") is honest and should stay.

**(a) One discrete-Gaussian draw in O's decryption share is both the zCDP noise and the CKKS flooding — partly done before.**
- Kluczniak–Santato (ePrint 2023/301, CiC 2025) add a Gaussian DP mechanism to the partial decryptions of threshold CKKS, sized to the worst-case error; their goal is circuit privacy, not the DP of a released statistic.
- Other precedents: Li et al., CRYPTO 2022 (DP noise for secure approximate-HE decryption); UnLynx/Drynx (DP noise attached to collective decryption); Truex et al., AISec 2019 (threshold Paillier with the DP noise shared among parties); Boneh et al. 2018 (smudged partial decryptions).
- New, but narrower: an exact lattice discrete Gaussian centred at the noiseless circuit output; one accounting that counts the same draw as the release's zCDP noise and as flooding (κ a function of ε); one-sided placement, which Hwang et al.'s two-party obstruction requires; a simulation-based proof with explicit slack.
- Verdict: a careful instantiation, not a new idea.

**(b) Exact replace-one sensitivity with an asymmetric exact block — new in detail, not in concept.**
- Karr et al. 2009 compute each owner's block locally; Krichene et al. 2024 noise only the statistics involving private quantities.
- No prior exact supremum for this case (the piecewise quartic, and when yᵀy is free) was found.
- Verdict: a genuine but modest lemma.

**(c) Two-stage release (ridge chosen on an independent noisy Gram, then estimate and intervals) — new as a combination, known in its parts.**
- Tuning on a separate DP release is standard: Chaudhuri–Vinterbo 2013 [unverified], Liu–Talwar STOC 2019 [v], Papernot–Steinke ICLR 2022 [v] — none cited in the paper.
- AdaSSP picks λ from a private eigenvalue; the parametric bootstrap is Ferrando et al.; bias-aware intervals are Armstrong et al.
- No prior DP ridge procedure with both a CI for the ridge target and a bias-aware CI for β that stays valid when clipping binds was found.

**(d) Per-register ledger with adaptive composition; "running-sum is not a filter" — mostly known.**
- Filters: Rogers et al. 2016, Feldman–Zrnic, Whitehouse et al. Per-block adaptive accounting: Sage (Lécuyer et al., SOSP 2019, pp. 181–195) [v], not cited.
- Rogers et al. already show that naive composition breaks under adaptive parameter choice, so the 1.52 δ_L counterexample illustrates a known phenomenon.
- New: three costs (zCDP, smudging, slack), computational DP with RLWE hybrids, and enforcement by withholding a decryption share.
- Verdict: a sound extension, not a headline contribution.

**(e) Switch-off bounds, validity ratio and gate — likely new, but small.**
- Close in spirit to propose-test-release (Dwork–Lei 2009 [unverified]), AdaSSP's private λ_min, and Sheffet's conditioning tests [unverified detail].
- No explicit, proved switch-off size n_off was found elsewhere.

**(f) PSI linkage feeding a DP regression with intervals, budget enforced by the agency — the strongest "first" claim, with a caveat.**
- Nothing found does the whole chain. Nearest pieces:
  - Hardy et al.: a coordinator does the linkage; no DP.
  - Ion et al.: PSI-sum; no DP.
  - Kacsmar et al.: DP output of a PSI (the intersection or its size).
  - He et al., CCS 2017: DP in the linkage step only.
  - Bogdanov et al. 2016: MPC linkage plus statistics; no DP.
  - Lin–Paquette–Kolaczyk 2024: DP regression on linked data, with a central curator.
  - Statistics Canada: circuit-PSI weighted aggregates (presentation abstract only).
  - Jin et al., PoPETs 2026: DP VFL with MPC, rows assumed aligned.
- **Caveat:** R learns which cohort members are in the register. Circuit-PSI, PSI-sum, PSU-based VFL (Sun et al. 2021) and asymmetric PSI (Liu et al. 2020) hide this, and the ABS "separation principle" exists to prevent it. Reviewers will press on this; the leakage belongs in the contributions paragraph, not only in the scope.

**(g) End-to-end at 10⁶ rows — engineering, not novelty.**
- Ion et al.'s deployment, Drynx/FAMHE and Bogdanov et al. run at comparable or larger scale.
- The value is in the checks: decrypted noise tested against its calibrated law; the encrypted implementation reproduces the plaintext simulation.

**Worth claiming explicitly:** the data holder enforces the budget technically, by withholding its decryption share across all researchers, while never seeing the joined data. Verification servers and Sage-style platforms enforce budgets only at a trusted curator.

## 2. Literature map

1. **PPRL encodings and attacks** (none cited): Schnell–Bachteler–Reiher, BMC MIDM 9:41, 2009 [v]; Vatsalan–Christen–Verykios, Inf. Systems 38(6), 2013 [v]; Christen–Ranbaduge–Schnell, *Linking Sensitive Data*, Springer 2020 [v]; Vidanage et al., graph-matching attack, CIKM 2020, pp. 1485–1494 [v]; MainSEL (Stammler et al.), Bioinformatics 38(6), 2022 [v].
2. **PSI, PSI-with-computation, DP-PSI, official statistics:** Groce–Rindal–Rosulek, PoPETs 2019(3) [v]; Kacsmar et al., EuroS&P 2020, pp. 390–404 [v]; He et al., CCS 2017 [v]; Kelkar et al., Secure Poisson Regression, USENIX Security 2022 [v]; fuzzy PSI: Uzun et al., USENIX Security 2021 [v], van Baarsen–Pu, Eurocrypt 2024 [v]; Verslype–Kerschbaum et al., labeled delegated PSI for the public sector, arXiv 2512.08558 [v]; UN PET Lab and UN PET Guide 2023, incl. a Statistics Canada PSI coverage case study [v]; ABS separation principle [v].
3. **Secure non-DP vertical regression** (mostly cited): Karr, Hall–Fienberg–Nardi, Gascón, Giacomelli, Hardy — all release exact output, no DP.
4. **Central DP regression and inference** (missing): Alabi–Vadhan, NeurIPS 2022 and JMLR 24 (2023) [v]; Barrientos et al., JCGS 28(2), 2019 [v]; Avella-Medina–Bradshaw–Loh, AoS 51(5), 2023 [v]; Covington et al., Statistica Sinica 35, 2025 [v]; Lin–Kolaczyk, NBER WP 32940, 2024 [v]; the private-selection papers under (c).
5. **DP on vertical / federated data** (missing): **Jin et al., PoPETs 2026(3):625–645 [v]**; Liu–Zhang–Wang, asymmetrical VFL, 2020 [v]; Sun et al., VFL without revealing intersection membership, 2021 [v]; Ranbaduge–Ding, 2022 [title only].
6. **DP plus crypto, noise at decryption, budget systems** (missing): Pettai–Laud, ACSAC 2015 [v]; Truex et al., 2019 [v]; Cryptε, SIGMOD 2020 [v]; Shrinkwrap, PVLDB 12(3), 2018 [v] (DP padding; relevant to the public cohort cap); Wei et al., CCS 2023 (MPC sampling of the discrete Gaussian) [v]; Sage, SOSP 2019 [v]; Eigner et al., PrivaDA [unverified venue].

## 3. Comparison table

| Work | Linkage | Who learns the intersection | Computation | DP | Output |
|---|---|---|---|---|---|
| **This paper** | OPRF + labeled PSI | R learns matches and positions; O learns sizes | 2-party threshold CKKS | Exact discrete Gaussian in O's share; zCDP / computational DP, replace-one, one-sided | Ridge estimate, Wald CI, bias-aware CI |
| Karr et al. 2009 | Rows aligned | – | Secure summation | None | Exact OLS |
| Hall–Fienberg–Nardi 2011 | Rows aligned | – | Paillier | None | Exact coefficients and SEs |
| Gascón et al. 2017 | Rows aligned | – | Garbled circuits + LHE | None | Exact ridge |
| Hardy et al. 2017 | Bloom-filter linkage | Coordinator | Paillier | None | Logistic model |
| Xu et al. 2019 | Rows aligned | – | Secure aggregation | Functional mechanism | Model |
| Wu et al. 2022 (UAI) | Rows aligned | – | None | Per-party DP release | Linear model |
| Jin et al. 2026 | Rows aligned | – | MPC servers | Gaussian / matrix-factorization mechanism at aggregation | VFL model |
| Krichene et al. 2024 | – | – | Central | Noise only on private parts | Model |
| Kelkar et al. 2022 | Secret-shared inputs [unverified] | Hidden | 2PC | None | Poisson model |
| Ion et al. 2020 | PSI-sum | Cardinality only | DDH + additive HE | None | Sum over intersection |
| Kacsmar et al. 2020 | Circuit-PSI | DP set or size | Leveled HE | Noise on intersection | Set or cardinality |
| He et al. 2017 | DP blocking + S2PC | Both parties learn matches | Garbled circuits | Output-constrained DP | Linkage only |
| Lin et al. 2024 | Probabilistic linkage, assumed done | Curator | None | Central DP | Regression |
| Drynx / UnLynx | Horizontal data | – | Collective ElGamal | Noise before collective decryption | Statistics |
| Kluczniak–Santato 2025 | – | – | Threshold CKKS | Gaussian on partial decryptions | Primitive |
| Cryptε 2020 | – | – | LHE, 2 servers | Noise added by the servers | Query answers |
| Bogdanov et al. 2016 | MPC join | Hidden | 3-party secret sharing | None | Exact statistics |

## 4. Competitors a PoPETs reviewer is likely to raise

1. Jin et al., PoPETs 2026 — same venue, recent, DP plus MPC for VFL.
2. Kacsmar et al. 2020, Groce et al. 2019, He et al. 2017 — DP combined with PSI or record linkage.
3. Membership-hiding alternatives: circuit-PSI, PSI-sum (Ion et al.), PSU-VFL (Sun et al.), asymmetric PSI (Liu et al.). Why may R learn its matches?
4. Kluczniak–Santato and Li et al. 2022, against claim (a).
5. Sage against the ledger; Liu–Talwar / Papernot–Steinke against stage 1.
6. Alabi–Vadhan, Barrientos et al. 2019, Avella-Medina et al., Covington et al., against the interval claims.
7. The PPRL literature as a whole (Schnell, Vatsalan, Christen et al., attack papers) — entirely absent.

## 5. Bibliography problems in the current paper

- `dasylva2025linking` (JOS 41(2):569–597, trade data linked by PSI): not found in two searches; a search found a different Statistics Canada paper (Dasylva–Goussanou, linkage accuracy in waves). Verify before submission.
- `ion2020deploying`: Google Research lists the EuroS&P 2020 version (pp. 370–389) as "Private Intersection-Sum Protocols with Applications to Attributing Aggregate Ad Conversions" by Ion, Kreuter, Nergiz, Patel, Saxena and Shanahan; the ePrint 2019/723 title differs.
- `kluczniak2025circuit`: confirmed at abstract level.
- `xu2019achieving`: arXiv only; check for a peer-reviewed venue.

## 6. Suggested revision of the contributions paragraph

- Name the closest precedent for each ingredient: Drynx/UnLynx, Kluczniak–Santato and Li et al. 2022 for noise at decryption; Xu et al. 2019 for DP vertical regression; Karr et al. for local blocks; Rogers et al. and Sage for the ledger; Groce, He and Kacsmar for DP leakage in PSI and linkage.
- Make one "first" claim: to our knowledge, no prior work links a researcher's cohort to an agency register and releases a DP regression with valid intervals while the agency alone enforces the budget across researchers.
- List the protocol, analysis (sensitivity, three-cost ledger), inference (independent tuning release, Wald and bias-aware CIs, switch-off) and evidence as parts of that claim.
- Demote the non-filter observation to a cautionary example.
- State in the contributions that R learns which cohort members are in the register, and point to circuit-PSI / PSI-sum as the more expensive way to hide it.

## 7. Citations to add

All [v] except where noted:
- He, Machanavajjhala, Flynn, Srivastava, CCS 2017, pp. 1389–1406, doi 10.1145/3133956.3134030
- Kacsmar et al., EuroS&P 2020, pp. 390–404
- Groce, Rindal, Rosulek, PoPETs 2019(3):6–25, doi 10.2478/popets-2019-0034
- Jin et al., PoPETs 2026(3):625–645, doi 10.56553/popets-2026-0099 (full author list not seen)
- Kelkar, Le, Raykova, Seth, USENIX Security 2022, pp. 791–808
- Liu, Zhang, Wang, arXiv 2004.07427
- Sun, Yang, Yao, Zhang, arXiv 2106.05508
- Lécuyer, Spahn, Vodrahalli, Geambasu, Hsu, SOSP 2019, pp. 181–195, doi 10.1145/3341301.3359639
- Pettai, Laud, ACSAC 2015, doi 10.1145/2818000.2818027
- Truex et al., AISec 2019 (arXiv 1812.03224)
- Roy Chowdhury, Wang, He, Machanavajjhala, Jha, SIGMOD 2020, pp. 603–619, doi 10.1145/3318464.3380596
- Bater, He, Ehrich, Machanavajjhala, Rogers, PVLDB 12(3):307–320, doi 10.14778/3291264.3291274
- Wei, Yu, Fan, Chen, Wang, CCS 2023, pp. 2262–2276, doi 10.1145/3576915.3616641
- Alabi, Vadhan: NeurIPS 2022; JMLR 24(361):1–50, 2023
- Barrientos, Reiter, Machanavajjhala, Chen, JCGS 28(2):440–453, doi 10.1080/10618600.2018.1538881
- Avella-Medina, Bradshaw, Loh, AoS 51(5):2067–2092, doi 10.1214/23-AOS2321
- Covington, He, Honaker, Kamath, Stat. Sinica 35:651–670, 2025
- Liu, Talwar, STOC 2019, pp. 298–309
- Papernot, Steinke, ICLR 2022
- Lin, Kolaczyk, NBER WP 32940, 2024
- Schnell, Bachteler, Reiher, BMC MIDM 9:41, doi 10.1186/1472-6947-9-41
- Vatsalan, Christen, Verykios, Inf. Syst. 38(6):946–969
- Christen, Ranbaduge, Schnell, Springer 2020, doi 10.1007/978-3-030-59706-1
- Vidanage, Christen, Ranbaduge, Schnell, CIKM 2020, pp. 1485–1494, doi 10.1145/3340531.3411931
- Stammler et al., Bioinformatics 38(6):1657–1668, doi 10.1093/bioinformatics/btaa764
- Uzun et al., USENIX Security 2021, pp. 911–928
- van Baarsen, Pu, Eurocrypt 2024, LNCS 14655, pp. 340–369
- Verslype et al., arXiv 2512.08558
- UN PET Guide 2023
- ABS "Keeping integrated data safe" (separation principle)

Verify before adding: Dwork–Lei, STOC 2009; Sheffet, ALT 2019; Chaudhuri–Vinterbo, NeurIPS 2013; Wang–Kifer–Lee, JPC 2019; Alabi et al., DP simple linear regression, PoPETs 2022; Eigner et al., PrivaDA; PrivateKube, OSDI 2021; PSI-Stats, ePrint 2020/623 (authors unknown); Kuzu et al., PETS 2011; Niedermeyer et al., JPC 2014.

## 8. Key source pages

- dblp.uni-trier.de/rec/conf/ccs/HeMFS17.html
- dblp1.uni-trier.de/rec/conf/eurosp/KacsmarKLNSSBSO20.html
- dblp.org/rec/journals/popets/GroceRR19
- petsymposium.org/popets/2026/popets-2026-0099.php
- usenix.org/conference/usenixsecurity22/presentation/kelkar
- microsoft.com/en-us/research/?p=622728 (Sage)
- dblp.uni-trier.de/rec/conf/ccs/WeiYFCW23.html
- scholars.duke.edu/publication/1448421 (Cryptε)
- scholars.duke.edu/publication/1370157 (Shrinkwrap)
- jmlr.org/beta/papers/v24/23-0045.html
- projecteuclid.org (Avella-Medina et al., doi 10.1214/23-AOS2321)
- nber.org/papers/w32940
- link.springer.com/article/10.1186/1472-6947-9-41
- link.springer.com/book/10.1007/978-3-030-59706-1
- ncbi.nlm.nih.gov/pmc/articles/PMC8896632
- research.google/pubs/private-intersection-sum-protocols-with-applications-to-attributing-aggregate-ad-conversions/
- abs.gov.au/about/data-services/data-integration/keeping-integrated-data-safe
- unstats.un.org/bigdata/task-teams/privacy
