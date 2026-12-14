# Notes for the author (body: sections 00-11, appendices A, B, H)

## Single-key update (2026-12-13; DEVIATIONS A27, A28)
Applied: threshold key replaced by R's single fresh key everywhere (title, abstract, Sections 1-10, Fig. 1, Table 1,
Algorithms 1-2, Appendix D (circuit model, error terms with v_s = 2/3 and one party's key errors, Assumption
A:as:rlweO now "honest key generation by R; no key material of O", hybrid H4 removed), Appendix F (no key-share step,
nu_A without Adv_2), Table tab:litcompare); joint key seed SHA3-256(seed_O || seed_R) (Section 4, Algorithm 1);
optional key proof (Section 4 paragraph, Appendix D subsection app:zkkeys); researcher-side publication (Section 5.6,
Theorem thm:publish, new Appendix I app:publish); threat-model scope (abstract, Section 1, Section 2, Table 1, Section 9).
The erasure step that Algorithm 2 used to list ("erase c0', u, e0, e1, eta") was removed: erasure cannot be assumed
under honest-but-curious and is not needed.
To fit 12 body pages: related work, discussion, Sections 5.1, 5.2, 5.4, 5.5, 6.4, 6.5, 7.1, 7.3-7.6 and 4 (sampler, preprocessing)
were condensed; dropped from the body: the (1,1,5) example of a separate y'y release, the 35% comparison with the
f1 = 0.1 reference setting, the block-normalized P numbers of Section 7.4, the low first 100-run draw (0.943), the
protein bike/elevators/pol refusal remark, the sampler timing per call (0.24 s, T = 2.39N), the coins-forced timing check.

### Open / unverified after the single-key text update (status after the evidence update below)
- Evidence from the threshold-key implementation: REPLACED (see "Evidence update" below); the cost numbers
  were replaced from reports/cost_v2/ on 2026-12-14 (see "COST-V2 markers").
- Key proof scale: the coordinator's correction is used (+5.3 bits of scale relative to the honest single key,
  Omega_f 67.53 vs 62.25 in reports/zk_keys, model with f1 = 0.1). docs/protocol_v31.tex (Section ext) and
  DEVIATIONS A28 still say "4.8 bits", which is relative to the old threshold bound.
- log2 Omega_f range in Section 5.3 (61.3-71.4 at f1 = 0.1) is taken from the spec's single-key values
  (61.28-71.44), not recomputed here.
- Publication: the implementation now adds n_rel delta_B to delta_pub (delta_pub_eff, reports/v2_stats/README.md
  Task 0) and bounds the floating-point decoding error with clipping (DEVIATIONS A29); Appendix I says so.
- Membership advantages without publication noise: 0.20 / 0.065 / 0.021 at n = 100 / 1,000 / 10^4, averaged over
  records (reports/publication/key_numbers.md); the brief's "about 0.21" was not used.
- Fig. 1: the arrows used to end inside the O boxes (x = 11.5 cm inside a box starting at 11.11 cm) and the
  Aggregate box ran into the Release box. Fixed (arrows end at the box edge, rows moved down 0.1 cm, Aggregate
  text shortened); checked by rendering page 4 with pdftoppm. Fonts in this build environment are the fallback
  (libertine/newtx missing), so check again with the official fonts.

## Evidence update (2026-12-14; reports/encrypted_v2, reports/v2_stats, DEVIATIONS A29)
Every number below is copied from the key_numbers.md / README.md of the report named.
- Section 7.2: the 450 + 78 threshold-key runs and the 50-run single-key validation are replaced by the 500
  pre-registered single-key runs (encrypted_v2: H1-H4 pass, 52/52 criteria; coverage 0.9614 (0.0046) and
  0.9568 (0.0049); noise s.d. 1.0083 / 1.0044 pooled; 16.3 M other slots 0.9993-1.0001; replay within tolerance,
  gate agrees 500/500). H2 is called uninformative (sigma_bar^2 = 8.34 vs <= 0.5). Protein reruns (30/30 inside
  the simulated range) are summarized there; details in Appendix H.1.
- Section 7.3 / Table 3: real-data rows are now the 29 datasets of v2_stats (ridge off 0.939-0.962, 15 cells;
  ridge on 0.948-0.967, 130 cells; 66 cells above the band, 2 below, 7.2 expected); small cohorts 0.9535-0.9628;
  encrypted rows from encrypted_v2; bias-aware on real data finite in 27 of 115 identified cells (>= 0.990
  guaranteed, >= 0.9425 working model); six unidentified datasets excluded (autos, bike, elevators, energy, sml,
  solar). The old fixed-cohort five-dataset row was dropped.
- Section 7.5 / Table 4: new baselines (one-release SSP with I/P rule, Xu FM full record and protocol adjacency,
  idealized AdaSSP), 29 datasets, delta 1e-6, medians at eps 0.5, 1, 8 and verdicts at eps 1, 8. Unfavourable
  results stated: one-release SSP more accurate on synthetic data and tied on real data with nominal coverage
  (0.9575-0.9636); idealized AdaSSP most accurate (5-10% below I, 1-3% below P), infeasible (needs lambda_min of
  the joint Gram matrix); Xu FM is pure eps-DP, implemented from Zhang et al. and our description (paper not read).
  Kept from the earlier comparison (plaintext, not threshold-era): sigma_2 16.5 vs 17.6, ridge 2.8x AdaSSP's.
- Abstract and introduction: the old "20 of 29 datasets, +14%" (AdaSSP as published, Wang's joint
  normalization) was replaced by "17 of 29 at eps = 1, median gap -3.3%" (idealized AdaSSP vs P, v2_stats).
- Section 5.2: e_tot over 24 single-key releases (7.80-8.60 bits below B_tot, mean 8.15, MC s.e. 0.05);
  deterministic part 2^24.8 on our bounds data, 2^29.6 in the earlier (threshold-key) measurement.
- Section 5.6 and Appendix I: delta_pub_eff implemented; e_dec at the evaluation parameters is 1e-5 to 2.3e-5
  (was "about 1e-4"); floating-point decoding bound with clipping at a public X (E_dd + uX/(1-u), 2.1e-7 against
  2.3e-5 at 1M rows, eps 1).
- Appendix H: new H.1 (pre-registration history with the full commit hash 366b05d7799a1f9c30a714e7c0a013aacc422763,
  amendments 1-2, commit 9afdd06, timing caveat, per-configuration results, protein, whole error), H.2 (real-data
  and small-cohort details), H.3 (baseline definitions and deviations), H.4 (literature table, now scriptsize).
- One number is derived, not copied: the real-data cell s.e. range 0.0015-0.0081 (min/max of
  real_coverage.json cells[i].wald.se). The synthetic per-cell s.e. "about 0.004" is the binomial s.e. at 0.955
  with 2,200 coefficients (the v31_settings report gives none).

### Dropped to stay within 12 body pages / 40 pages total (restore if space allows)
- Body: the noise-off 1e-11 check and the 78 large runs (threshold era); "AdaSSP needs 2.2-3.6 times fewer" and
  P within 10% at 5.0k / 2.5k on protein; the protein feature-removal remark (sevenfold); "prediction within 0.5%
  from 1e5" and RMSE 1.45 / 1.15 at 1e6; full-record SSP and published-AdaSSP comparisons (old Table 4);
  TukeyEM and Ferrando moved to / dropped from Appendix H.
- Appendix: Figure fig:pred (prediction curves; figures/sim_pred_vs_n_v31p2.png removed) and Table tab:sim_rmse;
  the Ferrando interval remark; the empirical membership attack sentence and the (eps, delta) worst-case values
  (0.462 / 0.964) in Appendix I.
- To fit, Algorithms 1-3 are \footnotesize (were \small), the notation table and Table tab:litcompare \scriptsize.
- Figure 2's PNG carries an internal title ("... of Section 9.5"); it is cropped with trim in the includegraphics.
- Bib: the internal note "Page range from an institutional (imec) record" was removed from cong2021labeled
  (the page range itself is still unverified).

### COST-V2 markers: RESOLVED 2026-12-14 from reports/cost_v2/ (single key, median of 3 runs)
All \costv/\costn marks are gone (the macros stay in macros_body.tex, unused). Abstract: 1.5 minutes at 10^6
rows (92.3 s). Introduction: 92 s, 474 MiB. Section 7.6 and Table 5 (tab:cost): columns 106,496 / 1,007,616 /
3,006,464 / 10^7; O 21.6 / 72.6 / 183.4 / 593 (10^7: component measurement, both parties in one process); run
27.2 / 92.3 / 233.1 / 650-750 (10^7 extrapolated); peak memory O, R 0.76, 0.36 / 2.37, 1.69 / 6.03, 4.66 /
18.9, 15.0 GiB (10^7 extrapolated; cost_v2's "MB" are MiB, VmHWM KiB / 1024); traffic 132 / 474 / 1,235 / 3,889 MiB. Text: per-phase times at 1M, R's key
generation 0.3 s (R.keygen median 0.29 s; the earlier 0.4 s was a one-off run) and 20 MiB, upload 369 MiB,
100,000 queries 164 s and 756 MiB, p = 129 9.2 min and 7.4 GiB at O, emulated WAN (100 Mbit/s 137 s, 10 Mbit/s
495 s at 1M; RTT 20-100 ms adds <= 2 s), key proof +40 MiB and ~1 s per party, publication noise <= 7.5 s,
cost models 130 of 138 held-out checks. Traffic is now in MiB (cost_v2 reports MiB). The threshold-era cost-model
failure (25-52%) and the large-run statistical checks are dropped from the PoPETs text; the single-key mechanism is
validated by encrypted_v2 (Section 7.2), and all 108 cost runs linked exactly.
- Not marked (already single-key measurements): key-proof cost (Section 4: about 1 s and 40 MB; Appendix D.7:
  0.6-1.05 s, 38.9 MiB, reports/zk_keys); encrypted_v2 wall times (26.1-26.7 s per run, descriptive, Appendix H.1).

### Inconsistencies seen in the sources (not resolved here)
- reports/v2_stats/README.md: "the empirical s.d. ... is 0.947-0.998 of the bootstrap s.e. ... (21 of 22 datasets
  below 1, concrete 1.043)": the range excludes concrete. The paper says "0.947-0.998 for 21 of 22 datasets".
- reports/v2_stats/README.md says the plaintext simulation is validated by "the encrypted runs of reports/v31_more"
  (threshold era); encrypted_v2 is now the single-key validation.
- README ridge-off list "3droad, kin40k, tamielectric, pumadyn32nm at eps = 8" is ambiguous; the 15 cells are
  3droad and kin40k (all eps), tamielectric (eps 1-8; at 0.5 the ridge is on in 63.5% of releases) and
  pumadyn32nm at eps 8.
- Old Table 4 (AdaSSP "matched") gave P losing on 19 datasets by +6.3% at eps = 1; v2_stats idealized AdaSSP vs P
  gives 17 / 1, -3.3%. Different implementations (lambda_min sensitivity, draws); only the new one is in the paper.

## Needs the author's confirmation
- **Use of Generative AI** (`sections/11_mandatory.tex`): the disclosure is a draft written by an AI
  agent. It says that Claude (Anthropic) was used extensively to draft text, specification and proofs,
  to write and review code, to run experiments and tabulate results, and to draft proofs that were then
  checked step by step and in part by computer. Confirm or correct the wording and the extent.
- **Open Science**: replace `[repository URL]` with the public link (the pre-registration commit
  366b05d... and the run commit 9afdd06 cited in Appendix H.1 must be reachable there).
- **Author block**: set to Simon Oya (University of British Columbia, simon.oya@ubc.ca) and Abhishek Shukla (Statistics Canada), at the authors' instruction. Confirm whether the second author's email should be listed, and the city of each affiliation.
- **Unverified citations**: the entries listed under "Entries whose details paper/main.tex marks as unverified"
  and "New bibliography entries ... that need completion" below, and the hidden `\unsure` markers.
- **`yang2021quicksilver`** (QuickSilver, CCS 2021): no pages or DOI in refs.bib.
- **`cong2021labeled`**: page range 1135-1150 still from an institutional record only.
- **Xu et al. (`xu2019achieving`)**: the paper could not be read; the baseline follows Zhang et al. and our own
  description (Section 7.5, Appendix H.3). Check the description against the paper.

## Bibliography (`refs.bib`)
All 88 entries of the `thebibliography` of `paper/main.tex` were converted with the SAME keys and the
same fields; no DOI, page, venue or given name was added. Entries that list surnames only (e.g. boneh2018threshold,
chaudhuri2011differentially, checri2024practical, cong2021labeled, dwork2004privacy, freedman2004efficient,
mcgregor2010limits, mironov2009computational, mohammed2014secure, brown2024private) are kept that way.
Only cited entries are printed. `appendix/refs_appendix.bib` must not repeat any of these keys
(bibtex would report a repeated entry). ACM-Reference-Format emits "empty publisher/address" and
"page numbers missing" warnings for many conference entries; fixing them needs data that main.tex does not have.

### Entries whose details paper/main.tex marks as unverified (tell the author)
- `froelicher2017unlynx` (UnLynx): not in the verified reference list; authors, title, issue, pages and DOI
  confirmed only via a search-engine summary; the description of its noise protocol comes from the Drynx paper.
- `ion2020deploying` (Ion et al.): FIXED after the literature-positioning review to the published EuroS&P 2020
  title ("Private intersection-sum protocols with applications to attributing aggregate ad conversions") and the
  six authors Ion, Kreuter, Nergiz, Patel, Saxena, Shanahan (key kept). Given names of the last four are not
  confirmed, so they are surnames only; pages 370-389 still from Google Research's listing only.
- `hwang2025insecurity` (Hwang et al.): later title and venue (listed as ASIACRYPT 2026) only from search
  extracts; definitions checked against an FHE.org 2026 poster only. Body text relies on its two-party obstruction.
- `guo2024key` (Guo et al.): claims from abstracts/extracts; pages (7447-7461) not verified and not in the bib.
- `checri2024practical` (Checri et al.): claims from abstracts/extracts; given names not verified.
- `kluczniak2025circuit` (Kluczniak-Santato): description from search extracts; theorem statements, the exact
  noise condition and the tightness result to be checked.
- `chen2017fast` / `chen2018labeled` (CLR17 / CHLR18): circuit-privacy statements and the role of OPRF
  preprocessing checked only via search extracts.
- `halevi2019improved` (HPS19) and `kim2021revisiting` (KPZ21): venues given from memory.
- Filter literature: `rogers2016odometers` (pages 1921-1929), `feldman2021individual` (theorem number in the
  NeurIPS version), `whitehouse2023fully` (PMLR 202, 36990-37007): checked only via search extracts.
- AdaSSP / TukeyEM adjacency: that AdaSSP's published constants are for add/remove adjacency
  (`wang2018revisiting`), and TukeyEM's adjacency and PTR noise scale (`amin2023easy`), were taken from the
  reference code, not confirmed against the papers. The body uses the AdaSSP statement in Section 7.5
  ("recalibrated to replace-one adjacency").
- main.tex also says the companion proofs flag sixteen citation details for verification.

## Cross-references to the proof appendices
Per the coordinator, the body cites only main results by prefixed label: `B:thm:S1` (sensitivity),
`A:thm:O1` (B_tot), `A:thm:output` (output privacy), `C:thm:main` (composition), `A:thm:G4` (G4),
`B:thm:S5a`, `B:thm:S5b` (intervals), `B:thm:S8b` (switch-off bound), `G:thm:bias` (mechanism bias).
Everything else points to the appendix sections `app:sensitivity`, `app:crypto`, `app:statistics`,
`app:composition`, `app:bias`.

## Scope decisions in the body
- The body uses settings I and P; the "previous setting" (f1 = 0.1, comparison-bound radius) appears only
  as a reference point (35% lower n_off; protein end-to-end runs).
- Numbers come from paper/main.tex (and reports/large/key_numbers.md for cost); since the evidence update also from reports/encrypted_v2, reports/v2_stats and reports/publication (see "Evidence update").
- The protocol figure is a TikZ redraw (`sections/04_protocol.tex`), since paper/figures/protocol_v31.pdf
  needs a full page. Figure used: `figures/sim_rmse_vs_n_v31s.png` (body). Other figure copies were removed as unused.
- `appendix/I_publication.tex` ends with `\clearpage` so that no float is lost at the end of the document.

## Citation details to verify in the proof appendix (hidden `\unsure` markers in appendix/D_crypto.tex)
- Mironov et al. 2009 (computational DP): whether they also define the (ε, δ) variant of SIM-CDP.
- Mouchet et al. 2021 (multiparty HE): the exact statement that the rotation-key protocol relies on circular security.
- Chen et al. 2018 (labeled PSI): the concrete OPRF instantiation and whether its query blinding is perfectly or computationally hiding.
- Also flagged by the appendix agent (appendix/PORTING.md): han2020better (pages), boucheron2013concentration and vershynin2018high (theorem numbers), chatterjee2005error (theorem number), petrov1975sums (chapter only).

## Literature-positioning revision (reports/literature_positioning/report.md)
Applied: contributions paragraph (one scoped "first" claim, precedents per ingredient, membership leak),
related work rewritten by clusters, membership-disclosure paragraph in the discussion, the running-sum
non-filter result reframed as an illustration of Rogers et al. (Section 5.5 and Appendix F), and a comparison
table (Table `tab:litcompare`) appended to Appendix H. Descriptions of prior work are at abstract level
(the review read no full texts).

### `dasylva2025linking` removed
The entry (JOS 41(2):569-597) could not be found in the literature review's searches, so the citation and its bib entry were removed at the author's request.

### New bibliography entries (end of refs.bib) that need completion
Titles and author lists were confirmed from search-result snippets (DBLP, ACM, USENIX, publisher pages);
nothing else was added beyond the fields the review gives.
- `jin2026secure` (Jin et al., PoPETs 2026(3):625-645): full author list not confirmed in order; search
  snippets name Shan Jin, Sai Rahul Rachuri, Yizhen Wang, Anderson C. A. Nascimento and Yiwei Cai (Visa
  Research). Entry has "Jin, S. and others".
- `kacsmar2020differentially` (EuroS&P 2020, pp. 390-404): co-authors not listed ("Kacsmar, B. and others").
- `pettai2015combining` (ACSAC 2015), `truex2019hybrid` (AISec 2019), `papernot2022hyperparameter` (ICLR 2022),
  `alabi2022hypothesis` (NeurIPS 2022): no pages.
- `truex2019hybrid`: author list is the seven-author arXiv v2 list; the AISec author list was not seen.
- `kelkar2022secure`, `uzun2021fuzzy`, `liu2019private`: no DOI.
- `vanbaarsen2024fuzzy`: DOI (10.1007/978-3-031-58740-5_12) seen in a search result but not added.
- `christen2020linking`: title given as "Linking Sensitive Data" only (subtitle not confirmed).
- `un2023pet` (UN PET Guide 2023) and `abs2025keeping` (ABS, "Keeping integrated data safe", page released
  24 Sep 2025 per search result): grey literature; check how the target venue wants them cited.
- `liu2020asymmetrical`, `sun2021vertical`, `verslype2025labeled`: arXiv only; check for published versions.
- `barrientos2019differentially`: volume 28(2) and DOI added from the review.
- Not added (the review lists them as "verify before adding"): Dwork-Lei, Sheffet ALT 2019, Chaudhuri-Vinterbo,
  Wang-Kifer-Lee, Alabi et al. PoPETs 2022, PrivaDA, PrivateKube, PSI-Stats, Kuzu et al., Niedermeyer et al.
  Also not added: Lin-Kolaczyk NBER WP 32940 (title not confirmed), Ranbaduge-Ding (title only).
- `xu2019achieving` remains arXiv only (the review asks to check for a peer-reviewed venue).
