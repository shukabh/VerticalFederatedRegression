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

### Open / unverified after this update
- Evidence still from the threshold-key implementation: the 450 + 78 encrypted runs (Section 7.2, flagged in the text),
  the protein end-to-end runs (Section 7.6, not flagged), the 24-release error measurement (Section 5.2, flagged),
  and the single-threaded-OPRF rows and the 303k column of Table tab:cost (flagged in the caption). Only the 50-run
  validation (reports/singlekey/encrypted_validation.json) and the parallel-OPRF cost rows are single-key.
- Key proof scale: the coordinator's correction is used (+5.3 bits of scale relative to the honest single key,
  Omega_f 67.53 vs 62.25 in reports/zk_keys, model with f1 = 0.1). docs/protocol_v31.tex (Section ext) and
  DEVIATIONS A28 still say "4.8 bits", which is relative to the old threshold bound.
- log2 Omega_f range in Section 5.3 (61.3-71.4 at f1 = 0.1) is taken from the spec's single-key values
  (61.28-71.44), not recomputed here.
- Publication theorem now carries + n_rel delta_B (as in paper/main.tex at c910406); the implementation neither adds
  n_rel delta_B to delta_pub nor bounds its floating-point decoding error (stated in Appendix I).
- Membership advantages without publication noise: 0.20 / 0.065 / 0.021 at n = 100 / 1,000 / 10^4, averaged over
  records (reports/publication/key_numbers.md); the brief's "about 0.21" was not used.
- New bib entry yang2021quicksilver (QuickSilver, CCS 2021): no pages or DOI.
- Fig. 1 boxes and arrow labels overlap in this build environment (libertine/newtx fonts missing, so text is wider);
  the same overlaps exist in the pre-update PDF. Check with the official fonts.


## Needs the author's confirmation
- **Use of Generative AI** (`sections/11_mandatory.tex`): the disclosure is a draft written by an AI
  agent. It says that Claude (Anthropic) was used extensively to draft text, specification and proofs,
  to write and review code, to run experiments and tabulate results, and to draft proofs that were then
  checked step by step and in part by computer. Confirm or correct the wording and the extent.
- **Open Science**: replace `[repository URL]` with the public link.
- **Author block / affiliation** in `main.tex` (not changed by the body agent).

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
- Numbers come from paper/main.tex (and reports/large/key_numbers.md for cost); none is new.
- The protocol figure is a TikZ redraw (`sections/04_protocol.tex`), since paper/figures/protocol_v31.pdf
  needs a full page. Figures used: `figures/sim_rmse_vs_n_v31s.png` (body), `figures/sim_pred_vs_n_v31p2.png`
  (Appendix H). Six other figure copies made earlier were removed as unused.
- `appendix/H_experiments.tex` ends with `\clearpage`: without it its last float was lost at the end
  of the document.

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
