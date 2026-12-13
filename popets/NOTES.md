# Notes for the author (body: sections 00-11, appendices A, B, H)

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
- `ion2020deploying` (Ion et al.): ePrint 2019/723 title and nine-author list conflict with Google's listing
  of the EuroS&P 2020 paper (different title, six authors); confirm title, authors and pages 370-389.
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
