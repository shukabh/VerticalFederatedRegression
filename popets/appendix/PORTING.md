# Porting log: proof appendices C–G

Sources: `docs/proofs/crypto/01_encoding.tex … 06b_calibrate.tex` (Part A), `docs/proofs/stats_proofs.tex`
and `docs/proofs/stats_s7_s10.tex` (Part B), `docs/proofs/composition/composition_proof.tex` (Part C), and the
appendix sections "Mechanism bias and the optional correction" and "Proof of Theorem thm:bias" of
`paper/main.tex`. The long-form documents stay in the repository as the extended version; the appendices
point to them where a proof or a table was shortened.

## Files

| file | content |
|---|---|
| `C_sensitivity.tex` | `\section{Sensitivity}\label{app:sensitivity}`: notation, Theorem S1 with its lemmas and the case d_O = 1, S10c–S10e (full record) |
| `D_crypto.tex` | `\section{Cryptographic and privacy proofs}\label{app:crypto}`: all of Part A except `07_corrections` |
| `E_statistics.tex` | `\section{Statistical proofs}\label{app:statistics}`: noise model, S0, S2–S9, S10a–b |
| `F_composition.tex` | `\section{Composition across runs}\label{app:composition}`: all of Part C except the issue list |
| `G_bias.tex` | `\section{Mechanism bias and the optional correction}\label{app:bias}` |
| `../macros_appendix.tex` | macros of the appendices |
| `refs_appendix.bib` | works cited in C–G that are not in `paper/main.tex` |
| `port.py` | mechanical first stage (see below) |

## Process

1. `python3 popets/appendix/port.py --out DIR` writes the mechanical port (full length) to `DIR`: it copies
   line ranges of the sources, demotes headings (source `\section`→`\subsection`, `\subsection`→`\subsubsection`,
   deeper→`\paragraph`), prefixes every `\label`/`\ref`/`\eqref`/`\cref`/`\autoref` (Part A → `A:`, Part B → `B:`,
   Part C → `C:`, bias appendix → `G:`), turns "`\CP`, Lemma~4.3" / "Part~A, Proposition~3.8" / "composition
   appendix, Remark~2.6" into `\ref`s through the numbering of the sources' own builds (maps `A_NUM`, `C_NUM` in
   the script), renames colliding macros, maps citation keys, and makes path-like `\texttt` breakable (`\path`).
2. Hand edits on that output: every cross-document reference resolved to a prefixed label (or self-contained
   wording); references to "the specification"/"the paper"/the book replaced by self-contained wording;
   `07_corrections` and the stats "Corrections to the specification" omitted, with the statements that proofs
   needed folded in where used (exact final scale Ω_fin; δ accounting via Theorem A:thm:output; circuit
   privacy of the PSI replies vs. OPRF keying; estimand/first-order remarks); wide displays split
   (multline/gather/aligned) for two columns.
3. **Condensation (change of scope: C–G must fit in ~18–20 two-column pages).** Every result the body cites
   (`B:thm:S1, A:thm:O1, A:thm:output, C:thm:main, A:thm:G4, B:thm:S5a, B:thm:S5b, B:thm:S8b, G:thm:bias`) and every
   result those proofs depend on keeps its exact statement (constants, conditions, scope, "not proved"/open
   markers) and a proof, condensed (routine algebra and repeated cases dropped). Standard tools are stated
   with a short proof or citation. Secondary results that the body does not use are kept as short statements
   or paragraphs with a pointer to the extended version (`docs/proofs/...`); their labels are kept on the
   surviving text (table below). Numerical tables, the simulation study, circuit variants, status/summary
   tables and implementation notes were dropped; computer-assisted parts keep statement, method, certified
   numbers and script path. The proof of G:thm:bias now reduces to Theorem B:thm:S9 (same expansion) plus the
   explicit computation of E[EPE] = σ² M_χ(P), which is kept in full.

## Macros

Defined with `\newcommand` in `macros_appendix.tex`; none redefines a name of `macros.tex` or `macros_body.tex`
(checked at the end). Collisions renamed in the ported text:

| source name | meaning in source | conflict | ported name |
|---|---|---|---|
| `\Rp`, `\Op` (A, B, C) | `\mathsf{R}`, `\mathsf{O}` | `macros.tex`: `\Party{R}` = `\textsf{R}` | `\RpM`, `\OpM` |
| `\Enc` (A) | `\mathsf{Enc}`, no argument | `macros.tex`: `\Enc{#1}` | `\EncA` (no longer used after condensation) |
| `\bD` (C) | `\mathfrak D` (base register) | Part B's `\bD` = `\mathbf{D}` | `\bDC` |
| `\CP`, `\Pp` (C) | document tags "[CP]", "[P]" | — | removed (references resolved) |

G uses the macros of `paper/main.tex`, which are `macros.tex`. Same-meaning duplicates (`\Ex`, `\nrm`, `\Btot`, …)
are defined once.

## Environments

All results map to acmart's `theorem/lemma/proposition/corollary/definition` and to `remark/assumption` of
`macros.tex`. The sources' `correction` environment occurs only in the omitted corrections sections, and
`obligation` is never used, so no new environment was needed.

## Bibliography

Keys of `paper/main.tex` (now `popets/refs.bib`) used for: HES→albrecht2018he, BS16→bun2016concentrated,
CKS20→canonne2020discrete, CHLR18→chen2018labeled, CLR17→chen2017fast, CKKS17→cheon2017homomorphic,
GNSJ24→guo2024key, LM21→li2021security, MPRV09→mironov2009computational, MTBH21→mouchet2021multiparty,
HPS19→halevi2019improved, KPZ21→kim2021revisiting, HHKLS25→hwang2025insecurity, FZ21→feldman2021individual,
RRUV16→rogers2016odometers, WRRW23→whitehouse2023fully, AKK20→armstrong2020bias.

New entries in `refs_appendix.bib` (fields copied from the sources only; no key repeats `refs.bib`):
anderson1955integral, armstrong2020simple, bandeira2016sharp, boucheron2013concentration, chatterjee2005error,
cheon2019full, danskin1966theory, fernique1975regularite, han2020better, hoeffding1963probability, hsu2012tail,
micciancio2007worst, micciancio2017gaussian, petrov1975sums, sudakov1971gaussian, tsirelson1976norms,
vershynin2018high. (OpenFHE22 is no longer cited after condensation and was not added.)

Entries the sources flag as unverified:
- han2020better (HK20): page numbers unverified.
- boucheron2013concentration (BLM13): "Theorem 5.6 … numbering from memory".
- vershynin2018high: theorem/corollary/exercise numbers "from memory".
- chatterjee2005error: theorem number not checked.
- petrov1975sums: chapter reference (Ch. V) only.
- canonne2020discrete (CKS20, in refs.bib): theorem numbering not checked against the paper.
- armstrong2020bias (AKK20, in refs.bib): arXiv number verified, published version not checked.
- guo2024key (GNSJ24), hwang2025insecurity (HHKLS25), feldman2021individual (FZ21), rogers2016odometers (RRUV16),
  whitehouse2023fully (WRRW23): flagged in the sources (author list/title; later title and venue; theorem
  numbering; pages; volume and pages) — these keys live in `refs.bib`.
- In-text `\unsure` markers kept in D: whether MPRV09 define the (ε,δ) variant; the statement number in
  Mouchet et al.; the OPRF instantiation of chen2018labeled.

## Count check (`\begin{…}` in the sources vs. ported)

| part | theorem | lemma | proposition | corollary | definition | proof |
|---|---|---|---|---|---|---|
| A sources (01–06b) | 4 | 29 | 10 | 8 | 4 | 46 |
| D | 4 | 18 | 8 | 4 | 3 | 32 |
| B sources (stats_proofs + s7_s10) | 6 | 10 | 5 | 1 | 0 | 21 |
| C + E | 6 | 7 | 3 | 0 | 0 | 15 |
| C sources (composition) | 3 | 10 | 3 | 2 | 10 | 17 |
| F | 3 | 10 | 3 | 2 | 10 | 18 |
| bias appendix of paper/main.tex | 2 | 1 | 1 | 0 | 0 | 1 |
| G | 2 | 0 | 1 | 0 | 0 | 3 |

The differences are the merges/condensations listed below (every source result is still findable by its
label); e.g. A's four probability-tool results are one lemma, the budgeted-sampler lemmas are a paragraph
before Corollary A:cor:timing, and G's contraction lemma is now inside the proof of G:thm:bias.

## Where every numbered result landed

Numbers and pages refer to the current build of `popets/main.pdf`. "condensed" = the label is kept on the
surviving text (a merged statement, a paragraph or a remark), with a pointer to the extended version where
the proof was shortened; "DROPPED" = a remark not used by any proof or by the body, available in the
extended version.

### docs/proofs/crypto_proofs.tex (Part A)

| source | label | ported label | number, page | status |
|---|---|---|---|---|
| Lemma 1.1 | `lem:parseval` | `A:lem:parseval` | D.1, p.20 | kept: statement + proof |
| Lemma 1.2 | `lem:enc` | `A:lem:enc` | D.2, p.20 | kept: statement + proof |
| Remark 1.3 | `rem:enc` | `A:rem:enc` | D.1, p.20 | condensed: label kept on the surviving text |
| Lemma 1.4 | `lem:norms` | `A:lem:norms` | D.3, p.20 | kept: statement + proof |
| Lemma 1.5 | `lem:trace` | `A:lem:trace` | —, p.— | condensed: label kept on the surviving text |
| Lemma 1.6 | `lem:slotfun` | `A:lem:slotfun` | —, p.— | condensed: label kept on the surviving text |
| Lemma 1.7 | `lem:mask` | `A:lem:mask` | —, p.— | condensed: label kept on the surviving text |
| Lemma 2.1 | `lem:gsum` | `A:lem:gsum` | D.4, p.20 | kept: statement + proof |
| Lemma 2.2 | `lem:renyi` | `A:lem:renyi` | D.5, p.20 | kept: statement + proof |
| Lemma 2.3 | `lem:smudge` | `A:lem:smudge` | D.6, p.20 | kept: statement + proof |
| Corollary 2.4 | `cor:flood` | `A:cor:flood` | D.7, p.21 | kept: statement + proof |
| Remark 2.5 | `rem:floor42` | `A:rem:floor42` | D.8, p.21 | kept: statement |
| Remark 2.6 | `rem:smudge` | `A:rem:smudge` | D.2, p.21 | condensed: label kept on the surviving text |
| Lemma 3.1 | `lem:proxy` | `A:lem:proxy` | D.9, p.21 | kept: statement + proof |
| Lemma 3.2 | `lem:hkz` | `A:lem:hkz` | D.9, p.21 | condensed: label kept on the surviving text |
| Corollary 3.3 | `cor:polyhkz` | `A:cor:polyhkz` | D.9, p.21 | condensed: label kept on the surviving text |
| Lemma 3.4 | `lem:randnorm` | `A:lem:randnorm` | D.9, p.21 | condensed: label kept on the surviving text |
| Lemma 3.5 | `lem:ks` | `A:lem:ks` | D.10, p.21 | kept: statement + proof |
| Lemma 3.6 | `lem:c1indep` | `A:lem:c1indep` | D.11, p.21 | kept: statement + proof |
| Definition 3.7 | `def:centre` | `A:def:centre` | D.12, p.22 | kept: statement |
| Proposition 3.8 | `prop:decomp` | `A:prop:decomp` | D.13, p.22 | kept: statement + proof |
| Remark 3.9 | `rem:centre` | `A:rem:centre` | D.14, p.22 | kept: statement |
| Lemma 3.10 | `lem:data` | `A:lem:data` | D.15, p.22 | kept: statement + proof |
| Proposition 3.11 | `prop:terms` | `A:prop:terms` | D.16, p.22 | kept: statement + proof |
| Theorem 3.12 | `thm:O1` | `A:thm:O1` | D.17, p.22 | kept: statement + proof |
| Corollary 3.13 | `cor:sensZ` | `A:cor:sensZ` | D.18, p.22 | kept: statement + proof |
| Lemma 4.1 | `lem:gadget` | `A:lem:gadget` | D.19, p.23 | kept: statement + proof |
| Remark 4.2 | `rem:ofhecode` | `A:rem:ofhecode` | D.4, p.23 | condensed: label kept on the surviving text |
| Lemma 4.3 | `lem:sensZdec` | `A:lem:sensZdec` | D.20, p.23 | kept: statement + proof |
| Remark 4.4 | `rem:sensZdecread` | `A:rem:sensZdecread` | —, p.— | DROPPED |
| Proposition 4.5 | `prop:offset` | `A:prop:offset` | D.21, p.23 | kept: statement + proof |
| Lemma 4.6 | `lem:ofhedgg` | `A:lem:ofhedgg` | D.22, p.24 | kept: statement + proof |
| Remark 4.7 | `rem:ofhedgg` | `A:rem:ofhedgg` | D.4.1, p.24 | condensed: label kept on the surviving text |
| Remark 4.8 | `rem:exacterr` | `A:rem:exacterr` | —, p.— | DROPPED |
| Lemma 5.2 | `lem:zcomp` | `A:lem:zcomp` | D.24, p.24 | kept: statement + proof |
| Proposition 5.3 | `prop:ideal` | `A:prop:ideal` | D.25, p.24 | kept: statement + proof |
| Proposition 5.4 | `prop:conv` | `A:prop:conv` | D.26, p.24 | kept: statement + proof |
| Definition 5.6 | `def:simcdp` | `A:def:simcdp` | D.27, p.24 | kept: statement |
| Lemma 5.7 | `lem:sim2ind` | `A:lem:sim2ind` | D.28, p.24 | kept: statement + proof |
| Lemma 5.8 | `lem:simcomp` | `A:lem:simcomp` | D.29, p.25 | kept: statement + proof |
| Assumption 5.9 | `as:rlweu` | `A:as:rlweu` | D.30, p.25 | kept: statement |
| Assumption 5.10 | `as:rlweO` | `A:as:rlweO` | D.31, p.25 | kept: statement |
| Theorem 5.11 | `thm:output` | `A:thm:output` | D.32, p.25 | kept: statement + proof |
| Definition 5.14 | `def:budget` | `A:def:budget` | D.5.1, p.25 | condensed: label kept on the surviving text |
| Lemma 5.15 | `lem:idealsampler` | `A:lem:idealsampler` | D.5.1, p.25 | condensed: label kept on the surviving text |
| Lemma 5.16 | `lem:coupling` | `A:lem:coupling` | D.5.1, p.25 | condensed: label kept on the surviving text |
| Lemma 5.17 | `lem:budgetfail` | `A:lem:budgetfail` | D.5.1, p.25 | condensed: label kept on the surviving text |
| Assumption 5.18 | `as:W` | `A:as:W` | D.5.1, p.25 | condensed: label kept on the surviving text |
| Lemma 5.19 | `lem:sampletrace` | `A:lem:sampletrace` | D.5.1, p.25 | condensed: label kept on the surviving text |
| Lemma 5.20 | `lem:releasetiming` | `A:lem:releasetiming` | D.5.1, p.26 | condensed: label kept on the surviving text |
| Corollary 5.21 | `cor:timing` | `A:cor:timing` | D.33, p.26 | kept: statement + proof |
| Remark 5.24 | `rem:Wstatus` | `A:rem:Wstatus` | D.5.1, p.26 | condensed: label kept on the surviving text |
| Assumption 6.1 | `as:G1` | `A:as:G1` | D.34, p.26 | kept: statement |
| Theorem 6.2 | `thm:G1` | `A:thm:G1` | D.35, p.26 | kept: statement + proof |
| Corollary 6.3 | `cor:G2` | `A:cor:G2` | D.36, p.26 | kept: statement + proof |
| Assumption 7.1 | `as:cdh` | `A:as:cdh` | D.37, p.26 | kept: statement |
| Lemma 7.2 | `lem:keyed` | `A:lem:keyed` | D.38, p.26 | kept: statement + proof |
| Theorem 7.3 | `thm:G4` | `A:thm:G4` | D.39, p.26 | kept: statement + proof |
| Lemma 7.5 | `lem:cuckoo` | `A:lem:cuckoo` | D.40, p.27 | kept: statement + proof |
| Proposition 7.7 | `prop:bpsi` | `A:prop:bpsi` | D.41, p.27 | condensed: label kept on the surviving text |
| Corollary 7.8 | `cor:bpsi` | `A:cor:bpsi` | D.41, p.27 | condensed: label kept on the surviving text |
| Lemma 7.9 | `lem:ofhe-ops` | `A:lem:ofhe-ops` | D.41, p.27 | condensed: label kept on the surviving text |
| Proposition 7.10 | `prop:bpsi-ofhe` | `A:prop:bpsi-ofhe` | D.41, p.27 | condensed: label kept on the surviving text |
| Corollary 7.11 | `cor:bpsi-ofhe` | `A:cor:bpsi-ofhe` | D.41, p.27 | kept as Proposition (merged with 7.7–7.10, 7.12): statement with certified numbers; proof outline + pointer |
| Remark 7.12 | `rem:bpsi-status` | `A:rem:bpsi-status` | D.41, p.27 | condensed: label kept on the surviving text |
| Proposition 8.1 | `prop:wrap` | `A:prop:wrap` | D.42, p.27 | kept: statement + proof |
| Proposition 9.1 | `prop:calib` | `A:prop:calib` | D.43, p.27 | kept: statement + proof |
| Corollary 9.3 | `cor:secureDP` | `A:cor:secureDP` | D.9, p.27 | condensed: label kept on the surviving text |
| Proposition 9.5 | `prop:lower` | `A:prop:lower` | D.9, p.27 | condensed: label kept on the surviving text |

### docs/proofs/stats_proofs.tex + stats_s7_s10.tex (Part B)

| source | label | ported label | number, page | status |
|---|---|---|---|---|
| Assumption 2.1 | `ass:N` | `B:ass:N` | E.1, p.28 | kept: statement |
| Lemma 2.2 | `lem:S0` | `B:lem:S0` | E.2, p.28 | kept: statement + proof |
| Theorem 3.1 | `thm:S1` | `B:thm:S1` | C.1, p.17 | kept: statement + proof |
| Lemma 3.2 | `lem:triu` | `B:lem:triu` | C.2, p.18 | kept: statement + proof |
| Lemma 3.3 | `lem:red` | `B:lem:red` | C.3, p.18 | kept: statement + proof |
| Remark 3.4 | `rem:freeset` | `B:rem:freeset` | C.1, p.18 | condensed: label kept on the surviving text |
| Proposition 3.5 | `prop:dO1` | `B:prop:dO1` | C.4, p.19 | kept: statement + proof |
| Lemma 4.1 | `lem:S2` | `B:lem:S2` | E.3, p.28 | kept: statement + proof |
| Remark 4.2 | `rem:S2open` | `B:rem:S2open` | E.4, p.29 | kept: statement |
| Lemma 5.1 | `lem:S3` | `B:lem:S3` | E.5, p.29 | kept: statement + proof |
| Lemma 6.1 | `lem:S4` | `B:lem:S4` | E.6, p.29 | kept: statement + proof |
| Theorem 7.1 | `thm:S5a` | `B:thm:S5a` | E.7, p.29 | kept: statement + proof |
| Theorem 7.2 | `thm:S5b` | `B:thm:S5b` | E.8, p.30 | kept: statement + proof |
| Lemma 8.1 | `lem:S6` | `B:lem:S6` | E.6, p.30 | condensed: label kept on the surviving text |
| Proposition 9.1 | `prop:S7` | `B:prop:S7` | E.9, p.30 | kept: statement + proof |
| Proposition 10.1 | `prop:S8` | `B:prop:S8` | E.8, p.30 | condensed: label kept on the surviving text |
| Lemma 10.2 | `lem:S8bias` | `B:lem:S8bias` | E.8, p.30 | condensed: label kept on the surviving text |
| Remark 10.3 | `rem:S8open` | `B:rem:S8open` | E.8, p.30 | condensed: label kept on the surviving text |
| Theorem 10.4 | `thm:S8b` | `B:thm:S8b` | E.10, p.30 | kept: statement + proof |
| Corollary 10.5 | `cor:S8c` | `B:cor:S8c` | E.8, p.31 | condensed: label kept on the surviving text |
| Remark 10.6 | `rem:S8bnum` | `B:rem:S8bnum` | E.8, p.31 | condensed: label kept on the surviving text |
| Theorem 11.1 | `thm:S9` | `B:thm:S9` | E.11, p.31 | kept: statement + proof |
| Proposition 12.1 | `prop:S10a` | `B:prop:S10a` | E.10, p.31 | condensed: label kept on the surviving text |
| Proposition 12.2 | `prop:S10b` | `B:prop:S10b` | E.12, p.31 | kept: statement + proof |
| Theorem 12.3 | `thm:S10c` | `B:thm:S10c` | C.5, p.19 | kept: statement + proof |
| Lemma 12.4 | `lem:S10d` | `B:lem:S10d` | C.6, p.19 | kept: statement; proof outline + pointer to extended version |
| Lemma 12.5 | `lem:S10e` | `B:lem:S10e` | C.2, p.19 | condensed: label kept on the surviving text |

### docs/proofs/composition/composition_proof.tex (Part C)

| source | label | ported label | number, page | status |
|---|---|---|---|---|
| Definition 1.1 | `def:base` | `C:def:base` | F.1, p.32 | kept: statement |
| Definition 1.2 | `def:rundata` | `C:def:rundata` | F.2, p.32 | kept: statement |
| Lemma 1.3 | `lem:scopeadj` | `C:lem:scopeadj` | F.3, p.32 | kept: statement + proof |
| Definition 1.4 | `def:request` | `C:def:request` | F.4, p.32 | kept: statement |
| Definition 1.5 | `def:ledger` | `C:def:ledger` | F.5, p.32 | kept: statement |
| Remark 1.6 | `rem:ledgerdiff` | `C:rem:ledgerdiff` | —, p.— | DROPPED |
| Definition 1.7 | `def:exp` | `C:def:exp` | F.6, p.32 | kept: statement |
| Definition 1.8 | `def:indmulti` | `C:def:indmulti` | F.7, p.32 | kept: statement |
| Assumption 1.9 | `as:all` | `C:as:all` | F.8, p.32 | kept: statement |
| Definition 2.1 | `def:div` | `C:def:div` | F.9, p.33 | kept: statement |
| Lemma 2.2 | `lem:post` | `C:lem:post` | F.10, p.33 | kept: statement + proof |
| Lemma 2.3 | `lem:conv` | `C:lem:conv` | F.11, p.33 | kept: statement + proof |
| Lemma 2.4 | `lem:shift` | `C:lem:shift` | F.12, p.33 | kept: statement + proof |
| Lemma 2.5 | `lem:sdsmudge` | `C:lem:sdsmudge` | F.13, p.33 | kept: statement + proof |
| Remark 2.6 | `rem:floor` | `C:rem:floor` | F.2, p.33 | condensed: label kept on the surviving text |
| Definition 3.1 | `def:process` | `C:def:process` | F.14, p.33 | kept: statement |
| Theorem 3.2 | `thm:filter` | `C:thm:filter` | F.15, p.33 | kept: statement + proof |
| Remark 3.3 | `rem:filterattr` | `C:rem:filterattr` | F.2, p.33 | condensed: label kept on the surviving text |
| Corollary 3.4 | `cor:steps` | `C:cor:steps` | F.16, p.33 | kept: statement + proof |
| Lemma 3.5 | `lem:sdhyb` | `C:lem:sdhyb` | F.17, p.33 | kept: statement + proof |
| Lemma 3.6 | `lem:hscomp` | `C:lem:hscomp` | F.18, p.33 | kept: statement + proof |
| Lemma 3.7 | `lem:adaptpar` | `C:lem:adaptpar` | F.19, p.33 | kept: statement + proof |
| Definition 4.1 | `def:ideal` | `C:def:ideal` | F.20, p.34 | kept: statement |
| Theorem 4.2 | `thm:main` | `C:thm:main` | F.21, p.34 | kept: statement + proof |
| Remark 4.3 | `rem:refunds` | `C:rem:refunds` | F.3, p.35 | condensed: label kept on the surviving text |
| Remark 4.4 | `rem:Nadaptive` | `C:rem:Nadaptive` | F.3, p.35 | condensed: label kept on the surviving text |
| Remark 4.5 | `rem:sketch` | `C:rem:sketch` | —, p.— | DROPPED |
| Lemma 4.6 | `lem:cutoff` | `C:lem:cutoff` | F.22, p.35 | kept: statement + proof |
| Lemma 5.1 | `lem:hssmudge` | `C:lem:hssmudge` | F.23, p.35 | kept: statement + proof |
| Theorem 5.2 | `thm:hs` | `C:thm:hs` | F.24, p.35 | kept: statement + proof |
| Definition 5.3 | `def:ledgerhs` | `C:def:ledgerhs` | F.25, p.35 | kept: statement |
| Corollary 5.4 | `cor:ledgerhs` | `C:cor:ledgerhs` | F.26, p.35 | kept: statement + proof |
| Proposition 5.5 | `prop:kappaL` | `C:prop:kappaL` | F.27, p.35 | kept: statement + proof |
| Remark 5.6 | `rem:runhs` | `C:rem:runhs` | —, p.— | DROPPED |
| Remark 5.7 | `rem:aggregated` | `C:rem:aggregated` | —, p.— | DROPPED |
| Remark 5.8 | `rem:deltaB` | `C:rem:deltaB` | —, p.— | DROPPED |
| Remark 5.9 | `rem:xiT` | `C:rem:xiT` | F.28, p.36 | kept: statement |
| Proposition 5.10 | `prop:committed` | `C:prop:committed` | F.29, p.36 | kept: statement + proof |
| Proposition 5.11 | `prop:Ncounter` | `C:prop:Ncounter` | F.30, p.36 | kept: statement + proof |

### paper/main.tex, appendix "Mechanism bias" (bias appendix)

| source | ported label | number, page | status |
|---|---|---|---|
| Theorem thm:bias | `G:thm:bias` | G.1, p.36 | kept: statement + proof |
| Theorem thm:ridge | `G:thm:ridge` | G.2, p.37 | kept: statement + proof |
| Proposition prop:shrink | `G:prop:shrink` | G.3, p.37 | kept: statement + proof |
| Remark rem:validity | `G:rem:validity` | G, p.36 | condensed: label kept on the surviving text |
| Proof of thm:bias (section app:proof) | `G:app:proof` | G, p.36 | kept: label on the proof of G:thm:bias |

Equation labels kept: B:eq:noisecov, B:eq:K, B:eq:F, B:eq:Gu, B:eq:freeid, C:eq:badev, C:eq:committed,
G:eq:noise_cov, G:eq:noise_structure, G:eq:event, G:eq:M, G:eq:bc. Dropped: B:eq:… none used elsewhere; the
tables B:tab:S1num, B:tab:S2num, B:tab:fixed, B:tab:sim, A:tab:btot, C:tab:hscheck, C:tab:kappaL were dropped
(numbers quoted in the text where an argument uses them). Source sections omitted: Part A `07_corrections`;
Part B "Summary", "Simulation of Algorithm 6", "Corrections to the specification", "Steps not made fully
rigorous" (its items remain as in-place `\status{…}` markers), "Scripts" (script paths kept in place);
Part C front matter, "Issues found in the paper's current text", and "What is used" (condensed to one paragraph).

## Two-column hygiene and length

- No overfull hbox > 5 pt from C–G (long displays split; C–G are typeset inside a group with `\sloppy` and
  `\emergencystretch=3em`).
- No undefined or multiply defined labels; all appendix labels defined once.
- Length: C starts on p. 17 (lower left column) and G ends on p. 37 (left column): about 20.0 pages;
  the whole paper is 38 pages.
