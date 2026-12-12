#!/usr/bin/env python3
"""Mechanical first stage of porting the proof documents into the PoPETs appendices.

Run from anywhere:  python3 popets/appendix/port.py [--out DIR]

It copies line ranges of the source documents (docs/proofs/..., paper/main.tex),
demotes headings (each output file is one \\section), prefixes every \\label and
reference with the part's prefix (Part A -> A:, Part B -> B:, Part C -> C:, the
bias appendix of paper/main.tex -> G:), rewrites cross-document references of the
form "\\CP, Lemma~4.3" / "Part~A, Proposition~3.8" into \\ref's (using the numbering
of the sources' own builds, recorded in the *_NUM maps below), renames macros that
collide with popets/macros.tex, maps citation keys to the keys of paper/main.tex
(or to the new keys of appendix/refs_appendix.bib), and turns path-like \\texttt
arguments into breakable \\path's.

The output is the *starting point* of the hand-edited files C_sensitivity.tex ...
G_bias.tex; by default it is written to a scratch directory, not over them.
The hand edits that followed are listed in PORTING.md.
"""
import argparse
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
P = os.path.join(ROOT, 'docs', 'proofs')

# ---------------------------------------------------------------------------
# Numbering of the source builds: number -> label, per kind (from the .aux files
# of crypto_proofs.tex, stats_proofs.tex and composition_proof.tex).
A_NUM = """1.1 lem:parseval;1.2 lem:enc;1.3 rem:enc;1.4 lem:norms;1.5 lem:trace;1.6 lem:slotfun;
1.7 lem:mask;2.1 lem:gsum;2.2 lem:renyi;2.3 lem:smudge;2.4 cor:flood;2.5 rem:floor42;2.6 rem:smudge;
3.1 lem:proxy;3.2 lem:hkz;3.2 sec:model;3.3 cor:polyhkz;3.4 lem:randnorm;3.4 sec:bounds;3.5 lem:ks;
3.5 sec:numeric;3.6 lem:c1indep;3.6 sec:empirical;3.7 def:centre;3.8 prop:decomp;3.9 rem:centre;
3.10 lem:data;3.11 prop:terms;3.12 thm:O1;3.13 cor:sensZ;4.1 lem:gadget;4.2 rem:ofhecode;
4.3 lem:sensZdec;4.4 rem:sensZdecread;4.4 sec:ofhedgg;4.5 prop:offset;4.6 lem:ofhedgg;4.7 rem:ofhedgg;
4.8 rem:exacterr;5.2 lem:zcomp;5.3 prop:ideal;5.4 prop:conv;5.5 sec:timing;5.6 def:simcdp;
5.7 lem:sim2ind;5.8 lem:simcomp;5.9 as:rlweu;5.10 as:rlweO;5.11 thm:output;5.14 def:budget;
5.15 lem:idealsampler;5.16 lem:coupling;5.17 lem:budgetfail;5.18 as:W;5.19 lem:sampletrace;
5.20 lem:releasetiming;5.21 cor:timing;5.24 rem:Wstatus;6.1 as:G1;6.2 thm:G1;6.3 cor:G2;7.1 as:cdh;
7.2 lem:keyed;7.2 sec:bpsi-ofhe;7.3 thm:G4;7.5 lem:cuckoo;7.7 prop:bpsi;7.8 cor:bpsi;7.9 lem:ofhe-ops;
7.10 prop:bpsi-ofhe;7.11 cor:bpsi-ofhe;7.12 rem:bpsi-status;8.1 prop:wrap;9.1 prop:calib;
9.3 cor:secureDP;9.5 prop:lower"""
C_NUM = """1.1 def:base;1.2 def:rundata;1.3 lem:scopeadj;1.4 def:request;1.5 def:ledger;1.6 rem:ledgerdiff;
1.7 def:exp;1.8 def:indmulti;1.9 as:all;2.1 def:div;2.2 lem:post;2.3 lem:conv;2.4 lem:shift;
2.5 lem:sdsmudge;2.6 rem:floor;3.1 def:process;3.2 thm:filter;3.3 rem:filterattr;3.4 cor:steps;
3.5 lem:sdhyb;3.6 lem:hscomp;3.7 lem:adaptpar;4.1 def:ideal;4.2 thm:main;4.3 rem:refunds;
4.4 rem:Nadaptive;4.5 rem:sketch;4.6 lem:cutoff;5.1 lem:hssmudge;5.2 thm:hs;5.3 def:ledgerhs;
5.4 cor:ledgerhs;5.5 prop:kappaL;5.6 rem:runhs;5.7 rem:aggregated;5.8 rem:deltaB;5.9 rem:xiT;
5.10 prop:committed;5.11 prop:Ncounter"""
KIND = {'Lemma': 'lem', 'Lemmas': 'lem', 'Theorem': 'thm', 'Proposition': 'prop',
        'Corollary': 'cor', 'Definition': 'def', 'Remark': 'rem', 'Assumption': 'as',
        'Assumptions': 'as', 'Section': 'sec'}


def nummap(s):
    m = {}
    for item in s.replace('\n', '').split(';'):
        num, lab = item.split()
        m[(lab.split(':')[0], num)] = lab
    return m


NUMS = {'A': nummap(A_NUM), 'C': nummap(C_NUM)}

# ---------------------------------------------------------------------------
# Citation keys: source key -> key of paper/main.tex (popets/refs.bib) or of
# appendix/refs_appendix.bib.
CITE = {
    'HES': 'albrecht2018he', 'BS16': 'bun2016concentrated', 'CKS20': 'canonne2020discrete',
    'CHLR18': 'chen2018labeled', 'CLR17': 'chen2017fast', 'CKKS17': 'cheon2017homomorphic',
    'GNSJ24': 'guo2024key', 'LM21': 'li2021security', 'MPRV09': 'mironov2009computational',
    'MTBH21': 'mouchet2021multiparty', 'HPS19': 'halevi2019improved', 'KPZ21': 'kim2021revisiting',
    'HHKLS25': 'hwang2025insecurity', 'FZ21': 'feldman2021individual',
    'RRUV16': 'rogers2016odometers', 'WRRW23': 'whitehouse2023fully', 'AKK20': 'armstrong2020bias',
    # not in paper/main.tex: appendix/refs_appendix.bib
    'OpenFHE22': 'albadawi2022openfhe', 'CHKKS18': 'cheon2019full', 'HK20': 'han2020better',
    'HKZ12': 'hsu2012tail', 'MR07': 'micciancio2007worst', 'MW17': 'micciancio2017gaussian',
    'Anderson55': 'anderson1955integral', 'AK20': 'armstrong2020simple',
    'BvH16': 'bandeira2016sharp', 'BLM13': 'boucheron2013concentration',
    'Chatterjee05': 'chatterjee2005error', 'Danskin66': 'danskin1966theory',
    'Fernique75': 'fernique1975regularite', 'Hoeffding63': 'hoeffding1963probability',
    'Petrov75': 'petrov1975sums', 'Sudakov71': 'sudakov1971gaussian', 'TIS76': 'tsirelson1976norms',
    'Vershynin18': 'vershynin2018high',
}

# Macro renames (source name -> ported name), per part.  Names whose meaning or
# arity differs from popets/macros.tex, or between two source documents.
COMMON_RENAME = {'Rp': 'RpM', 'Op': 'OpM'}          # \mathsf{R} vs macros.tex \textsf{R}
RENAME = {'A': dict(COMMON_RENAME, Enc='EncA'),     # \Enc without argument vs \Enc{#1}
          'B': dict(COMMON_RENAME),
          'C': dict(COMMON_RENAME, bD='bDC'),       # \mathfrak D vs Part B's \mathbf D
          'G': {}}                                  # paper/main.tex: macros.tex itself

LEVELS = ['section', 'subsection', 'subsubsection', 'paragraph']


def demote(text, shift):
    def rep(m):
        lvl = LEVELS.index(m.group(1)) + shift
        star = m.group(2) or ''
        if lvl >= 3:
            return '\\paragraph'
        return '\\' + LEVELS[lvl] + star
    return re.sub(r'\\(section|subsection|subsubsection)(\*?)(?=[\[{])', rep, text)


def prefix_refs(text, pre):
    def rep(m):
        keys = ','.join(pre + ':' + k.strip() for k in m.group(2).split(','))
        return '\\%s{%s}' % (m.group(1), keys)
    return re.sub(r'\\(label|ref|eqref|cref|Cref|autoref|pageref|nameref)\{([^}]*)\}', rep, text)


def rename_macros(text, ren):
    for old, new in ren.items():
        text = re.sub(r'\\' + old + r'(?![A-Za-z])', '\\\\' + new, text)
    return text


def map_cites(text):
    def rep(m):
        keys = ','.join(CITE[k.strip()] for k in m.group(3).split(','))
        return '\\cite%s%s{%s}' % (m.group(1) or '', m.group(2) or '', keys)
    return re.sub(r'\\cite(\[[^\]]*\])?(\[[^\]]*\])?\{([^}]*)\}', rep, text)


def xdoc(text, marker_re, part):
    """'<marker>, Lemma~4.3' -> 'Lemma~\\ref{A:lem:...}' when the number is known."""
    def rep(m):
        kind, num = m.group(1), m.group(2)
        lab = NUMS[part].get((KIND[kind], num))
        if lab is None:
            return m.group(0)
        return '%s~\\ref{%s:%s}' % (kind, part, lab)
    return re.sub(marker_re + r'\s*(Lemmas?|Theorem|Proposition|Corollary|Definition|Remark|'
                  r'Assumptions?|Section)~(\d+\.\d+)(?![\d])', rep, text)


def paths(text):
    """\\texttt{dir/file\\_x.py} -> \\path{dir/file_x.py} (breakable in two columns)."""
    def rep(m):
        arg = m.group(1)
        if ('/' in arg or re.search(r'\.(py|json|txt|out|cpp|h|tex)\b', arg)) and '$' not in arg \
                and '\\' not in arg.replace('\\_', '').replace('\\{', '').replace('\\}', ''):
            return '\\path{%s}' % arg.replace('\\_', '_').replace('\\{', '{').replace('\\}', '}')
        return m.group(0)
    return re.sub(r'\\texttt\{((?:[^{}]|\{[^{}]*\})*)\}', rep, text)


def chunk(path, a, b, shift):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        lines = f.read().split('\n')
    return demote('\n'.join(lines[a - 1:b]), shift)


def port(part, pieces):
    # literal strings (headers written for the port) are inserted as they are;
    # every source chunk goes through the transformations below
    return '\n'.join(p if isinstance(p, str) else transform(part, chunk(*p)) for p in pieces)


def transform(part, text):
    pre = {'A': 'A', 'B': 'B', 'C': 'C', 'G': 'G'}[part]
    if part == 'C':
        text = xdoc(text, r'\\CP(?:\{\})?,', 'A')
    if part == 'B':
        text = xdoc(text, r'Part~A,', 'A')
    if part == 'A':
        text = xdoc(text, r'composition appendix,', 'C')
    text = prefix_refs(text, pre)
    # cross-part refs produced by xdoc carry their own prefix: undo the double prefix
    text = re.sub(r'\\ref\{%s:([ABC]):' % pre, r'\\ref{\1:', text)
    text = rename_macros(text, RENAME[part])
    text = map_cites(text)
    text = paths(text)
    return text


def crypto(n):
    return 'docs/proofs/crypto/%s.tex' % n


def nlines(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return len(f.read().split('\n'))


ST = 'docs/proofs/stats_proofs.tex'
S7 = 'docs/proofs/stats_s7_s10.tex'
CO = 'docs/proofs/composition/composition_proof.tex'
PA = 'paper/main.tex'

FILES = {
    'C_sensitivity.tex': ('B', [
        '\\section{Sensitivity}\\label{app:sensitivity}\n',
        (ST, 137, 147, 1),            # notation paragraph
        (ST, 191, 369, 1),            # Proposition S1
        '\\subsection{Full-record sensitivity}\\label{B:sec:fullrecord}\n',
        (S7, 185, 275, 1),            # S10c, S10d, S10e
    ]),
    'D_crypto.tex': ('A', [
        '\\section{Cryptographic and privacy proofs}\\label{app:crypto}\n',
    ] + [(crypto(n), 1, nlines(crypto(n)), 1) for n in (
        '01_encoding', '02_smudging', '03a_error_model', '03b_error_bound', '03c_general',
        '04a_dp_tools', '04b_output_privacy', '04c_release_timing', '05_input_cohort',
        '05b_disclosure', '06_correctness', '06b_calibrate')]),
    'E_statistics.tex': ('B', [
        '\\section{Statistical proofs}\\label{app:statistics}\n',
        '\\subsection{The noise model}\\label{B:sec:setting}\n',
        (ST, 149, 189, 1),            # masked noise model, Assumption N, Lemma S0
        (ST, 371, 634, 1),            # S2--S6
        (S7, 5, 184, 1),              # S7, S8, S9, S10a, S10b
        (ST, 639, 665, 1),            # simulation of Algorithm 6
        (ST, 729, 747, 1),            # steps not made fully rigorous; scripts
    ]),
    'F_composition.tex': ('C', [
        '\\section{Composition across runs}\\label{app:composition}\n',
        (CO, 96, 846, 1),
        (CO, 864, 902, 1),            # what is used and what is proved here
    ]),
    'G_bias.tex': ('G', [
        '\\section{Mechanism bias and the optional correction}\\label{app:bias}\n',
        (PA, 2242, 2352, 0),          # mechanism bias and the optional correction
        (PA, 2353, 2405, 1),          # proof of Theorem thm:bias
    ]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/vfr_port')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, (part, pieces) in FILES.items():
        text = port(part, pieces)
        with open(os.path.join(args.out, name), 'w', encoding='utf-8') as f:
            f.write('%% Ported mechanically by appendix/port.py, then edited by hand.\n' + text + '\n')
        print(name, len(text))


if __name__ == '__main__':
    main()
