"""Whole error e_tot of single-key releases against the exactly computed centre f_s(D) (Definition def:centre of the
crypto proofs, docs/proofs/crypto/03a_error_model.tex):

    Zhat_s(D) = sum_{e in E_s} (q1 q2)^-1 Tr( sum_h m_{U_e,h} m_{V_e,h} ) m_{u_e},   f_s(D) = round(Zhat_s(D)),

with m_U = Ecd_{Omega_U}(R's vector chunk), m_V = Ecd_{Omega_V}(O's vector chunk), m_u = Ecd_{Omega_u}(one-hot mask)
the exact integer encodings the parties use (CKKSCore.encode_coeffs: the same Encoder::encode as encrypt_seeded and
encode_plain_v), Tr = sum_{k < N/2} psi_{5^k} (EvalSum), negacyclic products in exact integer arithmetic
(Kronecker substitution, gmpy2), and the division by q1 q2 and the rounding exact.

Each run is an in-process pipeline (tests/helpers.py Pipeline: R's fresh single key, seeded uploads, O's aggregation
with the parties' native and aggregate code, re-randomization under R's pk) with the noise off (eta = 0), so R's
decryption is v_s = f_s(D) + e_tot,s exactly (Proposition decomp).  Reported per release: log2 ||e_tot||_2 against
log2 B_tot (vfr/btot.py via Calibrate), the same before re-randomization (decryption of O's packed ciphertext:
e_tot without the fresh-encryption term T6), and the deterministic part ||f_s(D) - Ecd_{Omega_f}(z_s(D))||_2 that the
centring removes.  Design (PREREGISTRATION.md, "Also planned"): n_bar_O in {4096, 16384} x {synthetic population,
data at the clipping bounds} x 3 runs, both releases: 24 releases.

    python experiments/encrypted_v2/etot_measure.py [--reps 3]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from fractions import Fraction

import gmpy2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'implementation'))
sys.path.insert(0, os.path.join(ROOT, 'implementation', 'tests'))
from helpers import Pipeline, tau_vectors, true_entries  # noqa: E402
from vfr import aggregate as AG  # noqa: E402
from vfr import common as C  # noqa: E402
from vfr import data, dp  # noqa: E402

OUT = os.path.join(ROOT, 'reports', 'encrypted_v2', 'etot_singlekey.json')
SIZES = {4096: dict(n_scope=3500, n_R=500, n=300, n_R_max=600),
         16384: dict(n_scope=14000, n_R=2500, n=2000, n_R_max=3000)}


# ------------------------------------------------------------------------------------------- exact ring arithmetic
def negmul(a, b, N):
    """Exact product of two integer polynomials modulo X^N + 1 (lists of Python ints)."""
    A = max(abs(x) for x in a) or 1
    B = max(abs(x) for x in b) or 1
    lgM = (N * A * B).bit_length() + 2              # |true coefficient| < M/4, M = 2^lgM
    M = 1 << lgM
    kb = -(-(2 * lgM + N.bit_length() + 1) // 8)    # bytes per packed coefficient: N M^2 < 2^(8 kb)
    mk = M - 1
    pa = int.from_bytes(b''.join((x & mk).to_bytes(kb, 'little') for x in a), 'little')
    pb_ = int.from_bytes(b''.join((x & mk).to_bytes(kb, 'little') for x in b), 'little')
    prod = int(gmpy2.mpz(pa) * gmpy2.mpz(pb_))
    raw = prod.to_bytes(kb * 2 * N, 'little')
    half = M >> 1
    c = []
    for n in range(2 * N - 1):
        x = int.from_bytes(raw[n * kb:(n + 1) * kb], 'little') & mk
        c.append(x - M if x >= half else x)
    c.append(0)
    return [c[n] - c[n + N] for n in range(N)]


def automorphism(a, g, N):
    out = [0] * N
    for n, x in enumerate(a):
        j = (g * n) % (2 * N)
        if j < N:
            out[j] += x
        else:
            out[j - N] -= x
    return out


def trace(a, N):
    """Tr = sum_{k < N/2} psi_{5^k}, by doubling with the EvalSum indices 5^(2^i) mod 2N."""
    x = list(a)
    for i in range(int(math.log2(N // 2))):
        g = pow(5, 2 ** i, 2 * N)
        y = automorphism(x, g, N)
        x = [p + q for p, q in zip(x, y)]
    return x


def centre(pl, vecs, XO, yt, stage):
    """f_s(D) of Definition def:centre, exactly; also Zhat's rounding is exact (round half up)."""
    ck, cal = pl.ck, pl.cal
    N = ck.N
    Ns = N // 2
    m = -(-pl.ag.n_bar_O // Ns)
    qs = list(ck.qs)
    q12 = int(qs[2]) * int(qs[3])
    OmU, OmV, Omu = C.dd(cal['Omega_U']), C.dd(cal['Omega_V']), C.dd(cal['Omega_u'])
    num = [0] * N
    for e in C.release_entries(pl.ents, stage):
        V = AG.v_vector(e['V'], XO, yt)
        acc = [0] * N
        for h in range(m):
            su = np.zeros(Ns)
            sv = np.zeros(Ns)
            cu = vecs[e['U'], h * Ns:(h + 1) * Ns]
            cv = V[h * Ns:(h + 1) * Ns]
            su[:len(cu)] = cu
            sv[:len(cv)] = cv
            mU = [int(x) for x in ck.encode_coeffs(su, OmU)]
            mV = [int(x) for x in ck.encode_coeffs(sv, OmV)]
            acc = [p + q for p, q in zip(acc, negmul(mU, mV, N))]
        T = trace(acc, N)
        u = np.zeros(Ns)
        u[e['slot']] = 1.0
        mu = [int(x) for x in ck.encode_coeffs(u, Omu)]
        num = [p + q for p, q in zip(num, negmul(T, mu, N))]
    return [(2 * x + q12) // (2 * q12) for x in num]


def l2(v):
    return math.sqrt(sum(float(x) * float(x) for x in v))


# ------------------------------------------------------------------------------------------- data
def make_data(n_bar, kind, seed):
    s = SIZES[n_bar]
    dR_, dO_, truth, b = data.synthetic(n_bar, s['n_scope'], s['n_R'], s['n'], seed=seed)
    if kind == 'bounds':                              # every row at its clipping bound, y = +-B_y
        rng = np.random.default_rng(seed + 1000)
        XR = rng.standard_normal(np.shape(dR_['X']))
        XR *= (math.sqrt(b['B_R'] ** 2 - 1) / np.linalg.norm(XR, axis=1))[:, None]
        XO = np.abs(rng.standard_normal(np.shape(dO_['X'])))       # same signs: large cross-products
        XO *= (b['B_O'] / np.linalg.norm(XO, axis=1))[:, None]
        XR = np.abs(XR)
        y = b['B_y'] * np.ones(len(dO_['y']))
        dR_ = dict(dR_, X=XR)
        dO_ = dict(dO_, X=XO, y=y)
    ag = dp.Agreement(n_R_max=s['n_R_max'], n_bar_O=n_bar, d_R=4, d_O=6, **b)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_bar)[:len(dO_['ids'])] + 1
    tau = {i: int(p) for i, p in zip(dO_['ids'], perm)}
    vecs, XOt, yt = tau_vectors(dR_, dO_, tau, ag)
    ps = data.plaintext_stats(dR_, dO_, b['B_R'], b['B_O'], b['B_y'])
    return ag, vecs, XOt, yt, ps


def one_run(n_bar, kind, rep):
    seed = 100 * rep + (1 if kind == 'bounds' else 0) + (7 if n_bar == 16384 else 0)
    ag, vecs, XO, yt, ps = make_data(n_bar, kind, seed)
    t0 = time.time()
    pl = Pipeline(ag, C.CKKSParams(), vecs, XO, yt)
    tru = true_entries(ps['G'], ps['c'], ps['yy'], ag.d_R, ag.d_O)
    rows = []
    for s in pl.stages:
        _, _, v = pl.release(s, debug_no_dp=True)
        hi, lo = pl.ck._test_decrypt(pl.Ms[s], pl.sk, 2)          # before re-randomization (no T6)
        v0 = [(int(a) << 64) + int(b) for a, b in zip(hi, lo)]
        f = centre(pl, vecs, XO, yt, s)
        e = [int(x) - y for x, y in zip(v, f)]
        e0 = [x - y for x, y in zip(v0, f)]
        zz = np.zeros(pl.ck.N // 2)
        for ent in C.release_entries(pl.ents, s):
            zz[ent['slot']] = tru[ent['name']]
        ecd = [int(x) for x in pl.ck.encode_coeffs(zz, pl.Omf_dd)]
        Bt = pl.cal['releases'][str(s)]['B_tot']
        r = dict(n_bar=n_bar, data=kind, rep=rep, seed=seed, stage=s, n=int(ps['n']),
                 log2_e_tot=math.log2(l2(e)), log2_e_tot_before_rerand=math.log2(l2(e0)),
                 log2_T6=math.log2(l2([x - y for x, y in zip(v, v0)])), log2_B_tot=math.log2(Bt),
                 margin_bits=math.log2(Bt) - math.log2(l2(e)), e_tot_linf=max(abs(x) for x in e),
                 log2_deterministic=math.log2(l2([x - y for x, y in zip(f, ecd)])),
                 log2_Omega_f=float(math.log2(pl.Omf)))
        rows.append(r)
        print(f"n_bar {n_bar} {kind} rep {rep} stage {s}: log2|e_tot| {r['log2_e_tot']:.2f} (before rerand "
              f"{r['log2_e_tot_before_rerand']:.2f}, T6 {r['log2_T6']:.2f}), B_tot 2^{r['log2_B_tot']:.2f}, margin "
              f"{r['margin_bits']:.2f} bits; deterministic 2^{r['log2_deterministic']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()
    import json
    rows = []
    for n_bar in (4096, 16384):
        for kind in ('synthetic', 'bounds'):
            for rep in range(a.reps):
                rows += one_run(n_bar, kind, rep)
                json.dump(dict(rows=rows), open(OUT, 'w'), indent=1)
    mg = [r['margin_bits'] for r in rows]
    summ = dict(releases=len(rows), log2_e_tot=(min(r['log2_e_tot'] for r in rows), max(r['log2_e_tot'] for r in rows)),
                margin_bits=(min(mg), max(mg)), margin_mean=float(np.mean(mg)), margin_sd=float(np.std(mg, ddof=1)),
                log2_B_tot=(min(r['log2_B_tot'] for r in rows), max(r['log2_B_tot'] for r in rows)),
                log2_deterministic=(min(r['log2_deterministic'] for r in rows), max(r['log2_deterministic'] for r in rows)),
                log2_T6=(min(r['log2_T6'] for r in rows), max(r['log2_T6'] for r in rows)),
                max_increase_from_T6_bits=max(r['log2_e_tot'] - r['log2_e_tot_before_rerand'] for r in rows))
    note = ("Agreements: vfr.dp.Agreement defaults (previous evaluation setting, eps_run 1, delta 1e-9, kappa auto), "
            "n_R^max 600 (4,096 rows) and 3,000 (16,384 rows), simulation-population bounds; not the replication's "
            "settings (B_tot depends on the circuit, the bounds and n_bar_O, not on eps or the setting). 'bounds' data: "
            "every row at its clipping norm with nonnegative coordinates and y = +B_y, which makes all cross-products "
            "large but is not literally the worst case of the error bound.")
    json.dump(dict(note=note, summary=summ, rows=rows), open(OUT, 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
