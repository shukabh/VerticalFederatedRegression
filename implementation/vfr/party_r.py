"""Party R (researcher): holds the cohort (ids, X_R) and receives the output.

Phases: verify O's public parameters (recomputes Calibrate), key generation (R alone holds the CKKS secret s and
sends O its public key and rotation keys; DEVIATIONS A27), Link (padded OPRF queries, labeled PSI under its own BFV
key, I and pi, exact local A), Upload (seeded symmetric encryption under s of b and xdot in tau-order), Release
decryption (v = c0 + c1 s of the release ciphertext (c0' + eta, c1'), decode with the exact final scale), Solve and
infer (Algorithm 6).  With Agreement.releases = 'one' there is no stage-1 release: the stage-1 rule, the gate
and the inference all use the one release (ONE_RELEASE.md).  R never sends anything that depends on s other than its public key, rotation keys and its
encrypted upload.
"""
from __future__ import annotations

import math
import os
import time
from fractions import Fraction

import numpy as np

from . import common as C
from . import dp, oprf, psi, solve
from .wire import Channel, Transcript


class ReleaseRefused(RuntimeError):
    """O refused a release: its computation overran the agreed release deadline (Agreement.release_pad), or the
    budgeted sampler's fixed work budget did not suffice (probability at most Agreement.sampler_xi, charged)."""


def round_published(x, sigma: float, digits: int = 2):
    """Publishing guidance (paper, Algorithm 5 and the remark on publishing): before R publishes any decoded value
    Dcd(v) of a release with slot-domain noise s.d. sigma, it rounds the value to a fixed precision relative to
    sigma, here to a multiple of 10^(floor(log10 sigma) - digits), i.e. `digits` decimal digits below the leading
    digit of sigma.  Rounding is post-processing and costs no budget.  R never publishes the raw slot vectors
    (out['decoded']) or v itself.  Works on scalars and arrays; returns floats."""
    if not (sigma > 0 and math.isfinite(sigma)):
        raise ValueError('sigma must be positive and finite')
    if digits < 0:
        raise ValueError('digits must be non-negative')
    e = math.floor(math.log10(sigma)) - int(digits)
    step = 10.0 ** e
    r = np.round(np.asarray(x, dtype=float) / step) * step
    return float(r) if np.ndim(r) == 0 else r


def run_R(sock, ag: dp.Agreement, cp: C.CKKSParams, data: dict, opts: dict):
    """R's side of one run.  The returned dict holds local values only: in particular out['decoded'] holds the
    full decoded slot vectors, which must not be published as such (use round_published on any decoded value
    that is published).  Units of y (Agreement.rescale_y, the default): the releases (rel2, c2, yy, decoded) carry the
    response rescaled by the public a = out['y_scale'] (dp.y_scale), and out['result'] (estimate, intervals, bounds)
    is in the ORIGINAL units of y (solve.unscale_y)."""
    tr = Transcript('R', keep_raw=opts.get('keep_raw', False))
    ch = Channel(sock, tr)
    T = {}
    MK = []
    C.mark(MK, 'start')
    if 'threads' in opts:
        from . import vfr_native as vn
        vn.set_threads(int(opts['threads']))
    nprng = np.random.default_rng()                     # cuckoo-hashing kicks

    # ------------------------------------------------------------------ Phase 0: verify public parameters
    t0 = time.time()
    mtype, pub, _ = ch.recv()
    if mtype == 'refuse':
        return dict(refused=pub['reason'], transcript=tr.records)
    if mtype != 'public_params':
        raise RuntimeError(mtype)
    a2 = pub['agreement']
    for f in ('n_R_max', 'n_bar_O', 'd_R', 'd_O', 'B_R', 'B_O', 'B_y', 'eps_run', 'delta_run', 'f1', 'f_y', 'kappa',
              'zeta', 'kappa_min', 'delta_B', 't_eta', 'lambda_sec', 'ledger_eps', 'ledger_delta', 'ledger_zeta',
              'ledger_mode', 'ledger_xi', 'ledger_delta_prime', 'variant', 'theta_star', 'kappa_Psi', 'alpha',
              'alpha_L', 'alpha_U', 'r1_mode', 'sigma_bar2', 'releases', 'rescale_y',
              'intervals', 'release_pad', 'release_pad_margin', 'sampler_xi', 'key_proof'):
        if a2[f] != getattr(ag, f):
            raise RuntimeError(f'agreement mismatch on {f}')
    a_L, a_U, _ = dp.alpha_split(ag)                    # validates the statistical setting
    if ag.r1_mode == 'exact':                           # public: (d_A, d_O, alpha_L) only; cached on disk
        solve.r1_quantile_exact(ag.d_R + 1, ag.d_O, a_L)
    ck = C.make_ckks(cp)
    if [int(q) for q in ck.qs] != pub['qs'] or [int(p) for p in ck.ps] != pub['ps']:
        raise RuntimeError('CKKS moduli differ')
    qs = list(ck.qs)
    q0, q1, q2 = qs[0] * qs[1], qs[2], qs[3]
    cal = dp.calibrate(ag, ck.N, q1, q2, q0, C.gadget_constants(ck))       # data independent: recompute
    for s, rel in cal['releases'].items():
        if rel['sigma_c2'] != pub['calibration']['releases'][s]['sigma_c2']:
            raise RuntimeError('calibration mismatch')
        if rel['sampler'] != pub['calibration']['releases'][s]['sampler']:   # the public work budget (A24)
            raise RuntimeError('sampler budget mismatch')
    pc = pub['calibration']
    if set(cal['releases']) != set(pc['releases']) or cal['n_rel'] != pc['n_rel'] \
            or cal.get('releases_schedule') != pc.get('releases_schedule') \
            or set(cal['ledger_cost']) != set(pc['ledger_cost']) \
            or any(not math.isclose(cal['ledger_cost'][k], pc['ledger_cost'][k], rel_tol=1e-12, abs_tol=0.0)
                   for k in cal['ledger_cost']):
        # the releases, n_rel and the charge follow the schedule (the charge to a relative 1e-12: it comes from
        # numerical minimizations that may differ by an ulp between builds)
        raise RuntimeError('release schedule mismatch')
    if cal['Omega_V'] != pub['Omega_V']:
        raise RuntimeError('scale mismatch')
    joint = cal['joint']
    one = ag.releases == 'one'
    # exact final scale Omega_f = Omega_U Omega_V Omega_u / (q1 q2)
    Omf = Fraction(cal['Omega_U']) * Fraction(pub['Omega_V']) * Fraction(cal['Omega_u']) / (q1 * q2)
    Omf_dd = C.dd(Omf)
    pp = psi.PSIParams(**{k: v for k, v in pub['psi'].items()})
    D, alpha, W = pub['psi_sizes']['D'], pub['psi_sizes']['alpha'], pub['psi_sizes']['W']
    psi_check = pp.check(ag.n_bar_O, ag.n_R_max)       # public: recompute the failure bounds and the sizes
    if not psi_check['ok']:
        raise RuntimeError('PSI parameters do not meet their requirements: ' + '; '.join(psi_check['reasons']))
    if (D, alpha, W) != (*pp.sizes(ag.n_bar_O)[:2], pp.windows(D)) or pub['psi_sizes']['tables'] != psi_check['tables']:
        raise RuntimeError('PSI sizes differ from the public parameters')
    T['setup_verify'] = time.time() - t0
    C.mark(MK, 'setup')

    # single-key CKKS: R samples s and sends (seed, p0, rotation keys); the uniform parts a expand from the seed
    t0 = time.time()
    sk = ck.sample_secret()
    seed_O = bytes.fromhex(pub['key_seed_O'])
    seed_R = os.urandom(32)
    key_seed = C.key_seed(seed_O, seed_R)               # neither party chooses the a's alone
    p0 = ck.pk_gen(sk, key_seed)
    rk = ck.rotkey_gen(sk, key_seed)
    ch.send('keygen_R', blobs={'seed_R': seed_R, 'p0': p0, 'rotkey_b': rk})
    if ag.key_proof:                             # optional hook: prove R's key material well formed (zk/)
        from zk import hooks as ZH
        zres = ZH.r_prove_keys(ch, ck, cp, key_seed, sk, p0, rk)
        T['zk_keys_R'] = zres.get('t_total')
        if not zres.get('accepted'):
            return dict(refused=zres.get('reason'), transcript=tr.records, timings=T)
    T['keygen_R'] = time.time() - t0
    C.mark(MK, 'keygen')

    # ------------------------------------------------------------------ Phase 1: link
    t0 = time.time()
    ids = [str(i) for i in data['ids']]
    XR = np.asarray(data['X'], float).reshape(len(ids), ag.d_R)
    if len(ids) > ag.n_R_max:
        raise ValueError('cohort larger than n_R_max')
    padded = ids + ['rdummy:' + os.urandom(16).hex() for _ in range(ag.n_R_max - len(ids))]
    blinds, alphas = zip(*(oprf.blind(i.encode()) for i in padded))
    ch.send('oprf_request', blobs={'blinded': b''.join(alphas)})
    _, _, ob = ch.recv('oprf_response')
    ev = ob['evaluated']
    outs = [oprf.finalize(padded[i].encode(), blinds[i], ev[32 * i:32 * i + 32]) for i in range(len(padded))]
    T['psi_oprf'] = time.time() - t0
    C.mark(MK, 'oprf')

    t0 = time.time()
    from . import vfr_native as vn
    bf = vn.BFVCore(int(math.log2(pp.N_B)), pp.t, pp.bfv_depth, True)
    bkeys = bf.keygen()
    pkb, rkb = bf.public_bytes(bkeys)
    ch.send('psi_keys', blobs={'context': bf.context_bytes(), 'pk': pkb, 'rk': rkb})
    batches = psi.receiver_batches(outs, pp, nprng)
    found, amb, bad = {}, set(), set()
    psi_stats = dict(tables=len(batches), cuckoo_fallback=sum(b['fallback'] for b in batches))
    T['psi_query'] = 0.0
    T['psi_decode'] = 0.0
    nb, F = pp.n_bins, pp.felts
    for bi, bt_ in enumerate(batches):
        ta = time.time()
        wins = psi.window_values(bt_['query'], W, pp.t)
        ch.send('psi_query', meta=dict(batch=bi),
                blobs={f'w{i}_{f}': bf.encrypt_sym(bkeys, w[f * nb:(f + 1) * nb]) for i, w in enumerate(wins)
                       for f in range(F)})
        T['psi_query'] += time.time() - ta
        mt, rmeta, rb = ch.recv()
        if mt == 'refuse':                              # O's budgeted flooding sampler failed (DEVIATIONS A24)
            return dict(refused=rmeta.get('reason'), transcript=tr.records, timings=T)
        if mt != 'psi_response':
            raise RuntimeError(f'expected psi_response, got {mt}')
        ta = time.time()
        Sl = [np.concatenate([bf.decrypt(bkeys, rb[f'S{a}_{f}']) for f in range(F)]) for a in range(alpha)]
        Ql = [np.concatenate([bf.decrypt(bkeys, rb[f'Q{a}_{f}']) for f in range(F)]) for a in range(alpha)]
        f, am, bd = psi.receiver_decode(Sl, Ql, bt_['slot_item'], outs, pp.t, ag.n_bar_O, felts=F, n_bins=nb,
                                        stats=psi_stats)
        found.update(f)
        amb |= am
        bad |= bd
        T['psi_decode'] += time.time() - ta
    if amb or bad:
        raise RuntimeError(f'PSI produced ambiguous or invalid labels: {len(amb)} ambiguous, {len(bad)} invalid')
    psi.check_injective(found)
    I = sorted(i for i in found if i < len(ids))
    pi = {ids[i]: int(found[i]) for i in I}
    n = len(I)
    # xdot = (1, clip(x_R; sqrt(B_R^2 - 1)))
    lim = math.sqrt(ag.B_R ** 2 - 1)
    nr = np.linalg.norm(XR, axis=1)
    XRc = XR * np.minimum(1.0, lim / np.maximum(nr, 1e-300))[:, None]
    Xdot = np.hstack([np.ones((len(ids), 1)), XRc])
    A = Xdot[I].T @ Xdot[I]
    T['link_total_R'] = T['psi_oprf'] + T['psi_query'] + T['psi_decode']
    C.mark(MK, 'psi')

    # ------------------------------------------------------------------ Phase 2: upload
    t0 = time.time()
    Ns = ck.N // 2
    m = -(-ag.n_bar_O // Ns)
    vecs = np.zeros((ag.d_R + 2, ag.n_bar_O))
    for i in I:
        tpos = found[i] - 1
        vecs[0, tpos] = 1.0
        vecs[1:, tpos] = Xdot[i]
    OmU = C.dd(cal['Omega_U'])
    blobs = {}
    for v in range(ag.d_R + 2):
        for h in range(m):
            seg = np.zeros(Ns)
            chunk = vecs[v, h * Ns:(h + 1) * Ns]
            seg[:len(chunk)] = chunk
            seed = os.urandom(32)
            blobs[f'c0_{v}_{h}'] = ck.encrypt_seeded(sk, seg, OmU, seed)
            blobs[f'seed_{v}_{h}'] = seed
    T['upload_encrypt'] = time.time() - t0
    C.mark(MK, 'upload_encrypt')
    ch.send('upload', meta=dict(m=m, nvec=ag.d_R + 2), blobs=blobs)
    C.mark(MK, 'upload_sent')

    # ------------------------------------------------------------------ Phase 4/5: releases, solve, infer
    ents = C.entries(ag.d_R, ag.d_O, joint)
    sig = {s: cal['releases'][s]['sigma_slot'] for s in cal['releases']}

    def release(stage):
        tq = time.perf_counter()
        ch.send('release_request', meta=dict(stage=str(stage)))
        mt, rm, rb = ch.recv()
        T.setdefault('release_latency_R', {})[str(stage)] = time.perf_counter() - tq
        if mt == 'refuse':                              # deadline overrun or sampler budget failure (A24)
            raise ReleaseRefused(f"release {stage} refused by O: {rm.get('reason')}")
        if mt != 'release':
            raise RuntimeError(f'unexpected message {mt}')
        if ag.release_pad is not None and isinstance(ag.release_pad, (int, float)) and rm.get('deadline') != float(ag.release_pad):
            raise RuntimeError('release deadline differs from the agreement')
        ta = time.time()
        if set(rb) != {'c0', 'c1'}:
            raise RuntimeError('a release carries exactly one ciphertext (c0, c1)')
        hi, lo = ck.decrypt(rb['c0'], rb['c1'], sk)
        z = ck.decode_i128(hi, lo, Omf_dd)
        T.setdefault('release_R', {})[str(stage)] = time.time() - ta
        return {e['name']: float(z[e['slot']].real) for e in C.release_entries(ents, stage)}, z

    dO, dA = ag.d_O, ag.d_R + 1

    def unpack(vals):
        B = np.zeros((dO, dO))
        for j in range(dO):
            for k in range(j, dO):
                B[j, k] = vals[f'B_{j}{k}']
        Cm = np.array([[vals[f'C_{j}{k}'] for k in range(dO)] for j in range(dA)])
        return B, Cm

    extra = opts.get('test_request_stage')              # test only: request a release outside the schedule first
    if extra is not None:
        if os.environ.get('VFR_DEBUG_NO_DP') != '1':
            raise RuntimeError('test_request_stage requires VFR_DEBUG_NO_DP=1 (test-only path)')
        try:
            release(extra)
        except ReleaseRefused as e:
            return dict(refused=str(e), transcript=tr.records, timings=T)
    if not one:
        try:
            rel1, z1 = release(1)
        except ReleaseRefused as e:
            return dict(refused=str(e), transcript=tr.records, timings=T)
        B1, C1 = unpack(rel1)
        G1 = solve.assemble(A, B1, C1)
        s1 = solve.stage1_rule(G1, dA, sig['1'], sig['2'], a_L, ag.theta_star, ag.kappa_Psi, r1_mode=ag.r1_mode)
    try:
        rel2, z2 = release(2)
    except ReleaseRefused as e:
        return dict(refused=str(e), transcript=tr.records, timings=T)
    B2, C2 = unpack(rel2)
    if one:
        # one release (ONE_RELEASE.md): the stage-1 rule on THAT release with sigma_1 = sigma_2 = sigma_one, so the
        # threshold is sigma_one (2 theta* sqrt p + q), q the radius unit of the same (p, d_A, alpha_L); the B, C
        # noise of the one release has the masked structure of a stage-1 release, so q is r1_unit unchanged
        rel1, z1, G1 = None, None, None
        s1 = solve.stage1_rule(solve.assemble(A, B2, C2), dA, sig['2'], sig['2'], a_L, ag.theta_star, ag.kappa_Psi,
                               r1_mode=ag.r1_mode)
    cR = np.array([rel2[f'cR_{j}'] for j in range(dA)])
    cO = np.array([rel2[f'cO_{k}'] for k in range(dO)])
    if joint:
        yy2 = rel2['yy']
        sig_yy = sig['2']
        zy = None
    else:
        try:
            rely, zy = release('y')
        except ReleaseRefused as e:
            return dict(refused=str(e), transcript=tr.records, timings=T)
        yy2 = rely['yy']
        sig_yy = sig['y']
    ch.send('done')
    C.mark(MK, 'releases')
    G2 = solve.assemble(A, B2, C2)
    c2 = np.concatenate([cR, cO])
    t0 = time.time()
    res = None
    if n > G2.shape[0]:
        # the releases are in the units of the rescaled response y' = a y (rescale_y): infer with the bounds in those
        # units (scaled_agreement), then report in the original units of y (solve.unscale_y)
        ags = dp.scaled_agreement(ag)
        res = solve.stage2_infer(G2, c2, yy2, n, dA, s1, sig['2'], sig_yy, ags.B_y, ags.alpha, a_L, a_U,
                                 ags.B_beta_pub, np.random.default_rng(opts.get('solve_seed')), Bboot=opts.get('Bboot', 2000),
                                 truncate=True, antithetic=opts.get('antithetic', True), intervals=ags.intervals,
                                 sigma_bar2=dp.sigma_bar2_of(ags))
        res = solve.unscale_y(res, cal['y_scale'])
    if one and res is not None and not res.get('refused') and res.get('intervals'):
        res['interval_labels'] = solve.one_release_interval_labels(s1['lam'])
    T['solve'] = time.time() - t0
    C.mark(MK, 'solve')
    out = dict(I=[ids[i] for i in I], pi=pi, n=n, A=A, rel1=rel1, rel2=rel2, yy=yy2, G1=G1, G2=G2, c2=c2,
               stage1={k: v for k, v in s1.items()}, result=res, sigma=sig, Omega_f=float(Omf), releases=ag.releases,
               calibration=cal, timings=T, transcript=tr.records, summary=tr.summary(), joint=joint,
               y_scale=cal['y_scale'],
               psi_stats=psi_stats, psi_check=psi_check, marks=MK,
               decoded={'1': z1, '2': z2, 'y': zy})
    if opts.get('keep_raw'):
        out['raw'] = tr.raw
    return out
