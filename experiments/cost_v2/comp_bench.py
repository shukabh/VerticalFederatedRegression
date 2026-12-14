"""Component measurement of every phase at register sizes where an end-to-end run does not fit in memory
(n_bar_O = 4M and 10^7 on this 15 GB machine), and at 1M / 2M to validate it against the end-to-end runs.

ONE process executes both parties' library calls in the protocol's order, with the same functions, arguments and
thread settings as vfr/party_o.py and vfr/party_r.py (4 OpenMP threads, 4 parallel aggregation entries), but
without the socket: R's messages are handed to O's functions in memory, and R's upload is streamed chunk by chunk
(each seeded ciphertext is loaded by O right after R makes it and R's copy is dropped), so neither the wire frames
nor R's copy of the upload are held.  What is measured per phase: wall time, process CPU time, and peak RSS of this
process at the end of the phase.  What is NOT measured here: the transport, the overlap of the two parties, and the
memory of an end-to-end run (two processes holding their own copies; see the end-to-end runs and the fitted memory
model).  Bytes on the wire are computed from the sizes of the objects that would be sent (they equal the end-to-end
transcripts at 1M and 2M, checked in the report).

O's aggregation runs 4 parallel entry workers x 4 OpenMP threads here, as in the end-to-end runs.

This is a measurement of the protocol's computation at these sizes, not an end-to-end run, and is labelled as such.

    python experiments/cost_v2/comp_bench.py --n_scope 10000000 --rep 0
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccommon as cc  # noqa: E402

os.environ.setdefault('OMP_NUM_THREADS', str(cc.THREADS))


def rss_MB():
    return cc.vm_hwm_kb() / 1024.0          # own peak (VmHWM), as the end-to-end runs


def cur_rss_MB():
    with open('/proc/self/status') as fh:
        for line in fh:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    return None


class Phases:
    def __init__(self):
        self.rec = {}
        self.t = None

    def start(self):
        self.t = (time.time(), time.process_time())

    def stop(self, name, **extra):
        w, c = time.time() - self.t[0], time.process_time() - self.t[1]
        r = self.rec.setdefault(name, dict(wall=0.0, cpu=0.0))
        r['wall'] += w
        r['cpu'] += c
        r['peak_rss_MB'] = rss_MB()
        r['rss_MB'] = cur_rss_MB()
        r.update(extra)
        self.start()


def run(n_scope, n_R_max, n_cohort, n, seed, rep):
    from vfr import aggregate as AG
    from vfr import common as C
    from vfr import dp, oprf, psi
    from vfr import sampler as S
    from vfr import vfr_native as vn
    from vfr.party_o import _shuffle, _clip_rows
    vn.set_threads(cc.THREADS)
    T = Phases()
    out = dict(n_scope=n_scope, n_bar_O=cc.n_bar(n_scope), n_R_max=n_R_max, n_cohort=n_cohort, n=n, rep=rep,
               stamp=time.strftime('%Y-%m-%d %H:%M:%S'), git_head=cc.git_head(),
               code_version=cc.code_version())
    load_before, waited = cc.cooldown()
    out.update(load_before=load_before, cooldown_s=waited)
    busy0, cpu0, t_all = cc.proc_stat_busy(), cc.self_cpu(), time.time()
    # ---------------------------------------------------------------- data (not timed as a phase)
    t0 = time.time()
    built = cc.build(dict(id='comp', data='paper', n_scope=n_scope, n_cohort=n_cohort, n=n, n_R_max=n_R_max,
                          seed=seed, setting='I'))
    ag, dR, dO = built['ag'], built['data_R'], built['data_O']
    out['data_build_s'] = time.time() - t0
    out['rss_after_data_MB'] = cur_rss_MB()
    cp = C.CKKSParams()
    ck = C.make_ckks(cp)
    qs = list(ck.qs)
    q0, q1, q2 = qs[0] * qs[1], qs[2], qs[3]
    rng = S.CSPRNG()
    T.start()
    # ---------------------------------------------------------------- O setup (as run_O)
    ids = [str(i) for i in dO['ids']]
    X = _clip_rows(np.asarray(dO['X'], float).reshape(len(ids), ag.d_O), ag.B_O)
    y = np.clip(np.asarray(dO['y'], float), -ag.B_y, ag.B_y)
    n_dummy = ag.n_bar_O - len(ids)
    all_ids = ids + ['dummy:' + os.urandom(16).hex() for _ in range(n_dummy)]
    Xall = np.vstack([X, np.zeros((n_dummy, ag.d_O))])
    yall = np.concatenate([y, np.zeros(n_dummy)])
    tau = _shuffle(ag.n_bar_O, rng)
    gadget = C.gadget_constants(ck)
    cal = dp.calibrate(ag, ck.N, q1, q2, q0, gadget)
    pp = psi.PSIParams()
    local_moduli = vn.BFVCore(int(math.log2(pp.N_B)), pp.t, pp.bfv_depth, True).moduli()
    psi_check = pp.check(ag.n_bar_O, ag.n_R_max, moduli=local_moduli)
    assert psi_check['ok']
    D, alpha, _ = pp.sizes(ag.n_bar_O)
    W = pp.windows(D)
    n_tables = psi_check['tables']
    T.stop('O.setup', D=D, alpha=alpha, W=W, tables=n_tables)
    truth = built['truth']['matched']                  # positions of the matched rows, for the correctness check
    pos_true = {i: tau[j] for j, i in enumerate(ids) if i in truth}
    rids = [str(i) for i in dR['ids']]
    XR = np.asarray(dR['X'], float).reshape(len(rids), ag.d_R)
    del built, dO, dR, X, y                            # free the generated data after O's setup (amendment)
    gc.collect()
    T.start()                                          # (not timed)
    # ---------------------------------------------------------------- keys
    sk = ck.sample_secret()
    seed_O, seed_R = os.urandom(32), os.urandom(32)
    key_seed = C.key_seed(seed_O, seed_R)
    p0 = ck.pk_gen(sk, key_seed)
    rk = ck.rotkey_gen(sk, key_seed)
    key_bytes = len(seed_R) + np.asarray(p0).nbytes + np.asarray(rk).nbytes
    T.stop('R.keygen', bytes=key_bytes)
    pk = ck.load_pk(p0, key_seed)
    km = ck.load_rotkeys(rk, key_seed)
    T.stop('O.keygen')
    # ---------------------------------------------------------------- O: OPRF over the register, PSI preprocessing
    k = oprf.keygen()
    outs_O = oprf.evaluate_batch(k, [i.encode() for i in all_ids], cc.THREADS)
    del all_ids, ids
    gc.collect()
    T.stop('O.oprf_self')
    tables = psi.sender_tables(outs_O, tau, pp, ag.n_bar_O)
    del outs_O
    gc.collect()
    T.stop('O.psi_preprocess', t_bin=tables['t_bin'], t_polys=tables['t_polys'], max_load=tables['max_load'])
    # ---------------------------------------------------------------- R: OPRF queries; O answers
    padded = rids + ['rdummy:' + os.urandom(16).hex() for _ in range(ag.n_R_max - len(rids))]
    blinds, alphas = zip(*(oprf.blind(i.encode()) for i in padded))
    blinded = b''.join(alphas)
    T.stop('R.oprf_blind')
    ev = oprf.blind_evaluate_batch(k, blinded, cc.THREADS)
    T.stop('O.oprf_requests')
    outs = [oprf.finalize(padded[i].encode(), blinds[i], ev[32 * i:32 * i + 32]) for i in range(len(padded))]
    T.stop('R.oprf_finalize')
    oprf_bytes = len(blinded) + len(ev)
    # ---------------------------------------------------------------- PSI (R's BFV key; per table: query, eval, sanitize, decode)
    nprng = np.random.default_rng()
    bf = vn.BFVCore(int(math.log2(pp.N_B)), pp.t, pp.bfv_depth, True)
    bkeys = bf.keygen()
    pkb, rkb = bf.public_bytes(bkeys)
    ctxb = bf.context_bytes()
    batches = psi.receiver_batches(outs, pp, nprng)
    T.stop('R.psi_keys_cuckoo')
    psi_bytes = len(ctxb) + len(pkb) + len(rkb)
    bo = vn.BFVCore(ctxb)
    bo.load_public(pkb, rkb)
    keep = bo.moduli()[:pp.reply_towers]
    flood2 = pp.flood_sigma2()
    T.stop('O.psi_load_keys')
    nb, F = pp.n_bins, pp.felts
    found, amb, bad = {}, set(), set()
    psi_stats = dict(tables=len(batches))
    for bi, bt_ in enumerate(batches):
        wins = psi.window_values(bt_['query'], W, pp.t)
        qb = {f'w{i}_{f}': bf.encrypt_sym(bkeys, w[f * nb:(f + 1) * nb]) for i, w in enumerate(wins) for f in range(F)}
        psi_bytes += sum(np.asarray(v).nbytes if not isinstance(v, (bytes, bytearray)) else len(v) for v in qb.values())
        T.stop('R.psi_query')
        ta = time.time()
        layers = psi.masked_layers(tables['Pc'], tables['Lc'], rng, pp.t)
        t_mask = time.time() - ta
        evals = {}
        t_pow = 0.0
        for f in range(F):
            ta = time.time()
            pw = bo.compute_powers([qb[f'w{i}_{f}'] for i in range(W)], D)
            t_pow += time.time() - ta
            for a, (Sc, Qc) in enumerate(layers):
                evals[(a, f)] = bo.eval_partition(pw, psi.felt_slice(Sc, f, nb), psi.felt_slice(Qc, f, nb))
            del pw
        e = T.rec.get('O.psi_eval', {})
        T.stop('O.psi_eval', t_mask=e.get('t_mask', 0.0) + t_mask, t_powers=e.get('t_powers', 0.0) + t_pow)
        rep_ = {}
        for (a, f), (Sct, Qct) in sorted(evals.items()):
            rep_[f'S{a}_{f}'] = bo.sanitize(Sct, pp.reply_towers, S.sample_residues(flood2, pp.N_B, keep, rng, pp.sampler_xi))
            rep_[f'Q{a}_{f}'] = bo.sanitize(Qct, pp.reply_towers, S.sample_residues(flood2, pp.N_B, keep, rng, pp.sampler_xi))
        psi_bytes += sum(np.asarray(v).nbytes if not isinstance(v, (bytes, bytearray)) else len(v) for v in rep_.values())
        del evals, layers
        T.stop('O.psi_sanitize')
        Sl = [np.concatenate([bf.decrypt(bkeys, rep_[f'S{a}_{f}']) for f in range(F)]) for a in range(alpha)]
        Ql = [np.concatenate([bf.decrypt(bkeys, rep_[f'Q{a}_{f}']) for f in range(F)]) for a in range(alpha)]
        f_, am, bd = psi.receiver_decode(Sl, Ql, bt_['slot_item'], outs, pp.t, ag.n_bar_O, felts=F, n_bins=nb,
                                         stats=psi_stats)
        found.update(f_)
        amb |= am
        bad |= bd
        del rep_, Sl, Ql
        T.stop('R.psi_decode')
    assert not amb and not bad
    psi.check_injective(found)
    I = sorted(i for i in found if i < len(rids))
    T.stop('R.link_finish')
    out['psi_exact'] = bool({rids[i] for i in I} == truth and                 # correctness check, not timed
                            all(pos_true[rids[i]] == found[i] for i in I))
    del tables
    gc.collect()
    T.start()
    # ---------------------------------------------------------------- upload, streamed: R encrypts, O loads at once
    lim = math.sqrt(ag.B_R ** 2 - 1)
    nr = np.linalg.norm(XR, axis=1)
    XRc = XR * np.minimum(1.0, lim / np.maximum(nr, 1e-300))[:, None]
    Xdot = np.hstack([np.ones((len(rids), 1)), XRc])
    Ns = ck.N // 2
    m = -(-ag.n_bar_O // Ns)
    vecs = np.zeros((ag.d_R + 2, ag.n_bar_O))
    for i in I:
        tpos = found[i] - 1
        vecs[0, tpos] = 1.0
        vecs[1:, tpos] = Xdot[i]
    OmU = C.dd(cal['Omega_U'])
    U = [[None] * m for _ in range(ag.d_R + 2)]
    t_enc = t_load = 0.0
    up_bytes = 0
    for v in range(ag.d_R + 2):
        for h in range(m):
            seg = np.zeros(Ns)
            chunk = vecs[v, h * Ns:(h + 1) * Ns]
            seg[:len(chunk)] = chunk
            sd = os.urandom(32)
            ta = time.time()
            c0 = ck.encrypt_seeded(sk, seg, OmU, sd)
            tb = time.time()
            U[v][h] = ck.load_upload(c0, sd, OmU)
            tc = time.time()
            t_enc += tb - ta
            t_load += tc - tb
            up_bytes += np.asarray(c0).nbytes + len(sd)
            del c0
    del vecs
    T.stop('upload_streamed', R_encrypt=t_enc, O_load=t_load, ciphertexts=(ag.d_R + 2) * m, bytes=up_bytes)
    # ---------------------------------------------------------------- O: aggregate (4 threads x 4 entries)
    pos = np.asarray(tau) - 1
    XO = np.zeros((ag.n_bar_O, ag.d_O))
    yt = np.zeros(ag.n_bar_O)
    XO[pos] = Xall
    yt[pos] = yall
    del Xall, yall, tau, pos
    gc.collect()
    joint = cal['joint']
    ents = C.entries(ag.d_R, ag.d_O, joint)
    stages = [1, 2] if joint else [1, 2, 'y']
    Ms, tm = AG.aggregate(ck, km, U, XO, yt, ents, stages, ag.variant, cal['Omega_V'], cal['Omega_u'], ag.n_bar_O,
                          workers=cc.THREADS)
    T.stop('O.aggregate', detail=tm)
    del U
    gc.collect()
    # ---------------------------------------------------------------- releases (no padding hold here) and R's decryption
    q0_towers = [qs[0], qs[1]]
    from fractions import Fraction
    Omf_dd = C.dd(Fraction(cal['Omega_U']) * Fraction(cal['Omega_V']) * Fraction(cal['Omega_u']) / (q1 * q2))
    rel_bytes = 0
    for s in stages:
        rel = cal['releases'][str(s)]
        eta = S.sample_residues(rel['sigma_c2'], ck.N, q0_towers, rng, ag.sampler_xi)
        c0, c1 = ck.rerandomize(Ms[s], pk, eta)
        T.stop('O.release')
        rel_bytes += np.asarray(c0).nbytes + np.asarray(c1).nbytes
        hi, lo = ck.decrypt(c0, c1, sk)
        ck.decode_i128(hi, lo, Omf_dd)                 # decrypt + decode, as party_r
        T.stop('R.release')
    out['phases'] = T.rec
    out['bytes'] = dict(keys=key_bytes, oprf=oprf_bytes, psi=psi_bytes, upload=up_bytes, releases=rel_bytes,
                        total=key_bytes + oprf_bytes + psi_bytes + up_bytes + rel_bytes)
    out['m'] = m
    out['n_entries'] = len(ents)
    out['joint'] = joint
    out['peak_rss_MB'] = rss_MB()
    wall = time.time() - t_all
    out['wall_total'] = wall
    out['ext_load'] = max(0.0, (cc.proc_stat_busy() - busy0) - (cc.self_cpu() - cpu0)) / wall
    out['load_after'] = list(os.getloadavg())
    out['contended'] = bool(load_before > cc.LOAD_MAX or out['ext_load'] > cc.EXT_MAX)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_scope', type=int, required=True)
    ap.add_argument('--n_R_max', type=int, default=20_000)
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(cc.RAW, 'comp.jsonl'))
    a = ap.parse_args()
    rec = run(a.n_scope, a.n_R_max, int(0.75 * a.n_R_max), int(0.6 * a.n_R_max), seed=7000 + a.rep, rep=a.rep)
    cc.append_jsonl(a.out, rec)
    print({k: round(v['wall'], 2) for k, v in rec['phases'].items()}, 'peak', round(rec['peak_rss_MB']),
          'contended', rec['contended'], flush=True)


if __name__ == '__main__':
    main()
