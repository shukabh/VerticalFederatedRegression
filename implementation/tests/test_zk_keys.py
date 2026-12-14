"""Zero-knowledge proof of single-key CKKS key well-formedness (implementation/zk).

Keys come from OpenFHE 1.5.1 itself (KeyGen + EvalAutomorphismKeyGen, hybrid key switching, single key) through the
zk_native harness: at the evaluation parameters (N = 2^14, log QP = 357, dnum = 2, the 13 EvalSum rotation keys) for
the honest run, and at N = 2^10 with the same chain shape for the many malformed-key runs."""
from __future__ import annotations

import math
import os
import socket

import numpy as np
import pytest

zk = pytest.importorskip('zk')
from zk import zk_native as zn  # noqa: E402

SMALL = dict(logN=10, depth=3, scaling_mod_size=59, first_mod_size=60, dnum=2, sec128=False)
P = zk.ZKParams()


@pytest.fixture(scope='module')
def small():
    ctx = zk.ofhe_context(SMALL)
    keys, s, e = zk.keygen_single(ctx, params=P)
    return ctx, keys, s, e


def _run(keys, s, e, params=P):
    pv, vv = zk.run_local(params, keys, s, e)
    assert pv.get('accepted') == vv.get('accepted') or 'error' in pv
    return vv


# ------------------------------------------------------------------------------------------------ building blocks
def test_negacyclic_and_automorphism():
    rng = np.random.default_rng(1)
    ctx = zk.ofhe_context(SMALL)
    q = ctx.qs[1]
    for N in (8, 64):
        cq = next(p for p in [ctx.qs[0]] if (p - 1) % (2 * N) == 0)
        x = rng.integers(0, cq, N, dtype=np.uint64)
        y = rng.integers(0, cq, N, dtype=np.uint64)
        assert zn.negacyclic_mul(x, y, cq) == zn.negacyclic_mul_naive(x, y, cq)
    # sigma_t is a ring automorphism: sigma(x y) = sigma(x) sigma(y)
    N = 64
    x = rng.integers(-3, 4, N)
    y = rng.integers(-3, 4, N)
    xy = np.asarray(zn.negacyclic_mul(np.mod(x, q).astype(np.uint64), np.mod(y, q).astype(np.uint64), q), dtype=object)
    for t in (5, 25, 2 * N - 1):
        lhs = np.mod(zk.apply_auto(np.where(xy > q // 2, xy - q, xy).astype(np.int64), t), q)
        sx, sy = zk.apply_auto(x, t), zk.apply_auto(y, t)
        rhs = np.asarray(zn.negacyclic_mul(np.mod(sx, q).astype(np.uint64), np.mod(sy, q).astype(np.uint64), q))
        assert (lhs.astype(np.uint64) == rhs).all()


def test_default_digits_exact_range():
    for B in (1, 3, 7, 26, 27, 31, 100, 1000):
        ds = zk.default_digits(B)
        assert sum(w * (r - 1) for r, w in ds) == 2 * B          # soundness: exactly [0, 2 B]
    assert zk.default_digits(27) == [(11, 1), (5, 11)]


def test_openfhe_format_relation(small):
    """The relation as written (b = -a sigma_{idx^-1}(s) + e + [digit] P s, one integer e across towers) is exactly
    OpenFHE 1.5.1's single-key key format: the recovered errors are tower-consistent, small and pass the plain check."""
    ctx, keys, s, e = small
    st = zk.build_statement(P, keys)
    assert st.K == 1 + len(ctx.evalsum_indices) * ctx.dnum
    e2, cons = zk.recover_errors(st, s)
    assert all(cons) and (e2 == e).all()
    assert np.abs(e).max() <= 27 and set(np.unique(s)) <= {-1, 0, 1}
    rep = zk.plain_check(P, keys, s, e)
    assert all(rep['key_ok']) and rep['e_l2_ok'] and rep['s_l2_ok']
    for k in keys[1:]:
        idx = int(k['name'][2:].split('_')[0])
        assert k['auto_t'] == zk.auto_inverse(idx, ctx.N)
        assert k['gadget'] == zk.rotation_gadget(ctx, int(k['name'].split('_d')[1]))


# ------------------------------------------------------------------------------------------------ completeness
def test_honest_keys_verify_small(small):
    _, keys, s, e = small
    vv = _run(keys, s, e)
    assert vv['accepted'], vv


def test_honest_keys_verify_evaluation_parameters():
    """N = 2^14, the repo's chain (log QP = 357), dnum = 2, pk + 13 rotation keys x 2 digits, all from OpenFHE."""
    ctx = zk.ofhe_context()                      # vfr.common.CKKSParams()
    assert ctx.N == 1 << 14 and len(ctx.evalsum_indices) == 13 and ctx.dnum == 2
    assert abs(sum(math.log2(q) for q in list(ctx.qs) + list(ctx.ps)) - 357) < 0.5
    keys, s, e = zk.keygen_single(ctx, params=P)
    st = zk.build_statement(P, keys)
    lay = st.layout()
    assert all(p['log2_Z1'] < 60 and p['log2_Z2'] < 60 for p in lay['primes'])   # no wraparound in F_p
    pv, vv = zk.run_local(P, st, s, e)
    assert pv['accepted'] and vv['accepted'], (pv, vv)


# ------------------------------------------------------------------------------------------------ soundness
def test_pk_error_K_at_one_coefficient(small):
    """b_pk = -a s + e + K X^j: the attack that lets R read O's re-randomization coin.  Rejected whichever witness the
    prover uses (the true e: relation fails; e + K X^j: range fails)."""
    _, keys, s, e = small
    # each shift puts coefficient 7 outside [-27, 27] whatever its honest value (a fixed K = 28 leaves it in range
    # when e[0, 7] < 0, giving a well-formed key that is rightly accepted)
    for K in (1 << 40, 28 - int(e[0, 7]), -28 - int(e[0, 7])):
        e_bad = e.copy()
        e_bad[0, 7] += K
        bad = zk.keys_from_witness(keys, s, e_bad)
        assert not _run(bad, s, e_bad)['accepted']
        assert not _run(bad, s, e)['accepted']


def test_error_bound_is_exact(small):
    """|e| = 27 = B_e is accepted, |e| = 28 rejected (exact range, no slack)."""
    _, keys, s, e = small
    for v, ok in ((27, True), (-27, True), (28, False), (-28, False)):
        e2 = e.copy()
        e2[5, 100] = v
        assert _run(zk.keys_from_witness(keys, s, e2), s, e2)['accepted'] == ok, v


def test_non_ternary_secret(small):
    _, keys, s, e = small
    for v in (2, -2, 3):
        s2 = s.astype(np.int64).copy()
        s2[11] = v
        bad = zk.keys_from_witness(keys, s2, e)
        vv = _run(bad, s2, e)
        assert not vv['accepted'] and 'polynomial' in vv['reason']


def test_rotation_key_error_out_of_range(small):
    _, keys, s, e = small
    k = len(keys) - 1
    e2 = e.copy()
    e2[k, 3] = 1 << 20                          # large structured error in one rotation-key digit
    bad = zk.keys_from_witness(keys, s, e2)
    assert not _run(bad, s, e2)['accepted']
    assert not _run(bad, s, e)['accepted']


def test_rotation_key_l2_norm(small):
    """Every coefficient within B_e but the l2 norm above B2e (e.g. all |e| = 27): rejected by the norm proof, accepted
    when the norm is not proved (only the l_inf bound)."""
    _, keys, s, e = small
    e2 = e.copy()
    N = e.shape[1]
    e2[2] = np.where(np.arange(N) % 2 == 0, 27, -27)
    bad = zk.keys_from_witness(keys, s, e2)
    assert not _run(bad, s, e2)['accepted']
    linf_only = zk.ZKParams(l2_factor=None)
    assert _run(bad, s, e2, linf_only)['accepted']


def test_secret_weight_bound(small):
    """A ternary s of full weight (HW = N > Hs) is rejected when ||s||^2 is proved."""
    _, keys, s, e = small
    s2 = np.where(s == 0, 1, s).astype(np.int64)
    bad = zk.keys_from_witness(keys, s2, e)
    assert not _run(bad, s2, e)['accepted']
    assert _run(bad, s2, e, zk.ZKParams(hw_factor=None))['accepted']


def test_wrong_automorphism(small):
    """A rotation key generated for another automorphism than the one O uses: rejected."""
    ctx, keys, s, e = small
    k = 3
    wrong = [dict(kd) for kd in keys]
    wrong[k]['auto_t'] = keys[k + 2]['auto_t']                 # O's statement says a different index
    e_claim, cons = zk.recover_errors(zk.build_statement(P, wrong), s)
    assert np.abs(e_claim[k]).max() > 27                       # no small error exists for that index
    assert not _run(wrong, s, e_claim)['accepted']
    assert not _run(wrong, s, e)['accepted']


def test_tower_inconsistent_error(small):
    """The CRT attack: errors small modulo each prime but not one integer (b changed by 1 in a single tower)."""
    _, keys, s, e = small
    bad = [dict(kd) for kd in keys]
    b = bad[0]['b'].copy()
    b[1, 9] = (int(b[1, 9]) + 1) % bad[0]['moduli'][1]
    bad[0]['b'] = b
    _, cons = zk.recover_errors(zk.build_statement(P, bad), s)
    assert not cons[0]
    assert not _run(bad, s, e)['accepted']


def test_soundness_random_trials(small):
    """Random malformations (key, coefficient, kind, magnitude), each with the most favourable witness for the prover:
    none is accepted; interleaved honest runs are all accepted."""
    _, keys, s, e = small
    rng = np.random.default_rng(2026)
    K, N = e.shape
    rejected = 0
    trials = 24
    for t in range(trials):
        kind = t % 4
        e2, s2, ks = e.copy(), s.astype(np.int64).copy(), keys
        if kind == 0:                                           # one error coefficient just or far out of range
            k, j = rng.integers(K), rng.integers(N)
            e2[k, j] = int(rng.choice([28, -28, 29, 1 << int(rng.integers(6, 50))]))
        elif kind == 1:                                         # several coefficients
            k = rng.integers(K)
            js = rng.choice(N, 5, replace=False)
            e2[k, js] = rng.integers(28, 1000, 5) * rng.choice([-1, 1], 5)
        elif kind == 2:                                         # non-ternary secret coefficient
            s2[rng.integers(N)] = int(rng.choice([2, -2, 5]))
        else:                                                   # random additive offset on b in one tower
            k = rng.integers(K)
            ks = [dict(kd) for kd in keys]
            b = ks[k]['b'].copy()
            i = rng.integers(b.shape[0])
            j = rng.integers(N)
            b[i, j] = (int(b[i, j]) + int(rng.integers(1, 1 << 40))) % ks[k]["moduli"][i]
            ks[k]['b'] = b
        if kind in (0, 1, 2):
            ks = zk.keys_from_witness(keys, s2, e2)
        else:
            e2, _ = zk.recover_errors(zk.build_statement(P, ks), s2)
        vv = _run(ks, s2, e2)
        rejected += not vv['accepted']
        if t % 6 == 0:
            assert _run(keys, s, e)['accepted']
    assert rejected == trials


def test_statement_mismatch(small):
    """Prover and verifier holding different public keys: the digests differ and O rejects before any proof."""
    _, keys, s, e = small
    st_p = zk.build_statement(P, keys)
    other = [dict(kd) for kd in keys]
    b = other[1]['b'].copy()
    b[0, 0] ^= 1
    other[1]['b'] = b
    st_v = zk.build_statement(P, other)
    a, c = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        try:
            c.close()
            zk.prove_keys(P, s, e, st_p, a)
        finally:
            os._exit(0)
    a.close()
    ok, res = zk.verify_keys(P, st_v, c, return_stats=True)
    os.waitpid(pid, 0)
    c.close()
    assert not ok and 'digest' in res.get('reason', '')


# ------------------------------------------------------------------------------------------------ API and channel
def test_message_boundary_and_isolation(small):
    """prove_keys / verify_keys on a shared socket, isolated in forked children: the protocol's next messages in both
    directions arrive intact after the proof (no byte swallowed by the proof's buffered channel)."""
    _, keys, s, e = small
    a, c = socket.socketpair()
    pid = os.fork()
    if pid == 0:                                    # R
        code = 1
        try:
            c.close()
            res = zk.prove_keys(P, s, e, keys, a)
            a.sendall(b'R-NEXT-MESSAGE')
            got = a.recv(14, socket.MSG_WAITALL)
            code = 0 if (res['accepted'] and got == b'O-NEXT-MESSAGE') else 2
        finally:
            os._exit(code)
    a.close()
    ok = zk.verify_keys(P, keys, c)
    c.sendall(b'O-NEXT-MESSAGE')
    got = c.recv(14, socket.MSG_WAITALL)
    _, status = os.waitpid(pid, 0)
    c.close()
    assert ok and got == b'R-NEXT-MESSAGE' and os.waitstatus_to_exitcode(status) == 0


def test_dead_prover_is_a_rejection(small):
    """A prover that sends garbage and hangs up makes verify_keys return False; O's process survives."""
    _, keys, _, _ = small
    a, c = socket.socketpair()
    a.sendall(os.urandom(100))
    a.close()
    assert zk.verify_keys(zk.ZKParams(timeout=60), keys, c) is False
    c.close()


def test_strict_prover_refuses_bad_witness(small):
    _, keys, s, e = small
    e2 = e.copy()
    e2[0, 0] = 40
    a, c = socket.socketpair()
    with pytest.raises(ValueError):
        zk.prove_keys(P, s, e2, zk.keys_from_witness(keys, s, e2), a)
    a.close()
    c.close()


def test_btot_models_match_vfr_btot():
    """zk.btot_proved's 'single' model reproduces vfr.btot.bounds (single key, the default) and its 'threshold' model
    reproduces vfr.btot.bounds with the earlier two-party key (v_s = 4/3, n_key = 2)."""
    from dataclasses import replace
    from vfr import btot as bt
    from zk import btot_proved as bp
    cp = bp.example_circuit()
    cp_thr = replace(cp, v_s=4 / 3, n_key=2)
    for stage in (1, 2):
        for variant in ('A', 'C'):
            for model, cref in (('single', cp), ('threshold', cp_thr)):
                ref = bt.bounds(cref, stage, True, variant)
                mine = bp.bounds(cp, stage, True, variant, model=model)
                assert ref.keys() == mine.keys()
                for k in ref:
                    assert mine[k] == pytest.approx(ref[k], rel=1e-12), (model, k)


def test_vfr_native_single_share_keys():
    """The protocol's own native layer: R's single-key keys (pk_gen, rotkey_gen with the joint key seed) is a single-key key
    set; the adapter expands the a's from the seed itself (transcription of CKKSCore::prg_poly) and the proof accepts.
    A b-polynomial with one coefficient shifted (malformed) is rejected."""
    from vfr import vfr_native as vn
    from zk import vfr_adapter as VA
    ck = vn.CKKSCore(SMALL['logN'], SMALL['depth'], SMALL['scaling_mod_size'], SMALL['first_mod_size'], SMALL['dnum'],
                     SMALL['sec128'])
    ctx = VA.coeff_context(ck, SMALL)
    crs = os.urandom(32)
    sR = ck.sample_secret()
    p0, rk = ck.pk_gen(sR, crs), ck.rotkey_gen(sR, crs)
    keys = VA.publics_from_vfr(ck, crs, p0, rk, ctx)
    s, e = VA.witness_from_vfr(ck, sR, keys)
    assert _run(keys, s, e)['accepted']
    e_bad = e.copy()
    e_bad[0, 1] += 1 << 30                        # b = -a s + e + K X
    bad = zk.keys_from_witness(keys, s, e_bad)
    assert not _run(bad, s, e_bad)['accepted'] and not _run(bad, s, e)['accepted']
    # O expanding the a's from a different seed (R used its own a's): rejected
    other = VA.publics_from_vfr(ck, os.urandom(32), p0, rk, ctx)
    e_o, _ = zk.recover_errors(other, s)
    assert not _run(other, s, e_o)['accepted']


def test_protocol_hooks_refuse_malformed_share():
    """The party hooks over a wire.Channel: a malformed key message (b + K X^j) makes O refuse; R sees the refusal."""
    from vfr import vfr_native as vn
    from vfr.wire import Channel, Transcript
    from zk import hooks as ZH
    ck = vn.CKKSCore(SMALL['logN'], SMALL['depth'], SMALL['scaling_mod_size'], SMALL['first_mod_size'], SMALL['dnum'],
                     SMALL['sec128'])
    crs = os.urandom(32)
    from zk import vfr_adapter as VA
    from zk import keys_zk as KZ
    ctx = VA.coeff_context(ck, SMALL)
    # honest keys must meet the proof's bounds, as R ensures outside tests by regenerating them; at N = 2^10 a
    # uniform ternary secret exceeds HW(s) <= 0.7 N about 1% of the time, so draw until the witness is valid
    zp = KZ.ZKParams()
    for _ in range(50):
        sR = ck.sample_secret()
        p0, rk = ck.pk_gen(sR, crs), ck.rotkey_gen(sR, crs)
        keys = VA.publics_from_vfr(ck, crs, p0, rk, ctx)
        s_c = np.asarray(ck._test_secret_coeffs(sR), dtype=np.int8)
        e_c, _ = KZ.recover_errors(keys, s_c, zp)
        if KZ.witness_ok(zp, KZ.build_statement(zp, keys), s_c, e_c):
            break
    else:
        raise AssertionError('no valid honest key set in 50 draws')
    # corrupt p0 in EVALUATION form: add the constant K (= K X^0) to every tower
    p0_bad = np.array(p0, dtype=np.uint64)
    K = 1 << 35
    for i, q in enumerate(ck.qs):
        p0_bad[i] = (p0_bad[i].astype(object) + K) % q
    for p0x, expect in ((p0, True), (p0_bad, False)):
        a, c = socket.socketpair()
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                c.close()
                res = ZH.r_prove_keys(Channel(a, Transcript('R')), ck, SMALL, crs, sR, p0x, rk, strict=False)
                code = 0 if (res['accepted'] == expect and res['verdict_msg'] == ('zk_keys_verdict' if expect else 'refuse')) else 2
            finally:
                os._exit(code)
        a.close()
        ok, _ = ZH.o_verify_keys(Channel(c, Transcript('O')), ck, SMALL, crs, p0x, rk)
        _, status = os.waitpid(pid, 0)
        c.close()
        assert ok == expect and os.waitstatus_to_exitcode(status) == 0
    del ctx


def test_protocol_end_to_end_with_key_proof(debug_env, workdir):
    """The toy run with Agreement.key_proof: R proves its key set, O verifies before loading it, and the run's
    results are unchanged."""
    from vfr import common as C
    from vfr import data, dp, protocol
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, key_proof=True, **b)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, dict(),
                        dict(debug_no_dp=True, tau_override=data.TOY_TAU,
                             ledger_path=os.path.join(workdir, 'l_toy_zk.json')))
    assert sorted(R['I']) == ['104', '221']
    types = [r['type'] for r in R['transcript']] if isinstance(R['transcript'][0], dict) else [r[1] for r in R['transcript']]
    assert 'zk_keys' in types and 'zk_keys_verdict' in types
    assert R['timings']['zk_keys_R'] > 0


def test_calibrate_key_proof_uses_proved_btot():
    """Agreement.key_proof makes Calibrate bound B_tot over any key material within the proved bounds: a larger
    scale, the same kappa and the same slot-domain noise."""
    from dataclasses import replace
    from vfr import common as C
    from vfr import dp
    from zk import btot_proved as bp
    ag = bp.evaluation_agreement('I')
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    args = (ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))
    c0 = dp.calibrate(ag, *args)
    c1 = dp.calibrate(replace(ag, key_proof=True), *args)
    assert c1['kappa'] == c0['kappa']
    assert c1['Omega_V'] > c0['Omega_V']
    for s in c0['releases']:
        assert c1['releases'][s]['B_tot'] > c0['releases'][s]['B_tot']
        assert c1['releases'][s]['rho'] == c0['releases'][s]['rho']
        assert c1['releases'][s]['sigma_slot'] == pytest.approx(c0['releases'][s]['sigma_slot'], rel=1e-3)
    with bp.patched_btot(model='proved'):
        c2 = dp.calibrate(ag, *args)
    assert c2['releases'] == c1['releases']
