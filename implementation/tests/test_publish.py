"""Researcher-side publication (vfr/publish.py, implementation/PUBLICATION.md): calibration, exact full-record
sensitivity, the publication-off path, and coverage of the published intervals."""
import math
import os
import sys

import numpy as np
import pytest
from scipy.optimize import minimize

from vfr import dp, publish as pb, solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'experiments', 'baselines'))
import sens_full as sf  # noqa: E402

BOUNDS = [(5.591130587542034, 6.241835878062033, 2.8880255635824623),     # the simulation population
          (math.sqrt(2), 1.0, 1.0), (2.0, 1.5, 3.0), (1.2, 2.5, 0.4), (3.0, 0.5, 1.0)]


def agreement(d_R=2, d_O=2, B=(2.0, 1.5, 1.2), **kw):
    base = dict(n_R_max=1, n_bar_O=1, d_R=d_R, d_O=d_O, B_R=B[0], B_O=B[1], B_y=B[2], publish=True)
    base.update(kw)
    return dp.Agreement(**base)


# ------------------------------------------------------------------------------------------- sensitivity
@pytest.mark.parametrize('b', BOUNDS)
def test_closed_form_is_sens_full(b):
    for st, jt in ((2, True), (2, False), (1, True)):
        assert pb.sup2_closed(*b, True, st, jt) == sf.sup2_closed(*b, True, st, jt)
    s = pb.full_record_sensitivity(*b, 4, 6)
    D, _, DG = sf.delta_full(*b, True, 4, 6)
    assert s['Delta2'] == D and s['Delta1'] == DG


def test_simulation_population_value():
    s = pb.full_record_sensitivity(*BOUNDS[0], 4, 6)
    assert s['Delta2'] == pytest.approx(92.6695848724577, rel=1e-12)
    assert s['Delta1'] == pytest.approx(85.81564958418777, rel=1e-12)
    assert s['Delta2'] > dp.delta_rep(*BOUNDS[0])[0]          # larger than the protocol's (R's row fixed)


def _change(x, xp, d_u, d_O, stage):
    """Change of the published vector when record (u, b, y) is replaced by (u', b', y'), via pb.to_vector."""
    def mom(z):
        row = np.concatenate([[1.0], z[:d_u + d_O]])
        G = np.outer(row, row)
        if stage == 1:
            return pb.to_vector(G)
        y = z[-1]
        return pb.to_vector(G, row * y, y * y)
    return mom(x) - mom(xp)


def brute(B_R, B_O, B_y, d_u, d_O, stage, starts=12, seed=0):
    """Maximize ||change of the published vector|| over actual pairs of records: each record is a direction and a
    norm fraction in [0, 1] per block and y in [-B_y, B_y] (L-BFGS-B from random starts)."""
    rng = np.random.default_rng(seed)
    ru, ro = math.sqrt(B_R ** 2 - 1), B_O
    k = d_u + d_O + 3

    def rec(w):
        du, db = w[:d_u], w[d_u:d_u + d_O]
        u = ru * w[d_u + d_O] * du / max(np.linalg.norm(du), 1e-12)
        b = ro * w[d_u + d_O + 1] * db / max(np.linalg.norm(db), 1e-12)
        return np.concatenate([u, b, [w[-1]]])

    def f(w):
        return -np.sum(_change(rec(w[:k]), rec(w[k:]), d_u, d_O, stage) ** 2)

    bnds = ([(None, None)] * (d_u + d_O) + [(0, 1), (0, 1), (-B_y, B_y)]) * 2
    best = 0.0
    for _ in range(starts):
        w0 = np.concatenate([np.concatenate([rng.normal(size=d_u + d_O), rng.uniform(size=2),
                                             [rng.uniform(-B_y, B_y)]]) for _ in range(2)])
        r = minimize(f, w0, method='L-BFGS-B', bounds=bnds, options=dict(maxiter=2000, ftol=1e-15, gtol=1e-12))
        best = max(best, -r.fun)
    return math.sqrt(best)


@pytest.mark.parametrize('b', [(2.0, 1.5, 1.2), (1.5, 1.0, 2.0)])
def test_sensitivity_equals_brute_force_small_box(b):
    s = pb.full_record_sensitivity(*b, 2, 2)
    for stage, key in ((2, 'Delta2'), (1, 'Delta1')):
        br = brute(*b, 2, 2, stage)
        assert br <= s[key] * (1 + 1e-9)                       # never exceeded
        assert br >= s[key] * (1 - 2e-3)                       # and attained


def test_sensitivity_brute_force_dim1():
    pytest.importorskip('sympy')
    b = (2.0, 1.5, 1.2)
    s = pb.full_record_sensitivity(*b, 1, 2)
    assert s['method'] == 'Lemma S10d'
    for stage, key in ((2, 'Delta2'), (1, 'Delta1')):
        br = brute(*b, 1, 2, stage)
        assert br <= s[key] * (1 + 1e-9) and br >= s[key] * (1 - 2e-3)


def test_layout_matches_full_record_release():
    """The published vector's change is the full-record SSP release's change (same entries, same norm)."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        u, b, u2, b2 = rng.normal(size=3), rng.normal(size=4), rng.normal(size=3), rng.normal(size=4)
        y, y2 = rng.normal(), rng.normal()
        x, xp = np.concatenate([u, b, [y]]), np.concatenate([u2, b2, [y2]])
        for stage in (1, 2):
            mine = _change(x, xp, 3, 4, stage)
            ref = sf.release_change(u, b, y, u2, b2, y2, True, with_y=stage == 2, with_yy=True)
            assert len(mine) == len(ref) == pb.n_entries(8, stage)
            assert np.linalg.norm(mine) == pytest.approx(np.linalg.norm(ref), rel=1e-12)


def test_vector_roundtrip():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6)); X[:, 0] = 1
    y = rng.normal(size=40)
    G, c, yy = X.T @ X, X.T @ y, float(y @ y)
    G2, c2, yy2 = pb.from_vector(pb.to_vector(G, c, yy), 40, 6, 2)
    assert np.array_equal(G2, G) and np.array_equal(c2, c) and yy2 == yy
    assert np.array_equal(pb.from_vector(pb.to_vector(G), 40, 6, 1), G)


# ------------------------------------------------------------------------------------------- calibration and noise
def test_calibration():
    ag = agreement(B=BOUNDS[0], d_R=4, d_O=6, eps_pub=1.0, delta_pub=1e-9, f1=0.25)
    cal = pb.calibrate_pub(ag)
    rho = dp.rho_tight(1.0, 1e-9)
    assert cal['rho_pub'] == rho
    for s, fr in (('1', 0.25), ('2', 0.75)):
        r = cal['releases'][s]
        assert r['sigma_eff'] == pytest.approx(r['Delta'] / math.sqrt(2 * fr * rho), rel=1e-9)
        assert r['sigma_eff'] >= r['sigma_cont']
    assert cal['rho_achieved'] <= rho
    assert dp.zcdp_to_eps(cal['rho_achieved'], 1e-9) <= 1.0 + 1e-9
    assert cal['delta_B_event'] == 0.0 and cal['delta_pub_eff'] == 1e-9      # plaintext: no decoding event
    ag2 = agreement(B=BOUNDS[0], d_R=4, d_O=6, eps_pub=1.0, f1=0.25, f1_pub=0.5)
    assert pb.calibrate_pub(ag2)['f1_pub'] == 0.5
    with pytest.raises(ValueError):
        pb.calibrate_pub(agreement(eps_pub=0.0))


def test_delta_B_added_to_delta_pub():
    """The decoding-error bound holds outside an event of probability n_rel delta_B: the reported delta is
    delta_pub + n_rel delta_B (rounded up), the noise (rho at delta_pub) is unchanged, and the guarantee states it."""
    ag = agreement(B=BOUNDS[0], d_R=4, d_O=6, eps_pub=1.0, delta_pub=1e-9, f1=0.25)
    base = pb.calibrate_pub(ag)
    cal = pb.calibrate_pub(ag, dec_err=1e-4, n_rel_delta_B=2 * 2.0 ** -50)
    assert cal['delta_B_event'] == 2.0 ** -49
    assert cal['delta_pub_eff'] >= 1e-9 + 2.0 ** -49 and cal['delta_pub_eff'] == pytest.approx(1e-9 + 2.0 ** -49,
                                                                                              rel=1e-15)
    assert cal['rho_pub'] == base['rho_pub']
    assert f"{cal['delta_pub_eff']:.10g}" in pb.guarantee(cal) and 'n_rel delta_B' in pb.guarantee(cal)
    # decoded statistics without a stated n_rel delta_B: the conservative 3 delta_B of the Agreement
    cal3 = pb.calibrate_pub(ag, dec_err=1e-4)
    assert cal3['delta_B_event'] == 3 * ag.delta_B and cal3['delta_pub_eff'] > 1e-9
    with pytest.raises(ValueError):
        pb.calibrate_pub(ag, n_rel_delta_B=-1.0)


@pytest.mark.parametrize('sampler', ['exact', 'float'])
def test_noise_sd_matches_calibration(sampler):
    ag = agreement(eps_pub=2.0)
    cal = pb.calibrate_pub(ag)
    rng = np.random.default_rng(0)
    p = 5
    G = np.diag(np.arange(1.0, p + 1)) * 1000.0
    c, yy = np.arange(p) * 10.0, 77.0
    for stage, vec in ((1, pb.to_vector(G)), (2, pb.to_vector(G, c, yy))):
        reps = 2000 // len(vec) + 1
        d = np.concatenate([pb.add_publication_noise(vec, cal, stage, sampler, rng) - vec for _ in range(reps)])
        s = cal['releases'][str(stage)]['sigma_eff']
        k = len(d)
        assert abs(d.std() / s - 1) < 5 / math.sqrt(2 * k)           # 5 standard errors of the s.d.
        assert abs(d.mean()) < 5 * s / math.sqrt(k)


def test_exact_noise_is_on_the_grid():
    ag = agreement()
    cal = pb.calibrate_pub(ag)
    v = pb.add_publication_noise(np.array([0.1, 1 / 3, 12345.678]), cal, 1, 'exact')
    assert np.all(v * 2.0 ** 40 == np.round(v * 2.0 ** 40))


def test_publish_refused_when_off():
    ag = agreement(publish=False)
    G = np.eye(5) * 100
    with pytest.raises(ValueError):
        pb.publish(ag, G, G, np.ones(5), 10.0, 100, {'1': 1.0, '2': 1.0, 'yy': 1.0})
    assert dp.Agreement(n_R_max=1, n_bar_O=1, d_R=2, d_O=2, B_R=2, B_O=1, B_y=1).publish is False


# ------------------------------------------------------------------------------------------- publication off: unchanged
def _stats(n=400, p=5, dA=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)); X[:, 0] = 1
    y = X @ np.linspace(0.5, -0.5, p) + rng.normal(size=n)
    return X.T @ X, X.T @ y, float(y @ y)


def test_block_noise_off_is_masked_noise():
    a = solve.masked_noise(np.random.default_rng(5), 7, 6, 3, 2.5)
    b = solve.block_noise(np.random.default_rng(5), 7, 6, 3, 2.5, 0.0)
    assert np.array_equal(a, b)
    e = solve.block_noise(np.random.default_rng(5), 7, 6, 3, 2.5, 1.5)
    assert np.array_equal(e[:, 3:, :], a[:, 3:, :]) and np.all(e[:, 0, 0] == 0)
    assert np.all(e[:, :3, :3] == np.swapaxes(e[:, :3, :3], 1, 2)) and np.any(e[:, :3, :3] != 0)


def test_off_is_bit_identical():
    G, c, yy = _stats()
    n, p, dA, s = 400, 5, 3, 6.0
    rng = np.random.default_rng(2)
    G1 = G + solve.masked_noise(rng, 1, p, dA, s)[0]
    G2 = G + solve.masked_noise(rng, 1, p, dA, s)[0]
    c2 = c + s * rng.normal(size=p)
    ref1 = solve.stage1_rule(G1, dA, s, s, 0.0025, 2.5, 2.0)
    new1 = solve.stage1_rule(G1, dA, s, s, 0.0025, 2.5, 2.0, sigma_A1=0.0)
    for k in ref1:
        assert np.array_equal(np.asarray(ref1[k]), np.asarray(new1[k]))
    args = (G2, c2, yy, n, dA, ref1, s, s, 3.0, 0.05, 0.0025, 0.0025, np.inf)
    ref = solve.stage2_infer(*args, np.random.default_rng(9), Bboot=200)
    new = solve.stage2_infer(*args, np.random.default_rng(9), Bboot=200, sigma_A=0.0)
    assert set(ref) == set(new)
    for k in ref:
        assert np.array_equal(np.asarray(ref[k]), np.asarray(new[k])), k


def test_r1_blocks():
    assert solve.r1_unit_blocks(11, 5, 0.0025, 'union', 0.0) == solve.r1_unit(11, 5, 0.0025, 'union')
    assert solve.r1_unit_blocks(11, 5, 0.0025, 'union', 0.7) == solve.r1_union_unit(11, 0.0025)
    m = solve.r1_quantile_mc_blocks(3, 2, 0.05, 0.8, 20000)
    m0 = solve.r1_quantile_mc(3, 2, 0.05, 20000)
    assert m0['point'] < m['point'] < m['union']                # noise on A raises the quantile; union bounds it


# ------------------------------------------------------------------------------------------- coverage of the published intervals
def test_published_interval_coverage():
    """Small Monte Carlo: Wald coverage of theta_lambda by the published interval (bootstrap with eta and E_R),
    against the under-coverage of a bootstrap that forgets E_R."""
    n, p, dA = 3000, 5, 3
    B = (2.6, 2.4, 3.0)
    ag = agreement(B=B, eps_pub=1.0, f1=0.25, alpha=0.05, alpha_L=0.0025, alpha_U=0.0025, r1_mode='union',
                   theta_star=2.5)
    cal = pb.calibrate_pub(ag)
    sig = {'1': 30.0, '2': 20.0, 'yy': 20.0}
    ts = pb.total_sigmas(sig, cal)
    rng = np.random.default_rng(11)
    X = rng.normal(size=(n, p)) * 0.8; X[:, 0] = 1
    X[:, 1:dA] = np.clip(X[:, 1:dA], -1.5, 1.5); X[:, dA:] = np.clip(X[:, dA:], -1.6, 1.6)
    y = np.clip(X @ np.array([0.2, 0.5, -0.3, 0.4, 0.1]) + rng.normal(size=n), -3, 3)
    G, c, yy = X.T @ X, X.T @ y, float(y @ y)
    cov, cov_naive, done = [], [], 0
    for r in range(120):
        G1 = G + solve.masked_noise(rng, 1, p, dA, sig['1'])[0]
        G2 = G + solve.masked_noise(rng, 1, p, dA, sig['2'])[0]
        c2 = c + sig['2'] * rng.normal(size=p)
        yy2 = yy + sig['yy'] * rng.normal()
        out = pb.publish(ag, G1, G2, c2, yy2, n, sig, sampler='float', rng=rng, boot_rng=rng, Bboot=150)
        res = out['estimate']['result']
        if res is None or res['refused']:
            continue
        s1 = out['estimate']['stage1']
        tl = np.linalg.solve(G + s1['lam'] * s1['Psi'], c)
        cov.append(np.abs(res['theta'] - tl) <= res['half_theta'])
        # the same release, bootstrap with the protocol's noise only (E_R forgotten)
        G2p, c2p, yy2p = pb.from_vector(out['release']['stage2'], n, p, 2)
        bad = solve.stage2_infer(G2p, c2p, yy2p, n, dA, s1, sig['2'], sig['yy'], B[2], 0.05, 0.0025, 0.0025, np.inf,
                                 rng, Bboot=150)
        if not bad['refused']:
            cov_naive.append(np.abs(bad['theta'] - tl) <= bad['half_theta'])
        done += 1
    assert done >= 100
    c_pub, c_naive = np.mean(cov), np.mean(cov_naive)
    assert 0.92 <= c_pub <= 0.99, c_pub                          # nominal 1 - alpha_CI = 0.955
    assert c_naive < c_pub - 0.1, (c_naive, c_pub)
    assert ts['sigma2'] > sig['2']


# ------------------------------------------------------------------------------------------- encrypted run
def test_publish_from_encrypted_toy_run(workdir):
    """publish_from_run on R's output of a real (noise-on) encrypted run of the toy example: the release has the
    published layout, the calibration includes the decoding-error bound of the run, and A's (0, 0) entry is n."""
    from vfr import common as C, data, protocol
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, publish=True, eps_pub=1.0, **b)
    R, _ = protocol.run(ag, C.CKKSParams(), dR_, dO_, {},
                        dict(tau_override=data.TOY_TAU, ledger_path=os.path.join(workdir, 'l_pub_toy.json')))
    out = pb.publish_from_run(ag, R)
    rel = out['release']
    cal = rel['calibration']
    assert 0 < cal['dec_err'] < 1e-3
    run_cal = R['calibration']
    assert cal['delta_B_event'] == run_cal['n_rel'] * run_cal['delta_B'] > 0
    assert cal['delta_pub_eff'] >= cal['delta_pub'] + cal['delta_B_event']
    # dec_err = the decoding bound plus the floating-point bound of R's decoder at the clipping level (test_decode_fp)
    X = pb.clip_bound(ag, pb.protocol_sigmas(R['sigma'], R['joint']))
    assert cal['clip_X'] == X
    assert cal['dec_err'] >= pb.decoding_error_bound(R['calibration']) + pb.decoding_fp_error_bound(R['calibration'], X)
    assert cal['releases']['2']['Delta_eff'] > cal['releases']['2']['Delta']
    assert len(rel['stage1']) == pb.n_entries(5, 1) and len(rel['stage2']) == pb.n_entries(5, 2)
    G1 = pb.from_vector(rel['stage1'], R['n'], 5, 1)
    assert G1[0, 0] == R['n'] == 2
    assert out['estimate']['result'] is None                 # n <= p: stage-1 rule only, as in the protocol
    # the published values differ from R's decoded ones by E_R (s.d. sigma_R) on every entry, A included
    d = rel['stage2'] - pb.to_vector(R['G2'], R['c2'], R['yy'])
    assert np.all(d != 0) and np.abs(d).max() < 8 * cal['sigma_R2']
