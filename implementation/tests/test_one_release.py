"""The one-release schedule (Agreement.releases = 'one'; implementation/ONE_RELEASE.md).

  * Calibrate: the one release takes the whole rho_run (less f_y rho_run for a separate y'y release) at the stage-2
    sensitivity, derived directly; it agrees with the simulations' sigma_2 sqrt(1 - f1) (joint) or
    sigma_2 sqrt((1 - f1 - f_y) / (1 - f_y)) (separate) once the two runs' rho_run are matched (they differ only
    because gamma = n_rel (...) differs); n_rel, gamma, kappa_run, kappa_L, the flooding and q0 checks follow the
    schedule; the default schedule is unchanged;
  * the ledger charges n_rel = 1 (joint) or 2 (separate) releases;
  * the ridge rule on one release (sigma_1 = sigma_2 = sigma_one) never lets the gate refuse when
    theta* + q / (2 sqrt p) >= 1;
  * end to end (R and O as processes): one release ciphertext, exact statistics with eta = 0 (joint and separate),
    and with noise on, the encrypted path's ridge, gate, estimate, Wald and bias-aware intervals reproduce the
    plaintext one-release estimator experiments/v2_stats/common2.py ssp1_estimate (+ infer_one) fed the recorded noise;
  * refusals (sampler failure, a bad schedule) behave as before; key proof and researcher-side publication work.
"""
import math
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

from vfr import common as C
from vfr import data, dp, protocol, publish, solve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
TOY_JSON = os.path.join(ROOT, 'reports', 'toy_example', 'toy.json')

JOINT = dict(B_R=5.59, B_O=6.24, B_y=2.89)         # y'y free: one release (plus none)
# y'y raises the sensitivity: its own release.  Only without the rescaling of y (rescale_y=False, the earlier
# behaviour kept to reproduce earlier results); with it (the default) y'y is always free (tests/test_rescale_y.py).
SEPARATE = dict(B_R=1.5, B_O=1.0, B_y=5.0, rescale_y=False)


@pytest.fixture(scope='module')
def ctx():
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    return ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck)


def _ag(B, **kw):
    base = dict(n_R_max=2000, n_bar_O=4096, d_R=4, d_O=6, delta_run=1e-9, **B)
    base.update(kw)
    return dp.Agreement(**base)


def _pair(ctx, B, **kw):
    return dp.calibrate(_ag(B, **kw), *ctx), dp.calibrate(_ag(B, releases='one', **kw), *ctx)


# ------------------------------------------------------------------------------------------------ Calibrate
def test_schedule_validated(ctx):
    assert dp.Agreement(n_R_max=1, n_bar_O=8, d_R=1, d_O=1, B_R=2, B_O=1, B_y=1).releases == 'two'
    with pytest.raises(ValueError, match='releases'):
        dp.alpha_split(_ag(JOINT, releases='three'))
    with pytest.raises(dp.CalibrationRefused, match='releases'):
        dp.calibrate(_ag(JOINT, releases='three'), *ctx)
    with pytest.raises(dp.CalibrationRefused, match='full-record'):
        dp.calibrate(_ag(JOINT, releases='one'), *ctx, fullrecord_sens=(100.0, 90.0, 80.0))
    assert C.release_stages(True, 'two') == [1, 2] and C.release_stages(False, 'two') == [1, 2, 'y']
    assert C.release_stages(True, 'one') == [2] and C.release_stages(False, 'one') == [2, 'y']


@pytest.mark.parametrize('B,joint', [(JOINT, True), (SEPARATE, False)])
@pytest.mark.parametrize('f1', [0.1, 0.25])
def test_sigma_one_vs_sqrt_one_minus_f1(ctx, B, joint, f1):
    """sigma_one (derived from rho_run and the stage-2 sensitivity) = the simulations' sigma_2 sqrt(1 - f1) (joint) or
    sigma_2 sqrt((1 - f1 - f_y) / (1 - f_y)) (separate; sigma_yy unchanged), after matching rho_run: the one-release
    run has n_rel one smaller, so a smaller gamma, a larger delta_DP and a rho_run larger by ~1e-4 relative."""
    two, one = _pair(ctx, B, f1=f1)
    assert two['joint'] == one['joint'] == joint
    fy = 0.1
    ratio = math.sqrt(1 - f1) if joint else math.sqrt((1 - f1 - fy) / (1 - fy))
    s2, so = two['releases']['2']['sigma_slot'], one['releases']['2']['sigma_slot']
    k = math.sqrt(one['rho_run'] / two['rho_run'])           # sigma scales as rho^-1/2
    assert 1 < k < 1 + 1e-3 and one['rho_run'] > two['rho_run']
    assert so * k == pytest.approx(s2 * ratio, rel=1e-9)
    assert so == pytest.approx(s2 * ratio, rel=1e-3)        # the simulations' shortcut, without matching rho_run
    if not joint:
        assert one['releases']['y']['sigma_slot'] * k == pytest.approx(two['releases']['y']['sigma_slot'], rel=1e-9)
    # direct derivation: the one release carries rho_run (1 - f_y [separate]) at the stage-2 sensitivity
    rho_o = one['rho_run'] * (1 if joint else 1 - fy)
    D2 = one['Delta'] if joint else one['Delta_noyy']
    assert one['releases']['2']['rho'] == pytest.approx(rho_o, rel=1e-12)
    assert so == pytest.approx(D2 / math.sqrt(2 * rho_o), rel=1e-6)


@pytest.mark.parametrize('B,n1,n2', [(JOINT, 1, 2), (SEPARATE, 2, 3)])
def test_one_release_calibration(ctx, B, n1, n2):
    two, one = _pair(ctx, B)
    assert (one['n_rel'], two['n_rel']) == (n1, n2)
    assert one['releases_schedule'] == 'one' and two['releases_schedule'] == 'two'
    assert list(one['releases']) == [str(s) for s in C.release_stages(one['joint'], 'one')]
    assert '1' not in one['releases']
    # the costs sum to at most rho_run exactly
    assert sum(Fraction(r['rho']) for r in one['releases'].values()) <= Fraction(one['rho_run'])
    # gamma = n_rel (delta_B + 2^-kappa (1 + 2^-80) + 2^-97 + xi_T), and the slack rule of kappa_run holds
    k = one['kappa']
    assert one['gamma'] == dp._ceil_float(n1 * Fraction(dp.slack_per_release(k, 2.0 ** -50, 2.0 ** -80)))
    assert one['gamma'] < two['gamma'] and one['slack_fraction'] <= 0.1
    assert one['kappa_info']['kappa_run'] <= two['kappa_info']['kappa_run']
    # every release floods at kappa; q0 and the security bound hold
    for r in one['releases'].values():
        assert dp.floods(r['sigma_c2'], r['B_tot'], k)
    assert one['q0_bits'] > one['q0_need_bits'] and one['log2_QP'] <= one['log2_QP_max']
    # the same packing as stage 2: B_tot and the entry count of release 2 at the same scale are stage 2's
    assert one['entries']['2'] == two['entries']['2']


def test_kappa_run_counts_one_release(ctx):
    """kappa_run is the smallest kappa with (1 + e^eps) n_rel slack(kappa) <= zeta delta_run, at n_rel = 1."""
    ag = _ag(JOINT, releases='one', eps_run=8.0, kappa_min=1)
    k, info = dp.choose_kappa(ag, 1)
    assert info['kappa_run'] == k
    budget = ag.zeta * ag.delta_run / (1 + math.exp(ag.eps_run))
    assert dp.slack_per_release(k, ag.delta_B, ag.sampler_xi) <= budget
    assert dp.slack_per_release(k - 1, ag.delta_B, ag.sampler_xi) > budget
    assert dp.calibrate(ag, *ctx)['kappa'] == k
    assert k <= dp.choose_kappa(_ag(JOINT, eps_run=8.0, kappa_min=1), 2)[0]


@pytest.mark.parametrize('xi', [1e-3, None])
def test_kappa_L_counts_one_release(ctx, xi):
    """With a ledger cap, kappa_L is computed for n_rel = 1 (hockey-stick: n_rel eps'(kappa, delta') within the run's
    share of E'_L; statistical distance: gamma within its share of Gamma_L)."""
    kw = dict(ledger_eps=10.0, ledger_delta=1e-6, ledger_xi=xi, kappa_min=1)
    two, one = _pair(ctx, JOINT, **kw)
    ki = one['kappa_info']
    cap = dp.ledger_capacities(10.0, 1e-6, 0.1, xi)
    share = dp.rho_tight(1.0, 0.9e-9) / cap['rho']
    if xi is None:
        assert ki['kappa_L'] == dp._kappa_for_slack(share * cap['Gamma'], 1, 2.0 ** -50, xi_T=2.0 ** -80)
    else:
        assert ki['kappa_L'] == dp._kappa_for_smudging(share * cap['E'], 1, 2.0 ** -100)
    assert ki['kappa_L'] <= two['kappa_info']['kappa_L']


def test_key_proof_calibration(ctx):
    """key_proof: B_tot over any key material within the proved bounds, for the one release as for stage 2."""
    pytest.importorskip('zk.btot_proved')
    one = dp.calibrate(_ag(JOINT, releases='one'), *ctx)
    onek = dp.calibrate(_ag(JOINT, releases='one', key_proof=True), *ctx)
    assert list(onek['releases']) == ['2'] and onek['n_rel'] == 1 and onek['kappa'] == one['kappa']
    assert onek['releases']['2']['B_tot'] > one['releases']['2']['B_tot']
    assert onek['releases']['2']['sigma_slot'] == pytest.approx(one['releases']['2']['sigma_slot'], rel=1e-3)


# ------------------------------------------------------------------------------------------------ ledger
@pytest.mark.parametrize('xi', [1e-3, None])
def test_ledger_charges_n_rel_releases(ctx, tmp_path, xi):
    kw = dict(ledger_eps=10.0, ledger_delta=1e-6, ledger_xi=xi)
    two, one = _pair(ctx, SEPARATE, **kw)
    for cal, n in ((one, 2), (two, 3)):
        assert cal['n_rel'] == n
        assert cal['ledger_cost'] == dp.run_cost(n, cal['kappa'], 2.0 ** -50, cal['rho_run'], xi,
                                                 None if xi is None else 2.0 ** -100, 2.0 ** -80)
    c1, c2 = one['ledger_cost'], two['ledger_cost']
    if xi is None:                                      # gamma = n_rel slack(kappa); kappa may drop with n_rel
        assert c1['gamma'] == dp._ceil_float(2 * Fraction(dp.slack_per_release(one['kappa'], 2.0 ** -50, 2.0 ** -80)))
        assert one['kappa'] <= two['kappa']
    else:                                               # gamma = n_rel (delta_B + delta' + xi_T); same kappa here,
        assert c1['gamma'] < c2['gamma']                # so eps' scales with n_rel exactly
        assert one['kappa'] == two['kappa']
        assert c1['eps_prime'] == pytest.approx(c2['eps_prime'] * 2 / 3, rel=1e-12)
    led = dp.Ledger(str(tmp_path / f'l{xi}.json'), eps_cap=10.0, delta_cap=1e-6, zeta=0.1, mode='filter', xi=xi,
                    delta_prime=None if xi is None else 2.0 ** -100)
    ok, why = led.admit_run(c1, 'R', 'p', meta=dict(n_rel=one['n_rel'], releases='one'))
    assert ok, why
    sp = led.spent()
    assert sp['rho'] == Fraction(c1['rho']) and sp['gamma'] == Fraction(c1['gamma'])
    assert sp['eps'] == Fraction(c1['eps_prime'])


# ------------------------------------------------------------------------------------------------ the ridge rule
@pytest.mark.parametrize('setting', ['prev', 'I', 'P', 'P0'])
def test_gate_cannot_refuse_on_one_release(setting):
    """On one release the rule's threshold is gamma_one = sigma (2 theta* sqrt p + q), and lambda_min(G + lam Psi)
    >= gamma_one, so the gate statistic is >= theta* + q / (2 sqrt p), which is >= 1 in every named setting."""
    st = dp.setting(setting)
    aL = st['alpha'] / 20 if st['alpha_L'] is None else st['alpha_L']
    p, dA = 11, 5
    q = solve.r1_unit(p, dA, aL, st['r1_mode'])
    assert st['theta_star'] + q / (2 * math.sqrt(p)) >= 1
    rng = np.random.default_rng(5)
    for n, sigma in ((30, 3.0), (300, 30.0), (3000, 3.0), (50, 300.0)):
        Z = rng.standard_normal((n, p))
        Z[:, 0] = 1
        G = Z.T @ Z + solve.masked_noise(rng, 1, p, dA, sigma)[0]
        s1 = solve.stage1_rule(G, dA, sigma, sigma, aL, st['theta_star'], st['kappa_Psi'], r1_mode=st['r1_mode'])
        assert s1['g_star'] + s1['r1'] == pytest.approx(sigma * (2 * st['theta_star'] * math.sqrt(p) + q))
        gate = np.linalg.eigvalsh(G + s1['lam'] * s1['Psi'])[0] / (2 * sigma * math.sqrt(p))
        assert gate >= (st['theta_star'] + q / (2 * math.sqrt(p))) * (1 - 1e-9)


# ------------------------------------------------------------------------------------------------ end to end
def test_toy_one_release_exact(debug_env, workdir):
    """eta = 0: one release ciphertext, whose decoded statistics are toy.json's G, c and y'y."""
    import json
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='one', **b)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, {},
                        dict(debug_no_dp=True, tau_override=data.TOY_TAU,
                             ledger_path=os.path.join(workdir, 'l_toy_one.json')))
    toy = json.load(open(TOY_JSON))
    assert R['releases'] == 'one' and R['G1'] is None and R['rel1'] is None and list(R['sigma']) == ['2']
    assert sorted(R['I']) == ['104', '221']
    assert np.abs(R['G2'] - np.array(toy['G'])).max() < 1e-10
    assert np.abs(R['c2'] - np.array(toy['c'])).max() < 1e-10
    assert abs(R['yy'] - toy['yy']) < 1e-10
    assert [r['type'] for r in R['transcript'] if r['type'] == 'release'] == ['release']
    assert list(O['debug']['final_scale']) == ['2']
    # the rule was applied to the one release with sigma_1 = sigma_2 = sigma_one
    s1 = solve.stage1_rule(R['G2'], 3, R['sigma']['2'], R['sigma']['2'], ag.alpha / 20, ag.theta_star, ag.kappa_Psi)
    assert R['stage1']['lam'] == s1['lam'] and R['stage1']['kind'] == s1['kind']


def test_toy_one_release_separate_yy(debug_env, workdir):
    """Separate mode (B_y = 5 makes y'y raise the sensitivity without the rescaling of y): the one release plus y'y's
    own release."""
    dR_, dO_, b = data.toy()
    b = dict(b, B_y=5.0)
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='one', rescale_y=False, **b)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, {},
                        dict(debug_no_dp=True, ledger_path=os.path.join(workdir, 'l_toy_one_sep.json')))
    assert not R['joint'] and R['calibration']['n_rel'] == 2 and list(R['sigma']) == ['2', 'y']
    ps = data.plaintext_stats(dR_, dO_, b['B_R'], b['B_O'], b['B_y'])
    assert np.abs(R['G2'] - ps['G']).max() < 1e-10
    assert np.abs(R['c2'] - ps['c']).max() < 1e-10
    assert abs(R['yy'] - ps['yy']) < 1e-10
    reqs = [r for r in R['transcript'] if r['type'] == 'release']
    assert len(reqs) == 2 and sorted(O['timings']['release']) == ['2', 'y']


def test_one_release_sampler_failure_refuses(debug_env, tmp_path):
    """Refusal unchanged: a sampler failure on the one release refuses it; the run's (one-release) cost stays
    charged."""
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='one', **b)
    led = tmp_path / 'l.json'
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, {}, dict(ledger_path=str(led), test_sampler_fail='release'),
                        timeout=300)
    assert 'sampler budget exhausted' in R['refused']
    assert O['timings']['release']['2'] == dict(sampler_failed=True)
    L = dp.Ledger(str(led), eps_cap=1.0, delta_cap=1e-9, zeta=0.1, mode='fixed', xi=None)
    cost = O['calibration']['ledger_cost']
    assert O['calibration']['n_rel'] == 1 and L.d['runs'][0]['n_rel'] == 1 and L.d['runs'][0]['releases'] == 'one'
    assert L.spent()['gamma'] == Fraction(cost['gamma'])


def test_one_release_bad_schedule_refused(tmp_path):
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='both', **b)
    led = tmp_path / 'l.json'
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, {}, dict(ledger_path=str(led)), timeout=300)
    assert R['refused'].startswith('Setting:') and 'releases' in R['refused']
    assert not led.exists()


def test_toy_one_release_with_key_proof(debug_env, workdir):
    pytest.importorskip('zk.hooks')
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='one', key_proof=True, **b)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, {},
                        dict(debug_no_dp=True, tau_override=data.TOY_TAU,
                             ledger_path=os.path.join(workdir, 'l_toy_one_zk.json')))
    assert 'refused' not in R and R['timings']['zk_keys_R'] > 0
    types = [r['type'] for r in R['transcript']]
    assert 'zk_keys' in types and types.count('release') == 1
    assert R['calibration']['n_rel'] == 1


class Replay:
    """numpy-Generator stand-in whose standard_normal calls return the given arrays in order (the recorded noise in
    units of its s.d.), then defer to a real generator."""

    def __init__(self, arrays, seed=0):
        self.q, self.g = list(arrays), np.random.default_rng(seed)

    def standard_normal(self, size=None):
        if self.q:
            a = self.q.pop(0)
            assert np.shape(a) == (tuple(size) if isinstance(size, tuple) else (size,)), (np.shape(a), size)
            return np.array(a, float)
        return self.g.standard_normal(size)


@pytest.fixture(scope='module')
def noise_on_one(tmp_path_factory):
    wd = tmp_path_factory.mktemp('one')
    dR_, dO_, truth, b = data.synthetic(4096, 3500, 500, 300, seed=12)
    ag = dp.Agreement(n_R_max=600, n_bar_O=4096, d_R=4, d_O=6, releases='one', **b)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, dict(solve_seed=123, Bboot=2000, keep_raw=True),
                        dict(ledger_path=str(wd / 'l.json'), keep_raw=True), timeout=900)
    return dR_, dO_, b, ag, R, O, wd


def test_one_release_end_to_end(noise_on_one):
    dR_, dO_, b, ag, R, O, wd = noise_on_one
    res = R['result']
    assert res is not None and not res['refused'] and res['theta_hat_gate'] >= 1
    assert R['n'] == 300 and R['G1'] is None and list(R['sigma']) == ['2']
    recvR = [t for d, t, f in R['raw'] if d == 'recv']
    assert recvR.count('release') == 1
    # the ledger charged the one-release cost once, at admission
    led = dp.Ledger(str(wd / 'l.json'), eps_cap=1.0, delta_cap=1e-9, zeta=0.1, mode='fixed', xi=None)
    cost = O['calibration']['ledger_cost']
    assert len(led.d['runs']) == 1 and led.d['runs'][0]['n_rel'] == 1
    assert led.spent() == dict(rho=Fraction(cost['rho']), eps=Fraction(0), gamma=Fraction(cost['gamma']))
    assert cost == dp.run_cost(1, O['calibration']['kappa'], ag.delta_B, O['calibration']['rho_run'], None, None,
                               ag.sampler_xi)
    # noise on at sigma_one
    ps = data.plaintext_stats(dR_, dO_, b['B_R'], b['B_O'], b['B_y'])
    dev = (R['G2'] - ps['G'])[5:, 5:]
    assert 0.3 * R['sigma']['2'] < np.std(dev[np.triu_indices(6)]) < 3 * R['sigma']['2']


def _common2():
    v2 = os.path.join(ROOT, 'experiments', 'v2_stats')
    if v2 not in sys.path:
        sys.path.insert(0, v2)
    return pytest.importorskip('common2')


@pytest.fixture(scope='module')
def noise_on_one_separate(tmp_path_factory):
    """Separate mode with noise on: B_y = 50 makes y'y raise the sensitivity (the one release plus y'y's own)."""
    wd = tmp_path_factory.mktemp('one_sep')
    dR_, dO_, truth, b = data.synthetic(4096, 3500, 500, 300, seed=13)
    b = dict(b, B_y=50.0)
    ag = dp.Agreement(n_R_max=600, n_bar_O=4096, d_R=4, d_O=6, releases='one', rescale_y=False, **b)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, dict(solve_seed=321, Bboot=2000, keep_raw=True),
                        dict(ledger_path=str(wd / 'l.json'), keep_raw=True), timeout=900)
    return dR_, dO_, b, ag, R, O, wd


@pytest.fixture(params=['joint', 'separate'])
def one_run(request):
    return request.getfixturevalue('noise_on_one' if request.param == 'joint' else 'noise_on_one_separate')


def test_one_release_separate_end_to_end(noise_on_one_separate):
    """sigma_yy = sigma_y in R's inference, the n_rel = 2 charge, and the separate y'y release with noise on."""
    dR_, dO_, b, ag, R, O, wd = noise_on_one_separate
    cal = O['calibration']
    assert not R['joint'] and cal['n_rel'] == 2 and list(R['sigma']) == ['2', 'y']
    s2, sy = R['sigma']['2'], R['sigma']['y']
    assert sy > 3 * s2                                    # the two releases have very different s.d.s
    recvR = [t for d, t, f in R['raw'] if d == 'recv']
    assert recvR.count('release') == 2
    led = dp.Ledger(str(wd / 'l.json'), eps_cap=1.0, delta_cap=1e-9, zeta=0.1, mode='fixed', xi=None)
    assert led.d['runs'][0]['n_rel'] == 2 and led.d['runs'][0]['releases'] == 'one'
    assert cal['ledger_cost'] == dp.run_cost(2, cal['kappa'], ag.delta_B, cal['rho_run'], None, None, ag.sampler_xi)
    assert led.spent()['gamma'] == Fraction(cal['ledger_cost']['gamma'])
    ps = data.plaintext_stats(dR_, dO_, b['B_R'], b['B_O'], b['B_y'])
    dev = (R['G2'] - ps['G'])[5:, 5:]
    assert 0.3 * s2 < np.std(dev[np.triu_indices(6)]) < 3 * s2
    assert abs(R['yy'] - ps['yy']) < 6 * sy                 # y'y carries the y release's noise (one draw)
    res = R['result']
    assert not res['refused']
    # U_yy computed directly with sigma_yy = sigma_y (alpha_U = alpha / 20)
    aU = ag.alpha / 20
    from scipy.stats import norm
    U = min(R['yy'] + norm.ppf(1 - aU / 2) * sy + ag.B_y ** 2 * math.sqrt(R['n'] * math.log(2 / aU) / 2),
            R['n'] * ag.B_y ** 2)
    assert res['U_yy'] == pytest.approx(U, rel=1e-12)
    assert res['interval_labels']['schedule'] == 'one'
    # publication: the event n_rel delta_B = 2 delta_B
    from dataclasses import replace
    out = publish.publish_from_run(replace(ag, publish=True), R, sampler='float', rng=np.random.default_rng(1),
                                   boot_rng=np.random.default_rng(2), Bboot=200)
    assert out['release']['calibration']['delta_B_event'] == pytest.approx(2 * ag.delta_B)
    assert out['release']['stage1'] is None


def test_replay_matches_plaintext_one_release_estimator(one_run, ctx):
    """The encrypted path's ridge (lambda, Psi, L_hat), gate and estimate equal the plaintext one-release estimator
    experiments/v2_stats/common2.py ssp1_estimate (an independent implementation: scommon.stage1_vec and
    v31_eval stage2_solve) fed the noise recorded in R's decoded release, joint and separate.  The interval
    comparison through common2.infer_one is a WIRING check only (it calls the same solve.stage2_infer with the same
    seed); test_inference_independent checks the inference itself."""
    c2 = _common2()
    dR_, dO_, b, ag, R, O, wd = one_run
    joint = R['joint']
    p, dA = 11, 5
    sig = R['sigma']['2']
    sig_yy = sig if joint else R['sigma']['y']
    assert c2.ev.F_Y == ag.f_y                             # ssp1_sigmas' separate branch uses ev.F_Y
    aL, aU, _ = dp.alpha_split(ag)
    st = c2.cs.make_setting(ag.f1, ag.theta_star, aL, ag.r1_mode, kappa_Psi=ag.kappa_Psi, alpha=ag.alpha, alpha_U=aU)
    fy = ag.f_y
    ratio = math.sqrt(1 - st['f1']) if joint else math.sqrt((1 - st['f1'] - fy) / (1 - fy))
    # the simulations' sigma for the same agreement (two-release calibration rescaled): sigma_one to ~1e-4
    two = dp.calibrate(dp.Agreement(**{**ag.__dict__, 'releases': 'two'}), *ctx)
    two_cal = dict(joint=joint, sigma2=two['releases']['2']['sigma_slot'],
                   sigma_yy=two['releases']['2' if joint else 'y']['sigma_slot'])
    sim = c2.ssp1_sigmas(two_cal, st)
    assert sim['sigma'] == pytest.approx(sig, rel=1e-3) and sim['sigma_yy'] == pytest.approx(sig_yy, rel=1e-3)
    # the same sigmas and the recorded noise
    cal = dict(joint=joint, sigma2=sig / ratio, sigma_yy=sig_yy)
    sg = c2.ssp1_sigmas(cal, st)
    s_ssp, s_yy = sg['sigma'], sg['sigma_yy']
    assert s_ssp == pytest.approx(sig, rel=1e-14) and s_yy == sig_yy
    ps = data.plaintext_stats(dR_, dO_, b['B_R'], b['B_O'], b['B_y'])
    G = ps['G'].copy()
    G[:dA, :dA] = R['A']                                   # R's exact block (the release has no noise there)
    E = R['G2'] - G
    assert np.array_equal(E[:dA, :dA], np.zeros((dA, dA))) and np.allclose(E, E.T, atol=0)
    rng = Replay([np.triu(E, 1)[None] / s_ssp, np.diag(E)[None] / s_ssp, (R['c2'] - ps['c'])[None] / s_ssp,
                  np.array([R['yy'] - ps['yy']]) / s_yy])
    out = c2.ssp1_estimate(G[None], ps['c'][None], np.array([ps['yy']]), dA, cal, st, rng)
    assert not rng.q
    assert np.allclose(out['G2'][0], R['G2'], rtol=1e-13, atol=1e-10)
    assert out['yy2'][0] == pytest.approx(R['yy'], rel=1e-12)
    s1 = R['stage1']
    assert out['s1']['kind'][0] == s1['kind']
    assert out['s1']['lam'][0] == pytest.approx(s1['lam'], rel=1e-9)
    assert out['s1']['L_hat'][0] == pytest.approx(s1['L_hat'], rel=1e-9, abs=1e-9)
    assert not out['refused'][0] and not R['result']['refused']
    res = R['result']
    assert np.allclose(out['theta'][0], res['theta'], rtol=1e-8, atol=1e-12)
    # wiring of the inference (sigma, sigma_yy, L_hat, the alphas): same function, same seed
    s1r = dict(lam=out['s1']['lam'][0], Psi=out['s1']['Psi'][0], L_hat=out['s1']['L_hat'][0])
    ref = c2.infer_one(out['G2'][0], out['c2'][0], out['yy2'][0], R['n'], dA, s1r, s_ssp, s_yy, ag.B_y, st,
                       np.random.default_rng(opts_seed(R)))
    assert ref['theta_hat_gate'] == pytest.approx(res['theta_hat_gate'], rel=1e-9)
    for k in ('theta', 'Vmech', 'half_theta', 'half_beta_guaranteed', 'half_beta_model'):
        assert np.allclose(ref[k], res[k], rtol=1e-7, atol=1e-12), k
    for k in ('RSS', 'U_yy', 'B_beta'):
        assert ref[k] == pytest.approx(res[k], rel=1e-8), k


def opts_seed(R):
    return 123 if R['joint'] else 321


def test_inference_independent(one_run):
    """R's inference on the one release against a direct computation with its own code and its own random numbers:
    theta and the gate exactly; the Wald half-widths against an independent Monte Carlo of the mechanism's s.d. at
    sigma_one around the same release (lambda fixed, 40,000 draws; bootstrap and Monte Carlo errors ~1-2%); U_yy,
    B_beta, the bias bound and the bias-aware half-widths from their formulas (with the independent Vmech)."""
    from scipy.optimize import brentq
    from scipy.stats import norm
    dR_, dO_, b, ag, R, O, wd = one_run
    res, s1 = R['result'], R['stage1']
    p, dA, n = 11, 5, R['n']
    sig = R['sigma']['2']
    sig_yy = sig if R['joint'] else R['sigma']['y']
    G2, c2, yy2 = R['G2'], R['c2'], R['yy']
    lam, Psi = s1['lam'], np.asarray(s1['Psi'])
    Gl = G2 + lam * Psi
    th = np.linalg.solve(Gl, c2)
    assert np.allclose(th, res['theta'], rtol=1e-9, atol=1e-12)
    assert res['theta_hat_gate'] == pytest.approx(np.linalg.eigvalsh(Gl)[0] / (2 * sig * math.sqrt(p)), rel=1e-12)
    # independent Monte Carlo of the mechanism around the release (own generator, own noise construction)
    rng = np.random.default_rng(987654)
    D = 40_000
    mask = np.ones((p, p), bool)
    mask[:dA, :dA] = False
    iu = np.triu_indices(p)
    ths = np.empty((D, p))
    for k in range(D):
        U = np.zeros((p, p))
        U[iu] = rng.normal(0.0, sig, len(iu[0]))
        U = (U + np.triu(U, 1).T) * mask
        ths[k] = np.linalg.solve(Gl + U, c2 + rng.normal(0.0, sig, p))
    Vmc = np.cov(ths, rowvar=False)
    aL, aU, aCI = dp.alpha_split(ag)
    z = norm.ppf(1 - aCI / 2)
    assert np.allclose(res['half_theta'], z * np.sqrt(np.diag(Vmc)), rtol=0.05)
    # bias-aware: U_yy, B_beta, the bias bound and cv_alpha from their formulas
    U = min(yy2 + norm.ppf(1 - aU / 2) * sig_yy + ag.B_y ** 2 * math.sqrt(n * math.log(2 / aU) / 2), n * ag.B_y ** 2)
    assert res['U_yy'] == pytest.approx(U, rel=1e-12)
    Bb = min(ag.B_beta_pub, math.sqrt(U / s1['L_hat']) if s1['L_hat'] > 0 else math.inf)
    assert res['B_beta'] == pytest.approx(Bb, rel=1e-12)
    P2 = np.linalg.inv(Gl)
    bbar = lam * np.linalg.norm(Psi @ P2, axis=0) * Bb
    Vg = Vmc + float(ag.B_y) ** 2 * P2 @ G2 @ P2
    sd = np.sqrt(np.diag(Vg))

    def cv(t):
        t = abs(t)
        return brentq(lambda c: norm.cdf(c - t) - norm.cdf(-c - t) - (1 - aCI), 0.0, t + 10.0)
    half = np.array([cv(bbar[j] / sd[j]) * sd[j] if np.isfinite(bbar[j]) else np.inf for j in range(p)])
    fin = np.isfinite(half)
    assert np.array_equal(fin, np.isfinite(res['half_beta_guaranteed']))
    assert np.allclose(half[fin], res['half_beta_guaranteed'][fin], rtol=0.03)
    # the labels: the ridge is on in both fixtures, so the bias-aware interval is not claimed as guaranteed
    lab = res['interval_labels']
    assert lab['ridge_on'] == (lam > 0)
    assert lab['half_beta_guaranteed'] == ('ridge on: not proved, simulation evidence only' if lam > 0
                                           else 'ridge off: guaranteed (S11b)')


def test_replay_ridge_on_O_branch():
    """Psi = Pi_O (A well conditioned, B nearly singular): the encrypted path's functions as R calls them
    (solve.assemble, stage1_rule with sigma_1 = sigma_2 = sigma_one, stage2_infer) against the plaintext one-release
    estimator (common2.ssp1_estimate) on the same recorded noise."""
    c2 = _common2()
    rng0 = np.random.default_rng(42)
    p, dA, n = 11, 5, 5000
    Z = rng0.standard_normal((n, p))
    Z[:, 0] = 1.0
    Z[:, dA + 1] = Z[:, dA] + 1e-3 * rng0.standard_normal(n)      # O's block nearly singular
    G = Z.T @ Z
    c = Z.T @ (Z @ (0.1 * np.ones(p)) + rng0.standard_normal(n))
    yy = float(np.sum((Z @ (0.1 * np.ones(p))) ** 2) + n)
    ag = dp.Agreement(n_R_max=n, n_bar_O=8192, d_R=4, d_O=6, B_R=5.0, B_O=5.0, B_y=3.0, releases='one')
    aL, aU, _ = dp.alpha_split(ag)
    st = c2.cs.make_setting(ag.f1, ag.theta_star, aL, ag.r1_mode, kappa_Psi=ag.kappa_Psi, alpha=ag.alpha, alpha_U=aU)
    sig = 20.0
    cal = dict(joint=True, sigma2=sig / math.sqrt(1 - st['f1']))
    s = c2.ssp1_sigmas(cal, st)['sigma']
    E = solve.masked_noise(np.random.default_rng(7), 1, p, dA, s)[0]
    f = s * np.random.default_rng(8).standard_normal(p)
    g = s * float(np.random.default_rng(9).standard_normal())
    # R's path
    G2, c2v, yy2 = G + E, c + f, yy + g
    Bt = np.triu(G2[dA:, dA:])
    Gr = solve.assemble(G[:dA, :dA], Bt, G2[:dA, dA:])
    assert np.allclose(Gr, G2, rtol=0, atol=1e-9)
    s1 = solve.stage1_rule(Gr, dA, s, s, aL, ag.theta_star, ag.kappa_Psi, r1_mode=ag.r1_mode)
    assert s1['kind'] == 'O' and s1['lam'] > 0
    res = solve.stage2_infer(Gr, c2v, yy2, n, dA, s1, s, s, ag.B_y, ag.alpha, aL, aU, ag.B_beta_pub,
                             np.random.default_rng(5), Bboot=500)
    assert not res['refused'] and res['theta_hat_gate'] >= ag.theta_star
    # plaintext estimator on the same noise
    rp = Replay([np.triu(E, 1)[None] / s, np.diag(E)[None] / s, f[None] / s, np.array([g]) / s])
    out = c2.ssp1_estimate(G[None], c[None], np.array([yy]), dA, cal, st, rp)
    assert not rp.q
    assert out['s1']['kind'][0] == 'O'
    assert out['s1']['lam'][0] == pytest.approx(s1['lam'], rel=1e-9)
    assert np.array_equal(out['s1']['Psi'][0], s1['Psi'])
    assert np.allclose(out['theta'][0], res['theta'], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize('tamper', ['add_stage1', 'n_rel', 'ledger_cost'])
def test_R_checks_the_schedule(debug_env, tmp_path, tamper):
    """R recomputes Calibrate and refuses public parameters whose release keys, n_rel or charge differ."""
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='one', **b)
    with pytest.raises(RuntimeError, match='release schedule mismatch'):
        protocol.run(ag, C.CKKSParams(), dR_, dO_, {},
                     dict(debug_no_dp=True, test_tamper_pub=tamper, ledger_path=str(tmp_path / 'l.json')), timeout=300)


def test_O_refuses_a_stage1_request_in_one_release_mode(debug_env, tmp_path):
    """A request for stage 1 (not in the one-release schedule) is refused by O and nothing is sent; the run's
    (one-release) cost stays charged."""
    dR_, dO_, b = data.toy()
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='one', **b)
    led = tmp_path / 'l.json'
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, dict(test_request_stage=1),
                        dict(ledger_path=str(led)), timeout=300)
    assert 'release 1 not in the schedule' in R['refused']
    types = [r['type'] for r in O['transcript'] if r['dir'] == 'sent']
    assert 'release' not in types and types[-1] == 'refuse'
    assert dp.Ledger(str(led), eps_cap=1.0, delta_cap=1e-9, zeta=0.1, mode='fixed', xi=None).d['runs'][0]['n_rel'] == 1


def test_publication_one_release(noise_on_one):
    """Researcher-side publication with one release: one published vector (stage 2's layout) carrying the whole
    rho_pub, and the ridge rule applied to it with the total noise (sigma_one + E_R) and sigma_A = sigma_R."""
    from dataclasses import replace
    dR_, dO_, b, ag, R, O, wd = noise_on_one
    agp = replace(ag, publish=True, eps_pub=1.0, delta_pub=1e-9)
    out = publish.publish_from_run(agp, R, sampler='float', rng=np.random.default_rng(1),
                                   boot_rng=np.random.default_rng(2), Bboot=500)
    rel, cal = out['release'], out['release']['calibration']
    assert rel['stage1'] is None and cal['schedule'] == 'one' and list(cal['releases']) == ['2']
    assert cal['releases']['2']['rho'] == cal['rho_pub'] and cal['sigma_R1'] == cal['sigma_R2']
    assert cal['delta_B_event'] == pytest.approx(1 * ag.delta_B)            # n_rel = 1
    two = publish.calibrate_pub(replace(agp, releases='two'))
    assert cal['sigma_R2'] < two['sigma_R2']
    est = out['estimate']
    ts = est['sigmas']
    G2, c2v, yy2 = publish.from_vector(rel['stage2'], R['n'], 11, 2)
    s1 = solve.stage1_rule(G2, 5, ts['sigma2'], ts['sigma2'], dp.alpha_split(ag)[0], ag.theta_star, ag.kappa_Psi,
                           r1_mode=ag.r1_mode, sigma_A1=ts['sigma_A2'])
    assert est['stage1']['lam'] == s1['lam'] and est['stage1']['kind'] == s1['kind']
    assert est['result'] is not None and 'theta' in est['result']
    # the default two-release publication is unchanged by the schedule field
    assert publish.calibrate_pub(replace(agp, releases='two'))['schedule'] == 'two'
