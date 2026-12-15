"""The rescaling of the response (Agreement.rescale_y, the default; vfr/dp.py y_scale).

Calibrate rescales y by the public a = min(1, sqrt((r + 2o) / w)) (r = B_R^2, o = B_O^2, w = B_y^2), so y'y is always
free and every one-release run makes exactly one release; R reports in the original units of y (solve.unscale_y).

  * a is computed correctly, and y'y is free at the bound a B_y (delta_rep) for every bound triple;
  * Calibrate: n_rel = 1 ('one') and 2 ('two') for every bound triple; it equals Calibrate at the bound a B_y without
    rescaling; with a = 1 it equals the earlier Calibrate; rescale_y=False keeps the earlier separate release;
  * the noise on B and C drops by a in the third regime (joint before) and by a sqrt(1 - f_y) (separate before);
  * the ridge rule depends on G and its noise only; unscale_y maps the estimate, the intervals and the bounds back,
    and the mapped values satisfy the formulas of stage2_infer in the original units;
  * end to end (R and O as processes, noise on, a < 1): one release ciphertext, O encodes a y, R's estimate and
    intervals are in the original units and equal a replay of the scaled release; the publication applies the same a.
"""
import math
import os
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from vfr import common as C
from vfr import data, dp, protocol, publish, solve


def _triples(n=400, seed=0):
    rng = np.random.default_rng(seed)
    out = [(math.sqrt(2), 1.0, b) for b in (0.5, 1.0, 1.9, 2.0, 2.0000001, 2.5, 2.83, 3.0, 3.4, 5.2, 50.0)]
    out += [(5.59, 6.24, 2.89), (1.5, 1.0, 5.0), (3.0, 0.5, 1.0), (1.0, 3.0, 0.2), (10.0, 0.1, 0.5)]
    out += [tuple(float(math.exp(v)) for v in (rng.uniform(-1, 3), rng.uniform(-2, 3), rng.uniform(-3, 5)))
            for _ in range(n)]
    return out


@pytest.fixture(scope='module')
def ctx():
    return _ctx()


def _ag(B_R, B_O, B_y, **kw):
    base = dict(n_R_max=2000, n_bar_O=4096, d_R=4, d_O=6, delta_run=1e-9, B_R=B_R, B_O=B_O, B_y=B_y)
    base.update(kw)
    return dp.Agreement(**base)


# ------------------------------------------------------------------------------------------------ a and Delta
@pytest.mark.parametrize('B', _triples(60))
def test_y_scale_value(B):
    B_R, B_O, B_y = B
    r, o, w = B_R ** 2, B_O ** 2, B_y ** 2
    a = dp.y_scale(*B)
    if w <= r + 2 * o:
        assert a == 1.0
    else:
        assert 0 < a < 1 and (a * B_y) ** 2 == pytest.approx(r + 2 * o, rel=1e-14)
    assert dp.y_scale_of(_ag(*B)) == a and dp.y_scale_of(_ag(*B, rescale_y=False)) == 1.0


def test_yy_free_after_rescaling():
    """delta_rep at a B_y: including y'y does not raise the sensitivity, for every bound triple (the joint test of
    Calibrate, Delta - Delta_noyy <= 1e-9 Delta, holds with equality in all of them)."""
    for B_R, B_O, B_y in _triples(2000, seed=1):
        a = dp.y_scale(B_R, B_O, B_y)
        D, Dn = dp.delta_rep(B_R, B_O, a * B_y)
        assert D - Dn <= 1e-9 * D, (B_R, B_O, B_y)


def test_scaled_agreement_bounds():
    ag = _ag(math.sqrt(2), 1.0, 3.0, sigma_bar2=4.0, B_beta_pub=7.0)
    a = dp.y_scale_of(ag)
    s = dp.scaled_agreement(ag)
    assert a == pytest.approx(2 / 3, rel=1e-15)
    assert s.B_y == a * 3.0 and s.sigma_bar2 == a * a * 4.0 and s.B_beta_pub == a * 7.0 and not s.rescale_y
    assert dp.sigma_bar2_of(s) == pytest.approx(a * a * dp.sigma_bar2_of(ag), rel=1e-15)
    assert dp.y_scale_of(s) == 1.0                      # applied once
    s1 = dp.scaled_agreement(_ag(math.sqrt(2), 1.0, 1.5))
    assert s1 == _ag(math.sqrt(2), 1.0, 1.5, rescale_y=False)


# ------------------------------------------------------------------------------------------------ Calibrate
@pytest.mark.parametrize('B', _triples(25, seed=2))
def test_n_rel_one_for_every_bound_triple(ctx, B):
    one = dp.calibrate(_ag(*B, releases='one'), *ctx)
    two = dp.calibrate(_ag(*B), *ctx)
    a = dp.y_scale(*B)
    for cal, n in ((one, 1), (two, 2)):
        assert cal['joint'] and cal['n_rel'] == n and cal['y_scale'] == a
        assert cal['B_y_scaled'] == pytest.approx(a * B[2], rel=1e-15)
        assert cal['Delta'] == cal['Delta_noyy']
    assert list(one['releases']) == ['2'] and list(two['releases']) == ['1', '2']


@pytest.mark.parametrize('B', [(math.sqrt(2), 1.0, 3.0), (1.5, 1.0, 5.0), (math.sqrt(2), 1.0, 2.5),
                               (5.59, 6.24, 2.89)])
@pytest.mark.parametrize('releases', ['one', 'two'])
def test_calibrate_equals_calibrate_at_a_By(ctx, B, releases):
    """Calibrate with the rescaling = Calibrate at the bound a B_y without it (all releases, sigma_c^2 exactly)."""
    a = dp.y_scale(*B)
    x = dp.calibrate(_ag(*B, releases=releases), *ctx)
    y = dp.calibrate(_ag(B[0], B[1], a * B[2], releases=releases, rescale_y=False), *ctx)
    for k in ('Delta', 'Delta_noyy', 'Delta_y', 'n_rel', 'rho_run', 'kappa', 'Omega_V', 'ledger_cost'):
        assert x[k] == y[k], k
    assert {s: r['sigma_c2'] for s, r in x['releases'].items()} == {s: r['sigma_c2'] for s, r in y['releases'].items()}


def test_a_one_is_the_earlier_calibrate(ctx):
    """With a = 1 the rescaling changes nothing (rescale_y on and off give the same calibration)."""
    B = (5.59, 6.24, 2.89)
    for rel in ('one', 'two'):
        x = dp.calibrate(_ag(*B, releases=rel), *ctx)
        y = dp.calibrate(_ag(*B, releases=rel, rescale_y=False), *ctx)
        assert x['y_scale'] == 1.0 and x == y


def test_rescale_off_keeps_the_separate_release(ctx):
    cal = dp.calibrate(_ag(1.5, 1.0, 5.0, releases='one', rescale_y=False), *ctx)
    assert not cal['joint'] and cal['n_rel'] == 2 and cal['y_scale'] == 1.0 and list(cal['releases']) == ['2', 'y']


@pytest.mark.parametrize('B_y,joint_before', [(2.5, True), (2.8, True), (3.0, False), (3.4, False)])
def test_noise_on_B_C_drops_by_a(ctx, B_y, joint_before):
    """Third regime (w > r + 2o): Delta ~ B_y, so the one release's s.d. drops by a when y'y was already free, and by
    a sqrt(1 - f_y) when it had its own release (the whole budget now goes to the one release).  The relative noise
    on c is unchanged (joint before: sigma / a on c in the original units)."""
    B = (math.sqrt(2), 1.0, B_y)
    new = dp.calibrate(_ag(*B, releases='one'), *ctx)
    old = dp.calibrate(_ag(*B, releases='one', rescale_y=False), *ctx)
    a = new['y_scale']
    assert a < 1 and old['joint'] == joint_before and new['joint']
    expect = a * (1.0 if joint_before else math.sqrt(1 - 0.1))
    ratio = new['releases']['2']['sigma_slot'] / old['releases']['2']['sigma_slot']
    k = math.sqrt(new['rho_run'] / old['rho_run'])           # n_rel 2 -> 1 changes gamma, hence rho_run (~1e-4)
    assert ratio * k == pytest.approx(expect, rel=1e-6)
    assert ratio == pytest.approx(expect, rel=1e-3)
    if joint_before:
        assert ratio * k / a == pytest.approx(1.0, rel=1e-6)  # noise on c in the original units: unchanged


def test_fullrecord_calibration_is_not_rescaled(ctx):
    """The full-record baseline circuit is calibrated with the caller's sensitivities (no rescaling)."""
    ag = _ag(math.sqrt(2), 1.0, 3.0)
    cal = dp.calibrate(ag, *ctx, fullrecord_sens=(20.0, 18.0, 5.0))
    assert cal['y_scale'] == 1.0 and cal['Delta'] == 20.0


# ------------------------------------------------------------------------------------------------ R's mapping back
def _release(seed=0, n=400, p=6, dA=3):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([np.ones(n), rng.standard_normal((n, p - 1)) / math.sqrt(p)])
    y = np.clip(Z @ rng.standard_normal(p) + rng.standard_normal(n), -3.0, 3.0)
    return Z.T @ Z, Z.T @ y, float(y @ y), n, p, dA


def test_unscale_y_maps_back():
    G, c, yy, n, p, dA = _release()
    a, B_y, sig = 0.6, 3.0, 4.0
    rng = np.random.default_rng(5)
    E = solve.masked_noise(rng, 1, p, dA, sig)[0]
    G2, c2s, yy2s = G + E, a * c + sig * rng.standard_normal(p), a * a * yy + sig * rng.standard_normal()
    aL, aU = 0.0025, 0.0025
    s1 = solve.stage1_rule(G2, dA, sig, sig, aL, 2.5, 2.0, r1_mode='union')
    # (the rule's inputs are G2, sigma and the setting: nothing in the units of y)
    rs = solve.stage2_infer(G2, c2s, yy2s, n, dA, s1, sig, sig, a * B_y, 0.05, aL, aU, a * 10.0,
                            np.random.default_rng(9), Bboot=300)
    ro = solve.unscale_y(rs, a)
    assert not rs['refused'] and ro['y_scale'] == a and rs is not ro
    # estimate and intervals: divided by a, so theta'/a +- h'/a covers t iff theta' +- h' covers a t
    th = np.linalg.solve(G2 + s1['lam'] * s1['Psi'], c2s / a)
    assert np.allclose(ro['theta'], th, rtol=1e-12)
    for k in ('half_theta', 'half_beta_guaranteed', 'half_beta_model', 'bbar', 'shrinkage'):
        assert np.allclose(ro[k] * a, rs[k], rtol=1e-14), k
    for t in np.linspace(-3, 3, 61):
        assert ((np.abs(ro['theta'] - t) <= ro['half_theta'])
                == (np.abs(rs['theta'] - a * t) <= rs['half_theta'])).all()
    # the mapped values satisfy stage2_infer's formulas in the ORIGINAL units (bounds B_y, B_pub, sigma_bar^2 = B_y^2;
    # y'y and its noise s.d. divided by a^2)
    yy_o, syy_o = yy2s / a ** 2, sig / a ** 2
    U = min(yy_o + norm.ppf(1 - aU / 2) * syy_o + B_y ** 2 * math.sqrt(n * math.log(2 / aU) / 2), n * B_y ** 2)
    assert ro['U_yy'] == pytest.approx(U, rel=1e-12)
    Bb = min(10.0, math.sqrt(U / s1['L_hat'])) if s1['L_hat'] > 0 else 10.0
    assert ro['B_beta'] == pytest.approx(Bb, rel=1e-12)
    assert np.allclose(ro['bbar'], s1['lam'] * np.linalg.norm(s1['Psi'] @ ro['P2'], axis=0) * Bb, rtol=1e-12)
    PGP = ro['P2'] @ G2 @ ro['P2']
    assert ro['sigma_bar2'] == pytest.approx(B_y ** 2, rel=1e-14)
    assert np.allclose(ro['V_guaranteed'], ro['Vmech'] + B_y ** 2 * PGP, rtol=1e-12)
    assert np.allclose(ro['V_model'], ro['Vmech'] + ro['s2'] * PGP, rtol=1e-12)
    assert np.allclose(ro['half_theta'], ro['z'] * np.sqrt(np.diag(ro['Vmech'])), rtol=1e-12)
    assert ro['RSS'] == pytest.approx(yy_o - (c2s / a) @ th - s1['lam'] * th @ s1['Psi'] @ th, rel=1e-9)
    assert ro['theta_hat_gate'] == rs['theta_hat_gate'] and np.array_equal(ro['P2'], rs['P2'])
    # a = 1: the same values
    r1 = solve.unscale_y(rs, 1.0)
    assert all(np.array_equal(r1[k], rs[k]) for k in rs) and r1['y_scale'] == 1.0
    assert solve.unscale_y(None, a) is None


# ------------------------------------------------------------------------------------------------ end to end
def test_toy_rescaled_exact(debug_env, workdir):
    """eta = 0, B_y = 5 on the toy example (w = 25 > r + 2o = 7): one release ciphertext whose decoded statistics are
    G, a c and a^2 y'y exactly (O encodes the clipped y times a), and n_rel = 1 where the earlier behaviour had 2."""
    dR_, dO_, b = data.toy()
    b = dict(b, B_y=5.0)
    ag = dp.Agreement(n_R_max=4, n_bar_O=6, d_R=2, d_O=2, releases='one', **b)
    a = dp.y_scale(b['B_R'], b['B_O'], b['B_y'])
    assert a == pytest.approx(math.sqrt(7) / 5, rel=1e-15)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, {},
                        dict(debug_no_dp=True, ledger_path=os.path.join(workdir, 'l_toy_rescaled.json')))
    assert R['joint'] and R['calibration']['n_rel'] == 1 and R['y_scale'] == a and list(R['sigma']) == ['2']
    assert [r['type'] for r in R['transcript'] if r['type'] == 'release'] == ['release']
    ps = data.plaintext_stats(dR_, dO_, b['B_R'], b['B_O'], b['B_y'])
    assert np.abs(R['G2'] - ps['G']).max() < 1e-10
    assert np.abs(R['c2'] - a * ps['c']).max() < 1e-10
    assert abs(R['yy'] - a * a * ps['yy']) < 1e-10
    old = dp.calibrate(replace(ag, rescale_y=False), *_ctx())
    assert not old['joint'] and old['n_rel'] == 2


def _ctx():
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    return ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck)


@pytest.fixture(scope='module')
def rescaled_run(tmp_path_factory):
    """Noise on, B_y = 50 (third regime): a = sqrt(r + 2o) / 50 < 1, one release."""
    wd = tmp_path_factory.mktemp('rescale')
    dR_, dO_, truth, b = data.synthetic(4096, 3500, 500, 300, seed=14)
    b = dict(b, B_y=50.0)
    ag = dp.Agreement(n_R_max=600, n_bar_O=4096, d_R=4, d_O=6, releases='one', **b)
    R, O = protocol.run(ag, C.CKKSParams(), dR_, dO_, dict(solve_seed=77, Bboot=2000, keep_raw=True),
                        dict(ledger_path=str(wd / 'l.json'), keep_raw=True), timeout=900)
    return dR_, dO_, b, ag, R, O


def test_end_to_end_one_release_in_original_units(rescaled_run):
    dR_, dO_, b, ag, R, O = rescaled_run
    a = dp.y_scale(b['B_R'], b['B_O'], b['B_y'])
    cal = R['calibration']
    assert 0 < a < 1 and R['y_scale'] == a and cal['y_scale'] == a and O['calibration']['y_scale'] == a
    assert R['joint'] and cal['n_rel'] == 1 and list(R['sigma']) == ['2']
    assert [t for d, t, f in R['raw'] if d == 'recv'].count('release') == 1
    sig = R['sigma']['2']
    ps = data.plaintext_stats(dR_, dO_, b['B_R'], b['B_O'], b['B_y'])
    p, dA = 11, 5
    G = ps['G'].copy()
    G[:dA, :dA] = R['A']
    # the released c is a c + noise with the release's s.d. (exact encoding: test_toy_rescaled_exact)
    f = R['c2'] - a * ps['c']
    E = (R['G2'] - G)[dA:, dA:]
    assert 0.3 * sig < np.std(np.concatenate([f, E[np.triu_indices(p - dA)]])) < 3 * sig
    # the rule on G2 with sigma_one; the estimate in the original units
    aL, aU, _ = dp.alpha_split(ag)
    s1 = solve.stage1_rule(R['G2'], dA, sig, sig, aL, ag.theta_star, ag.kappa_Psi, r1_mode=ag.r1_mode)
    assert s1['lam'] == R['stage1']['lam'] and s1['kind'] == R['stage1']['kind']
    res = R['result']
    assert not res['refused'] and res['y_scale'] == a
    th = np.linalg.solve(R['G2'] + s1['lam'] * s1['Psi'], R['c2']) / a
    assert np.allclose(res['theta'], th, rtol=1e-9, atol=1e-12)
    # a replay of R's inference in the scaled units (bounds a B_y, sigma_bar^2 = a^2 B_y^2), mapped back
    ags = dp.scaled_agreement(ag)
    ref = solve.stage2_infer(R['G2'], R['c2'], R['yy'], R['n'], dA, s1, sig, sig, ags.B_y, ags.alpha, aL, aU,
                             ags.B_beta_pub, np.random.default_rng(77), Bboot=2000, intervals=True,
                             sigma_bar2=dp.sigma_bar2_of(ags))
    ref = solve.unscale_y(ref, a)
    for k in ('theta', 'half_theta', 'half_beta_guaranteed', 'half_beta_model', 'Vmech'):
        assert np.allclose(ref[k], res[k], rtol=1e-10, atol=1e-14), k
    for k in ('U_yy', 'RSS', 'B_beta', 'sigma_bar2'):
        assert ref[k] == pytest.approx(res[k], rel=1e-10), k
    assert res['sigma_bar2'] == pytest.approx(b['B_y'] ** 2, rel=1e-12)
    # the estimate is close to the plaintext OLS of the original y (n = 300, ridge possibly on): same units
    ols = np.linalg.solve(ps['G'], ps['c'])
    assert np.abs(res['theta'] - ols).max() < 20 * np.abs(ols).max() + 5.0


def test_publication_applies_the_same_a(rescaled_run):
    """Researcher-side publication: the full-record sensitivity at a B_y, the published statistics in the units of
    the protocol's release, the estimate reported in the original units."""
    dR_, dO_, b, ag, R, O = rescaled_run
    agp = replace(ag, publish=True)
    a = R['y_scale']
    out = publish.publish_from_run(agp, R, sampler='float', rng=np.random.default_rng(1),
                                   boot_rng=np.random.default_rng(2), Bboot=200)
    cal = out['release']['calibration']
    assert cal['y_scale'] == a and cal['B_y_scaled'] == pytest.approx(a * b['B_y'], rel=1e-15)
    sens = publish.full_record_sensitivity(b['B_R'], b['B_O'], a * b['B_y'], ag.d_R, ag.d_O)
    assert cal['sensitivity']['Delta2'] == sens['Delta2']
    assert cal['sensitivity']['Delta2'] < publish.full_record_sensitivity(b['B_R'], b['B_O'], b['B_y'], ag.d_R,
                                                                          ag.d_O)['Delta2']
    est = out['estimate']['result']
    assert est['y_scale'] == a and not est['refused']
    assert est['sigma_bar2'] == pytest.approx(b['B_y'] ** 2, rel=1e-12)
    # theta from the published release, mapped back: (G~ + lam Psi)^-1 c~ / a
    G2, c2, _ = publish.from_vector(out['release']['stage2'], R['n'], 11, 2)
    s1 = out['estimate']['stage1']
    assert np.allclose(est['theta'], np.linalg.solve(G2 + s1['lam'] * s1['Psi'], c2) / a, rtol=1e-9)
    # the publication refuses an agreement whose rescaling differs from the one it was calibrated for
    with pytest.raises(ValueError):
        publish.infer_published(replace(agp, rescale_y=False), out['release'],
                                publish.protocol_sigmas(R['sigma'], R['joint']))
