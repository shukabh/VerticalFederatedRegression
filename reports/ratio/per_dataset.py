"""Per-dataset check (fold 0, eps = 1, setting I) of the ratio proposition.
For each dataset: sigma1, sigma2, rho, s, threshold ratio rho*_gamma, eigenvalue shifts delta(sigma) = lmin(G) - E lmin(G + sigma W)
at sigma1 and sigma_o (Monte Carlo), the data-dependent critical ratio rho*_lambda, Monte Carlo of both ridge rules
(means/medians, Psi kinds, Pr[lam_o >= lam]), the first-order risk R(lam, sigma) = mse_test(theta_lam) + sigma^2 tr(Ht P (I+K) P)
for both designs, the risk-based critical ratio rho*_R, and a direct Monte Carlo of the test MSE of both procedures.
Usage: nice -n 19 python3 per_dataset.py [R]"""
import os, sys, json, math
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, '/home/user/VerticalFederatedRegression/experiments/v2_stats')
import numpy as np
import baselines_real as br
import common2 as c2
from common2 import cs, ev, solve
import real_data as rdm

HERE = os.path.dirname(os.path.abspath(__file__))
R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
only = sys.argv[2:] or None
st = c2.setting('I')
info = json.load(open(os.path.join(HERE, 'setup_info.json')))
obs = {x['dataset']: x for x in json.load(open('/home/user/VerticalFederatedRegression/reports/v2_stats/baselines_real.json'))['per_dataset']}


def Kmat(theta, p, dA):
    """K(theta) = Cov(E theta)/sigma^2 for unit masked noise."""
    m = np.ones((p, p)); m[:dA, :dA] = 0
    K = m * np.outer(theta, theta)
    np.fill_diagonal(K, m @ (theta ** 2))
    return K


def risk1(G, c, Ht, mse_fn, lam, Psi, sigma, dA):
    """First-order test risk at fixed (lam, Psi): mse_test(theta_lam) + sigma^2 tr(Ht P (I + K(theta_lam)) P)."""
    p = G.shape[0]
    P = np.linalg.inv(G + lam * Psi)
    th = P @ c
    var = sigma ** 2 * np.trace(Ht @ P @ (np.eye(p) + Kmat(th, p, dA)) @ P)
    return mse_fn(th), var


def lmin_shift(G, sigma, W):
    return np.linalg.eigvalsh(G)[0] - np.linalg.eigvalsh(G[None] + sigma * W)[:, 0].mean()


out = {}
for name in (only or br.NAMES):
    I = info[name]
    D = rdm.Data(name)
    te, ref, m = D.split(0)
    Z, yz, yc, b, sy = ev.per_party_preprocess(D.F, D.y, ref, D.dR, 'blocknorm')
    Zm, ym = Z[m], yc[m]
    G, c = Zm.T @ Zm, Zm.T @ ym
    Zt, yt = Z[te], yz[te]
    Ht = Zt.T @ Zt / len(te)
    mse_fn = lambda th: float(np.mean((Zt @ th - yt) ** 2))
    p, dA = G.shape[0], I['dA']
    cal = cs.calibrate(1.0, b['B_R'], b['B_O'], b['B_y'], D.dR, D.dO, st['f1'], delta=br.DELTA_B, n_bar_O=c2.n_bar_O_for(D.n))
    s1, s2 = cal['sigma1'], cal['sigma2']
    so = c2.ssp1_sigmas(cal, st)['sigma']
    s = so / s2
    rho = s2 / s1
    q = cs.r1_unit(p, dA, st)
    a = 2 * st['theta_star'] * math.sqrt(p)
    rho_gamma = q / (s * (a + q) - a) if s * (a + q) > a else math.inf
    rng = np.random.default_rng([7, br.NAMES.index(name)])
    W = solve.masked_noise(rng, R, p, dA, 1.0)
    mW = float(np.linalg.eigvalsh(W)[:, -1].mean())
    lminG = float(np.linalg.eigvalsh(G)[0])
    d1 = lmin_shift(G, s1, W) / s1
    do = lmin_shift(G, so, W) / so
    rho_lam = (q + d1) / (s * (a + q + do) - a) if s * (a + q + do) > a else math.inf   # uses m(sigma_o) at the actual sigma_o
    # Monte Carlo of the two ridge rules (fresh noise, independent)
    W1 = solve.masked_noise(rng, R, p, dA, 1.0)
    W2 = solve.masked_noise(rng, R, p, dA, 1.0)
    r_two = cs.stage1_vec(G[None] + s1 * W1, dA, s1, s2, st)
    r_one = cs.stage1_vec(G[None] + so * W2, dA, so, so, st)
    lam2, lam1 = r_two['lam'], r_one['lam']
    gam, gam_o = s1 * (a * rho + q), so * (a + q)
    # first-order risks averaged over the ridge draws (Psi as drawn)
    def avg_risk(res, sig):
        bs, vs = [], []
        for k in range(min(R, 100)):
            bb, vv = risk1(G, c, Ht, mse_fn, res['lam'][k], res['Psi'][k], sig, dA)
            bs.append(bb); vs.append(vv)
        return float(np.mean(bs)), float(np.mean(vs))
    b2, v2 = avg_risk(r_two, s2)
    b1, v1 = avg_risk(r_one, so)
    # direct Monte Carlo of the test MSE of both procedures (fold 0)
    Gs = np.broadcast_to(G, (R,) + G.shape).copy(); cv = np.broadcast_to(c, (R, p)).copy(); yys = np.zeros(R)
    e2 = c2.protocol_estimate(Gs, cv, yys, dA, cal, st, np.random.default_rng([11, br.NAMES.index(name)]))
    e1 = c2.ssp1_estimate(Gs, cv, yys, dA, cal, st, np.random.default_rng([12, br.NAMES.index(name)]))
    mse2 = ev.test_mse(Zt, yt, e2['theta']); mse1 = ev.test_mse(Zt, yt, e1['theta'])
    # risk-based critical ratio: vary rho at fixed sigma1, G (Psi = I branch, deterministic lam from mean shift)
    def pred_delta(r):
        s2r = r * s1; sor = s * s2r
        l2 = max(0.0, s1 * (a * r + q) - lminG + s1 * d1)
        dor = lmin_shift(G, sor, W[:100]) / sor
        l1 = max(0.0, sor * (a + q) - lminG + sor * dor)
        bb2, vv2 = risk1(G, c, Ht, mse_fn, l2, np.eye(p), s2r, dA)
        bb1, vv1 = risk1(G, c, Ht, mse_fn, l1, np.eye(p), sor, dA)
        return (bb1 + vv1) - (bb2 + vv2), l1 - l2
    grid = np.round(np.arange(0.5, 4.51, 0.1), 2)
    dl = [pred_delta(r) for r in grid]
    dR = np.array([x[0] for x in dl]); dLam = np.array([x[1] for x in dl])
    def root(y):
        idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
        if len(idx) == 0:
            return None if (y < 0).all() else (float(grid[0]) if (y >= 0).all() else None)
        i = idx[0]; return float(grid[i] + (grid[i + 1] - grid[i]) * (-y[i]) / (y[i + 1] - y[i]))
    e = obs[name]['eps']['1.0']
    res = dict(rho=rho, s=s, p=p, dA=dA, q=q, a=a, mW=mW, lminG=lminG, sigma1=s1, sigma2=s2, sigma_o=so,
               m1=d1, mo=do, rho_gamma=rho_gamma, rho_lam=rho_lam,
               gamma=gam, gamma_o=gam_o, lam2_mean=float(lam2.mean()), lam1_mean=float(lam1.mean()),
               lam2_med=float(np.median(lam2)), lam1_med=float(np.median(lam1)),
               lam2_sd=float(lam2.std()), lam1_sd=float(lam1.std()),
               psiO2=float(np.mean(r_two['kind'] == 'O')), psiO1=float(np.mean(r_one['kind'] == 'O')),
               on2=float(np.mean(lam2 > 0)), on1=float(np.mean(lam1 > 0)),
               P_lam1_ge_lam2=float(np.mean(lam1 >= lam2)),
               risk2=[b2, v2], risk1=[b1, v1], pred_ratio=(b1 + v1) / (b2 + v2),
               mc_ratio=float(mse1.mean() / mse2.mean()), mc_ratio_se=float(np.std(mse1) / np.sqrt(R) / mse2.mean()),
               rho_star_R=root(dR), rho_star_lam_grid=root(dLam),
               obs_ratio=e['vs_I_mean']['SSP1_I']['ratio'], obs_verdict=e['vs_I_mean']['SSP1_I']['verdict'],
               obs_lam2=e['I']['lam_median'], obs_lam1=e['SSP1_I']['lam_median'])
    out[name] = res
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    json.dump(out, open(os.path.join(HERE, 'per_dataset%s.json' % ('' if not only else '_' + '_'.join(only))), 'w'), indent=1)
