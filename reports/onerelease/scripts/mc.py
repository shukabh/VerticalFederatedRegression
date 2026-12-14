"""Plaintext Monte Carlo, fixed design (conditional on data), noise only. Two-release (setting I rule) vs one-release.
Oracle Wald interval (true V0 at the selected lambda) and plug-in V0(P~, theta~) (closed form, S6)."""
import numpy as np, math, sys, time
from scipy.stats import norm
from core import *
p, dA = P_, DA; sq = math.sqrt(p); ts = 2.5; q = Q_EX; f1 = 0.25; a = 0.045; z = norm.ppf(1-a/2)
S1_OVER_S2 = 892/575
rng0 = np.random.default_rng(7)
n = 4000
Sig = 0.5*np.eye(10) + 0.5
Zf = rng0.multivariate_normal(np.zeros(10), Sig, n)
X = np.hstack([np.ones((n, 1)), Zf])               # intercept + 4 R features = A block (dA=5); 6 O features
beta = np.r_[0.0, rng0.standard_normal(10)]; beta[1:] *= math.sqrt(1/(beta[1:] @ Sig @ beta[1:]))  # signal var 1
y = X @ beta + rng0.standard_normal(n)              # R^2 = 0.5
G = X.T @ X; c = X.T @ y; th0 = np.linalg.solve(G, c); lminG = np.linalg.eigvalsh(G)[0]
mu = np.linalg.eigvalsh(G)
Lmax = np.load('lmax_draws.npy')
PiO = piO()
def V0_batch(Gl, th, s):
    P = np.linalg.inv(Gl); K = np.stack([Kmat(t) for t in th])
    I = np.eye(p)[None]
    return s**2 * np.einsum('rij,rjk,rkl->ril', P, I + K, P), P
def wald(Gh, ch, lam, useO, s, Gtrue, ctrue):
    Psi = np.where(useO[:, None, None], PiO[None], np.eye(p)[None])
    Ghl = Gh + lam[:, None, None]*Psi; Gl = Gtrue[None] + lam[:, None, None]*Psi
    tht = np.linalg.solve(Ghl, ch[..., None])[..., 0]; thl = np.linalg.solve(Gl, np.broadcast_to(ctrue, ch.shape)[..., None])[..., 0]
    V, _ = V0_batch(Gl, thl, s); Vp, _ = V0_batch(Ghl, tht, s)
    sj = np.sqrt(np.einsum('rii->ri', V)); sjp = np.sqrt(np.einsum('rii->ri', Vp))
    gate = np.linalg.eigvalsh(Ghl)[:, 0]/(2*s*sq)
    return tht, thl, sj, sjp, gate
def run(thG, R=20000, seed=0):
    rng = np.random.default_rng([seed, int(thG*1000)])
    s2 = lminG/(2*thG*sq); s1 = S1_OVER_S2*s2; ss = s2*math.sqrt(1-f1)
    out = {}
    # two-release
    E1 = masked_noise(rng, R, sigma=s1); lam, useO, gam = rule(G[None]+E1, s1, s2)
    E2 = masked_noise(rng, R, sigma=s2); f2 = s2*rng.standard_normal((R, p))
    tht, thl, sj, sjp, gate = wald(G[None]+E2, c[None]+f2, lam, useO, s2, G, c)
    ok = gate >= 1
    miss = (np.abs(tht-thl) > z*sj) & ok[:, None]; missp = (np.abs(tht-thl) > z*sjp) & ok[:, None]
    out['2rel'] = dict(Pon=np.mean(lam > 0), ref=1-ok.mean(), miss=miss[:, 1:].mean(), missp=missp[:, 1:].mean(),
                       missmax=miss[:, 1:].mean(0).max(), useO=useO.mean())
    # one-release
    E = masked_noise(rng, R, sigma=ss); f = ss*rng.standard_normal((R, p))
    lam1, useO1, gam1 = rule(G[None]+E, ss, ss)
    tht, thl, sj, sjp, gate = wald(G[None]+E, c[None]+f, lam1, useO1, ss, G, c)
    ok = gate >= 1
    miss = (np.abs(tht-thl) > z*sj) & ok[:, None]; missp = (np.abs(tht-thl) > z*sjp) & ok[:, None]
    # OLS target (theta_0) and lambda=0 counterfactual interval on same release
    tht0, thl0, sj0, _, _ = wald(G[None]+E, c[None]+f, np.zeros(R), np.zeros(R, bool), ss, G, c)
    miss0 = np.abs(tht0-thl0) > z*sj0
    missOLS = (np.abs(tht-th0) > z*sj) & ok[:, None]
    on = lam1 > 0
    th1 = lminG/(2*ss*sq)
    weyl = float(np.mean(Lmax > 2*sq*(th1-ts)-q)) if 2*sq*(th1-ts)-q > 0 else 1.0
    # S8b spectral bound 2 F_mu(gamma), GOE MC
    W = rng.standard_normal((R, p, p)); W = (W + np.swapaxes(W, 1, 2))/math.sqrt(2)  # off-diag var 1, diag var 2
    s8b = min(1.0, 2*np.mean(np.linalg.eigvalsh(np.diag(mu)[None] + ss*W)[:, 0] < gam1))
    out['1rel'] = dict(Pon=on.mean(), ref=1-ok.mean(), miss=miss[:, 1:].mean(), missp=missp[:, 1:].mean(),
                       missmax=miss[:, 1:].mean(0).max(), miss_on=miss[on][:, 1:].mean() if on.any() else np.nan,
                       miss_off=miss[~on][:, 1:].mean() if (~on).any() else np.nan,
                       miss0_cf=miss0[:, 1:].mean(), missOLS=missOLS[:, 1:].mean(), weyl=weyl, s8b=s8b, th1=th1, useO=useO1.mean())
    return out
if __name__ == '__main__':
    t = time.time()
    print('n', n, 'lmin(G)', round(lminG, 1), '||theta0||', round(np.linalg.norm(th0), 3), 'cond', round(mu[-1]/mu[0], 1))
    for thG in [0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 8.0, 20.0]:
        o = run(thG)
        a2, a1 = o['2rel'], o['1rel']
        print(f"thG={thG:5.1f} | 2rel: P(on)={a2['Pon']:.3f} O={a2['useO']:.2f} ref={a2['ref']:.3f} miss={a2['miss']:.4f} plug={a2['missp']:.4f} max_j={a2['missmax']:.4f}"
              f" | 1rel th={a1['th1']:.2f}: P(on)={a1['Pon']:.4f} [Weyl {a1['weyl']:.4f}, S8b {a1['s8b']:.4f}] O={a1['useO']:.2f} ref={a1['ref']:.3f} miss={a1['miss']:.4f} plug={a1['missp']:.4f} max_j={a1['missmax']:.4f}"
              f" on={a1['miss_on']:.4f} off={a1['miss_off']:.4f} cf0={a1['miss0_cf']:.4f} OLS={a1['missOLS']:.4f}", flush=True)
    print('time', time.time()-t)
