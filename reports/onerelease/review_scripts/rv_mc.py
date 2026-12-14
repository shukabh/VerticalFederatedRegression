# Monte Carlo of SSP1 oracle coverage at the selected (lambda,Psi) vs Theorem B's pieces, on adversarial designs
import numpy as np, math, sys
sys.path.insert(0, '/tmp/claude-0/s/738663870738/scratchpad/onerelease/review')
from rv_core import *
NORM = np.sort(np.load('/tmp/claude-0/s/738663870738/scratchpad/onerelease/opnorm_draws.npy'))
def aR_mc(e): return 1 - np.searchsorted(NORM, e)/len(NORM)
def aR_cl(e): return min(1.0, 2*math.exp(-(e-2*sq)**2/4)) if e > 2*sq else 1.0
def gamma_pieces(G, s, ts, e):
    lminG = np.linalg.eigvalsh(G)[0]; gam = 2*ts*s*sq + q*s
    lo, hi = max(0, gam - s*e - lminG), max(0, gam + s*e - lminG)
    Olo = lamO_det(G, gam - s*e); Ohi = min(lamO_det(G, gam + s*e), KAP*hi)
    Ipos = not (np.isfinite(lamO_det(G, gam + s*e)) and lamO_det(G, gam + s*e) <= KAP*lo)
    Opos = np.isfinite(Olo) and Olo <= KAP*hi
    pieces = []
    if Ipos and hi > lo: pieces.append([l*np.eye(p) for l in np.linspace(lo, hi, 300)])
    elif Ipos: pieces.append([lo*np.eye(p)])
    if Opos: pieces.append([l*PiO for l in np.linspace(Olo, max(Olo, Ohi), 300)])
    k = 2 if (Ipos and Opos and not (lo == 0 and Olo == 0)) else 1
    return pieces, k, gam
def thmB_bound(G, c, s, ts, j, law, es):
    best = (np.inf,)
    for e in es:
        pieces, k, gam = gamma_pieces(G, s, ts, e)
        if gam/s <= 2*e: continue
        L = 0; Th = 0; kap = 0; angs = []
        for pc in pieces:
            if len(pc) > 1: L += arclen(G, c, pc, j)[0]
            for M in pc[::10]:
                P = np.linalg.inv(G + M); Th = max(Th, np.linalg.norm(P @ c)); kap = max(kap, np.linalg.norm(P, 2)/P[j, j])
        eta = e/(gam/s - e); aR = aR_mc(e) if law == 'mc' else aR_cl(e)
        for w in np.linspace(0.01, z - 0.01, 200):
            b = k*(a_CI + 2*w*norm.pdf(z - w)) + 2*norm.pdf(z - w)/math.sqrt(2*math.pi)*L + aR + (eta/(1 - eta))**2*kap*(sq + Th*e)**2/w**2
            if b < best[0]: best = (b, e, w, k, L, Th, kap)
    # leading part at varpi=0 with e = 0.0025-quantile radius
    pieces, k, gam = gamma_pieces(G, s, ts, 7.619)
    L0 = sum(arclen(G, c, pc, j)[0] for pc in pieces if len(pc) > 1)
    lead = k*a_CI + 2*norm.pdf(z)/math.sqrt(2*math.pi)*L0
    return best, lead, k, L0
def mc(G, c, s, ts, R, rng):
    E = masked(rng, R, s); f = s*rng.standard_normal((R, p))
    lam, useO, gam = rule(G[None] + E, s, ts)
    Psi = np.where(useO[:, None, None], PiO[None], np.eye(p)[None]); M = lam[:, None, None]*Psi
    tht = np.linalg.solve(G[None] + E + M, (c[None] + f)[..., None])[..., 0]
    P = np.linalg.inv(G[None] + M); thl = P @ c
    K = np.stack([Kmat(t) for t in thl]); V = s**2*np.einsum('rij,rjk,rlk->ril', P, np.eye(p)[None] + K, P)
    sj = np.sqrt(np.einsum('rii->ri', V))
    xi = np.einsum('rij,rj->ri', P, f - np.einsum('rij,rj->ri', E, thl))
    miss = np.abs(tht - thl) > z*sj; lead = np.abs(xi) > z*sj
    return miss, lead, useO, lam
def design(kind, rng):
    if kind == 'adv':   # ill-conditioned, small eigen-direction in O block, large theta
        Q, _ = np.linalg.qr(rng.standard_normal((p, p))); mu = np.geomspace(1, 30, p); G = Q @ np.diag(mu) @ Q.T * 100
        th0 = np.linalg.eigh(G)[1][:, 0] + 0.3*rng.standard_normal(p); th0 *= 3/np.linalg.norm(th0); return G, G @ th0
    if kind == 'k2':    # A block large, O block small with coupling: both branches live, starts not at 0
        G = np.eye(p)*100.0; G[:dA, :dA] = 900*np.eye(dA); Cc = rng.standard_normal((dA, p-dA)); G[:dA, dA:] = 25*Cc; G[dA:, :dA] = 25*Cc.T
        th0 = rng.standard_normal(p); th0 *= 1.5/np.linalg.norm(th0); return G, G @ th0
if __name__ == '__main__':
    rng = np.random.default_rng(5)
    for kind, ts, sfac in [('adv', 2.5, 1.6), ('adv', 2.5, 1.0), ('k2', 2.5, None), ('adv', 50, 1.6)]:
        G, c = design(kind, rng); lminG = np.linalg.eigvalsh(G)[0]
        if sfac is None:   # tune sigma so that the O/I choice is split
            for s in np.geomspace(0.5, 60, 200):
                lam, useO, gam = rule(G[None] + masked(rng, 2000, s), s, ts)
                if 0.25 < useO.mean() < 0.75 and lam.min() > 0: break
        else:
            s = lminG/(2*ts*sq + q)*sfac
        miss, lead, useO, lam = mc(G, c, s, ts, 40000, np.random.default_rng(1))
        print(f"[{kind}] ts={ts} lminA={np.linalg.eigvalsh(G[:dA,:dA])[0]:.0f} gam={2*ts*s*sq+q*s:.0f} lminG={lminG:.0f} P(on)={np.mean(lam>0):.3f} P(O)={useO.mean():.3f}")
        for j in [0, 5, 7, 10]:
            best, ld, k, L0 = thmB_bound(G, c, s, ts, j, 'mc', np.linspace(6.8, 11, 9) if ts < 10 else np.linspace(6.8, 14, 13))
            best_c, _, _, _ = thmB_bound(G, c, s, ts, j, 'cl', np.linspace(6.8, 11, 9) if ts < 10 else np.linspace(6.8, 14, 13))
            print(f"   j={j}: miss={miss[:, j].mean():.4f} lead-only={lead[:, j].mean():.4f}  | k={k} L(e=7.62)={L0:.3f} k*a+sel={ld:.4f}"
                  f" | ThmB min={best[0]:.3f} (closed {best_c[0]:.3f}) at e={best[1]:.2f} varpi={best[2]:.2f} Theta={best[5]:.2f} kappa={best[6]:.2f}")
