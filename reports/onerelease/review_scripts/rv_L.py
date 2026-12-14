# (1) path-length bound and pointwise derivative bound on random designs; (2) containment of the rule's output in M(e)
import numpy as np, math, sys
sys.path.insert(0, '/tmp/claude-0/s/738663870738/scratchpad/onerelease/review')
from rv_core import *
rng = np.random.default_rng(11)
worstI = 0; worstO = 0; worstD = 0; nO = 0
for trial in range(300):
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    mu = np.exp(rng.uniform(0, math.log(rng.choice([2, 10, 100])), p)); G = Q @ np.diag(mu) @ Q.T
    if rng.random() < 0.4:   # make A well conditioned and large so the O-branch is live
        G[:dA, :dA] += rng.uniform(1, 6)*np.eye(dA)
    th0 = rng.standard_normal(p); th0 *= rng.choice([0.1, 1, 3]) / np.linalg.norm(th0); c = G @ th0
    lminG = np.linalg.eigvalsh(G)[0]; ts = rng.choice([2.5, 5, 10]); e = rng.choice([7.0, 7.619, 9.0])
    # choose sigma so that the ridge is on or in transition
    s = lminG / (2*ts*sq + q) * rng.uniform(0.6, 2.0)
    gam = 2*ts*s*sq + q*s
    if gam - s*e <= 0: continue
    lo, hi = max(0, gam - s*e - lminG), max(0, gam + s*e - lminG)
    j = rng.integers(p)
    if hi > lo:
        ls = np.linspace(lo, hi, 600); L, H = arclen(G, c, [l*np.eye(p) for l in ls], j)
        Th = max(np.linalg.norm(np.linalg.solve(G + l*np.eye(p), c)) for l in ls)
        bnd = (1 + 2*math.sqrt(2)*Th)*math.log((gam + s*e)/max(lminG, gam - s*e))
        worstI = max(worstI, L/bnd)
        # pointwise: |d hhat/d lambda| <= ||P|| (1+2 sqrt2 ||theta||)
        for k in range(0, 599, 50):
            dl = ls[k+1]-ls[k]; ang = math.acos(min(1, H[k] @ H[k+1]))/dl
            P = np.linalg.inv(G + ls[k]*np.eye(p)); thn = np.linalg.norm(P @ c)
            worstD = max(worstD, ang/(np.linalg.norm(P, 2)*(1 + 2*math.sqrt(2)*thn)))
    Olo = lamO_det(G, gam - s*e); Ohi = min(lamO_det(G, gam + s*e), KAP*hi)
    if np.isfinite(Olo) and Ohi > Olo:
        nO += 1
        ls = np.linspace(Olo, Ohi, 600); L, H = arclen(G, c, [l*PiO for l in ls], j)
        Th = max(np.linalg.norm(np.linalg.solve(G + l*PiO, c)) for l in ls)
        w, V = np.linalg.eigh(G + Ohi*PiO); pi0 = np.sum(V[dA:, 0]**2)
        bnd = (1 + 2*math.sqrt(2)*Th)*2*e/(pi0*(gam/s - e))
        worstO = max(worstO, L/bnd)
print('max L_I / bound', round(worstI, 4), ' max pointwise ratio', round(worstD, 4), ' max L_O / bound', round(worstO, 4), 'O cases', nO)

# (2) containment: draws with ||E|| <= s e must give lambda-hat in the I/O ranges
bad = 0; tot = 0
for trial in range(40):
    Q, _ = np.linalg.qr(rng.standard_normal((p, p))); mu = np.exp(rng.uniform(0, 2.5, p)); G = Q @ np.diag(mu) @ Q.T
    G[:dA, :dA] += rng.uniform(0, 6)*np.eye(dA)
    lminG = np.linalg.eigvalsh(G)[0]; ts = 2.5; e = 7.619
    s = lminG / (2*ts*sq + q) * rng.uniform(0.6, 1.6); gam = 2*ts*s*sq + q*s
    E = masked(rng, 4000, s); nE = np.abs(np.linalg.eigvalsh(E)).max(1); E = E[nE <= s*e]
    lam, useO, _ = rule(G[None] + E, s, ts)
    lo, hi = max(0, gam - s*e - lminG), max(0, gam + s*e - lminG)
    Olo = lamO_det(G, gam - s*e); Ohi = min(lamO_det(G, gam + s*e), KAP*hi)
    okI = (~useO) & (lam >= lo - 1e-9) & (lam <= hi + 1e-9)
    okO = useO & (lam >= Olo - 1e-9) & (lam <= Ohi + 1e-9)
    bad += np.sum(~(okI | okO)); tot += len(lam)
print('containment violations', bad, 'of', tot)
