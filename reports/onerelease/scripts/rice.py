"""Rice-formula selection term for the one-release Wald interval on the MC design: arc length L_j of the
normalized first-order process lambda -> xi_j(lambda)/s_j(lambda) over every (lambda, Psi) the rule can return
on Omega_E = {||E|| <= sigma e}."""
import numpy as np, math
from scipy.stats import norm
from core import *
import mc
G, c, lminG = mc.G, mc.c, mc.lminG; p, dA = P_, DA; sq = math.sqrt(p); ts = 2.5; q = Q_EX
z = norm.ppf(1-0.045/2); e = 7.619; CHI = chi()
iu = np.triu_indices(p)
mask = CHI[iu] > 0
PiO = piO()
def hvec(M, j):
    P = np.linalg.inv(G + M); a = P[:, j]; b = P @ c
    W = np.outer(a, b); W = W + W.T; W[np.diag_indices(p)] /= 2
    return np.r_[a, W[iu][mask]], np.linalg.norm(b), P
def arclen(Ms, j):
    H = [hvec(M, j)[0] for M in Ms]; H = np.array([h/np.linalg.norm(h) for h in H])
    return float(np.sum(np.arccos(np.clip(np.sum(H[1:]*H[:-1], 1), -1, 1))))
def lamO_exact(t):
    A = G[:dA, :dA]; B = G[dA:, dA:]; C = G[:dA, dA:]
    if np.linalg.eigvalsh(A)[0] <= t: return np.inf
    S = B - C.T @ np.linalg.solve(A - t*np.eye(dA), C); return max(0.0, t - np.linalg.eigvalsh(S)[0])
K2 = 2*norm.pdf(z)/math.sqrt(2*math.pi)
for thG in [1.0, 2.5, 3.0, 3.5, 4.0]:
    s = mc.s2 if False else lminG/(2*thG*sq)*math.sqrt(0.75)
    gam = 2*ts*s*sq + q*s
    lo, hi = max(0, gam-lminG-s*e), max(0, gam-lminG+s*e)
    Olo, Ohi = lamO_exact(gam-s*e), lamO_exact(gam+s*e)
    Ohi_c = min(Ohi, 2.0*hi)       # O branch is only selected if lambda_O <= kappa lambda_I <= kappa*hi
    Ipos = not (Ohi <= 2.0*lo)      # I branch possible on Omega_E
    Opos = Olo <= 2.0*hi            # O branch possible on Omega_E
    res = []
    for j in range(1, p):
        LI = arclen([l*np.eye(p) for l in np.linspace(lo, hi, 400)], j) if Ipos else 0.0
        LO = arclen([l*PiO for l in np.linspace(Olo, Ohi_c, 400)], j) if (Opos and np.isfinite(Olo)) else 0.0
        res.append((LI, LO))
    res = np.array(res)
    # explicit I-branch bound
    Th = np.linalg.norm(np.linalg.solve(G + lo*np.eye(p), c))
    LIb = (1+2*math.sqrt(2)*Th)*math.log((lminG+hi)/(lminG+lo)) if hi > lo else 0.0
    connected = (lo == 0 and (not Opos or Olo == 0))
    print(f"thG={thG}: lambda_I range [{lo:.0f},{hi:.0f}] (lminG={lminG:.0f}); O range [{Olo:.0f},{Ohi_c:.0f}] possible I={Ipos} O={Opos} connected-at-0={connected}")
    print(f"   max_j L_I={res[:,0].max():.3f} (explicit bound {LIb:.3f}), max_j L_O={res[:,1].max():.3f}; excess 2phi(z)/sqrt(2pi)*L = {K2*res.sum(1).max():.4f}"
          + ("" if (connected or not (Ipos and Opos)) else "  [+2Q(z)=0.045 extra start point, or connector]"))
