import numpy as np, math
from scipy.stats import norm
p, dA = 11, 5; sq = math.sqrt(p); q = 7.415; KAP = 2.0
a_CI = 0.045; z = norm.ppf(1 - a_CI/2)
iu = np.triu_indices(p); CHI = np.ones((p, p)); CHI[:dA, :dA] = 0; mask = CHI[iu] > 0
PiO = np.zeros((p, p)); PiO[dA:, dA:] = np.eye(p - dA)
def masked(rng, R, s):
    M = rng.standard_normal((R, p, p)); E = np.triu(M, 1); E = E + np.swapaxes(E, 1, 2)
    E[:, np.arange(p), np.arange(p)] = rng.standard_normal((R, p)); E[:, :dA, :dA] = 0; return s * E
def lamO(Gh, gam):
    Gh = np.atleast_3d(Gh) if Gh.ndim == 3 else Gh[None]
    A = Gh[:, :dA, :dA]; B = Gh[:, dA:, dA:]; C = Gh[:, :dA, dA:]
    lA = np.linalg.eigvalsh(A)[:, 0]; out = np.full(len(Gh), np.inf); ok = lA > gam
    if ok.any():
        S = B[ok] - np.swapaxes(C[ok], 1, 2) @ np.linalg.solve(A[ok] - gam*np.eye(dA), C[ok])
        out[ok] = np.maximum(0, gam - np.linalg.eigvalsh(S)[:, 0])
    return out
def rule(Gh, s, ts):
    gam = 2*ts*s*sq + q*s; lmin = np.linalg.eigvalsh(Gh)[:, 0]
    lI = np.maximum(0, gam - lmin); lO = lamO(Gh, gam); useO = lO <= KAP*lI
    return np.where(useO, lO, lI), useO, gam
def Kmat(th):
    K = CHI*np.outer(th, th); d = CHI @ (th**2) - np.diag(CHI)*th**2; return K + np.diag(d)
def hvec(G, c, M, j):
    P = np.linalg.inv(G + M); a = P[:, j]; b = P @ c
    W = np.outer(a, b); W = W + W.T; W[np.diag_indices(p)] /= 2
    return np.r_[a, W[iu][mask]], b, P
def arclen(G, c, Ms, j):
    H = np.array([hvec(G, c, M, j)[0] for M in Ms]); H /= np.linalg.norm(H, axis=1)[:, None]
    return float(np.sum(np.arccos(np.clip(np.sum(H[1:]*H[:-1], 1), -1, 1)))), H
def lamO_det(G, t):   # smallest lambda with lmin(G + lambda PiO) >= t
    return lamO(G[None], t)[0]
