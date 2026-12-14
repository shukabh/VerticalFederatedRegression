import numpy as np, math
from scipy.stats import norm
P_, DA = 11, 5
Q_EX = 7.415          # paper's exact stage-1 radius unit at alpha_L=0.0025 (p=11,dA=5)
def masked_noise(rng, R, p=P_, dA=DA, sigma=1.0):
    M = rng.standard_normal((R, p, p)); E = np.triu(M, 1); E = E + np.swapaxes(E, -1, -2)
    E[..., np.arange(p), np.arange(p)] = rng.standard_normal((R, p)); E[..., :dA, :dA] = 0.0
    return sigma * E
def chi(p=P_, dA=DA):
    c = np.ones((p, p)); c[:dA, :dA] = 0; return c
def Kmat(th, p=P_, dA=DA):
    c = chi(p, dA); K = c * np.outer(th, th)
    d = c @ (th**2) - np.diag(c) * th**2
    return K + np.diag(d)
def piO(p=P_, dA=DA):
    M = np.zeros((p, p)); M[dA:, dA:] = np.eye(p-dA); return M
def lambda_O(Gh, gam, dA=DA):
    A = Gh[..., :dA, :dA]; B = Gh[..., dA:, dA:]; C = Gh[..., :dA, dA:]
    lamA = np.linalg.eigvalsh(A)[..., 0]
    out = np.full(lamA.shape, np.inf); ok = lamA > gam
    if np.any(ok):
        Am = A[ok] - gam*np.eye(dA)
        S = B[ok] - np.swapaxes(C[ok], -1, -2) @ np.linalg.solve(Am, C[ok])
        out[ok] = np.maximum(0, gam - np.linalg.eigvalsh(S)[..., 0])
    return out
def rule(Gh, sig1, sig2, theta_star=2.5, q=Q_EX, kappa=2.0, p=P_, dA=DA):
    r1 = sig1*q; lmin = np.linalg.eigvalsh(Gh)[:, 0]
    gam = 2*theta_star*sig2*math.sqrt(p) + r1
    lamI = np.maximum(0, gam - lmin); lamO = lambda_O(Gh, gam, dA)
    useO = lamO <= kappa*lamI
    lam = np.where(useO, lamO, lamI)
    return lam, useO, gam
def S5_bound(th0, p=P_, a=0.045, om=1.0, n=400):
    """min over eta in [1/th0,1), varpi in (0,z) of S5(a)(iii)"""
    from scipy.optimize import minimize
    z = norm.ppf(1-a/2)
    f = lambda e, w: a + 2*w*norm.pdf(z-w) + 2*np.exp(-p*(e*th0-1)**2) + (e/(1-e))**2*om/w**2
    if th0 <= 1: return np.inf
    E = np.linspace(1/th0, 0.999, n); W = np.linspace(1e-4, z-1e-4, n)
    EE, WW = np.meshgrid(E, W, indexing='ij'); B = f(EE, WW); i = np.unravel_index(B.argmin(), B.shape)
    r = minimize(lambda x: f(*x) if (x[0] >= 1/th0 and x[0] < 1 and 0 < x[1] < z) else 1e9, [EE[i], WW[i]],
                 method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-12))
    return r.fun
