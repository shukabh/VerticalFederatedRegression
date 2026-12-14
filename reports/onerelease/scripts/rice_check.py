import numpy as np, math
from scipy.stats import norm
from rice import *
rng = np.random.default_rng(3)
for thG in [2.5, 3.5]:
    s = lminG/(2*thG*sq)*math.sqrt(0.75); gam = 2*ts*s*sq + q*s
    hi = max(0, gam-lminG+s*e); Ohi = min(lamO_exact(gam+s*e), 2*hi)
    for j in [1, 5, 10]:
        path = [l*PiO for l in np.linspace(Ohi, 0, 150)] + [l*np.eye(p) for l in np.linspace(0, hi, 150)[1:]]
        H = np.array([hvec(M, j)[0] for M in path]); H /= np.linalg.norm(H, axis=1)[:, None]
        L = float(np.sum(np.arccos(np.clip(np.sum(H[1:]*H[:-1], 1), -1, 1))))
        Zs = rng.standard_normal((40000, H.shape[1])); X = Zs @ H.T
        sup = np.abs(X).max(1)
        print(f"thG={thG} j={j}: L={L:.3f}  P(sup|X|>z)={np.mean(sup > z):.4f}  Rice bound={0.045 + K2*L:.4f}  P(|X_end|>z)={np.mean(np.abs(X[:, -1]) > z):.4f}")
