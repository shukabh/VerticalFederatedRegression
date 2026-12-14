import numpy as np, math
from scipy.stats import norm
from core import *
L = np.load('lmax_draws.npy'); p = 11; sq = math.sqrt(p); ts = 2.5; q = Q_EX; f1 = 0.25; aL = 0.0025
def Pnot0_exact(th):   # Weyl + exact law of lambda_max(E)/sigma (MC, 1e6 draws)
    x = 2*sq*(th-ts) - q
    return float(np.mean(L > x)) if x > 0 else 1.0
def Pnot0_closed(th):  # Weyl + Lemma S2(a),(b)
    t = 2*sq*(th-ts-1) - q
    return math.exp(-t*t/4) if t > 0 else 1.0
print('referee footing: theta0 = SSP1 own theta (lambda_min(G)/(2 sigma sqrt p)), omega_j=1')
print('th0  S5(iii)  P(lam!=0)exactlaw  closed   SSP1-ridgeoff-total')
for th in [2.5, 3.0, 4.0, 4.5, 5, 6, 7, 10, 20]:
    b = S5_bound(th); pe = Pnot0_exact(th); pc = Pnot0_closed(th)
    print(th, round(b, 4), pe, round(pc, 6), round(b+pe, 4), round(b+pc,4))
print()
print('same data: theta_G = lambda_min(G)/(2 sigma2 sqrt p) (two-release units); SSP1 theta = theta_G/sqrt(1-f1)')
print('thG  two-release:alphaL+S5(max(th*,thG))   SSP1: S5(thG/.866)+P(lam!=0)')
for th in [1, 2.5, 3, 4, 5, 6, 10, 20]:
    t2 = max(ts, th); b2 = aL + S5_bound(t2)
    t1 = th/math.sqrt(1-f1); b1 = S5_bound(t1) + Pnot0_exact(t1)
    print(th, round(b2, 4), '|', round(t1, 3), round(S5_bound(t1), 4), Pnot0_exact(t1), round(b1, 4))
# Rice leading term at operating point
z = norm.ppf(1-0.045/2); e = np.quantile(np.load('opnorm_draws.npy'), 1-0.0025)
gam = 2*ts*sq + q
print('z', z, 'e(0.0025)', e, 'gamma/sigma', gam, 'eta_e', e/(gam-e))
for th_ in [2.5, 5, 10, 20]:
    gam = 2*th_*sq + q
    Lr = math.log((gam+e)/(gam-e))
    print('theta*', th_, 'log-ratio', round(Lr, 4), 'Rice excess per (1+2sqrt2 Theta):', round(2*norm.pdf(z)/math.sqrt(2*math.pi)*Lr, 4),
          ' eta_e', round(e/(gam-e), 4))
