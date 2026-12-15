"""Power of the pre-registered H1(a) rule (reports/encrypted_1r/PREREGISTRATION.md): run fractions beta-binomial
with intra-run correlation giving the stated design effect; H1(a) fails when c_hat + 1.96 se_hat < 0.955."""
import numpy as np
from scipy import stats
rng=np.random.default_rng(1)
def sim(R, p, deff=1.3, n=11, S=20000):
    rho=(deff-1)/(n-1); ab=(1-rho)/rho; a=p*ab; b=(1-p)*ab
    q=rng.beta(a,b,(S,R)); k=rng.binomial(n,q)
    frac=k/n; cov=frac.mean(1); se=frac.std(1,ddof=1)/np.sqrt(R)
    fa=cov+1.959964*se<0.955
    fb=(cov<0.94)|(cov>0.97)
    return fa.mean(), (fa|fb).mean(), np.median(se)
for R in (120,160):
    for p in (0.955,0.945,0.94,0.935,0.93):
        for d in (1.0001,1.3):
            a,ab,se=sim(R,p,d); print(R,p,d,'P(H1a fails)=%.3f P(H1a or H1b fails)=%.3f se=%.4f'%(a,ab,se))
