import numpy as np
from core import *
rng = np.random.default_rng(1)
L = []; N = []
for _ in range(20):
    E = masked_noise(rng, 50000); ev = np.linalg.eigvalsh(E)
    L.append(ev[:, -1]); N.append(np.abs(ev).max(1))
L = np.concatenate(L); N = np.concatenate(N)
np.save('lmax_draws.npy', L); np.save('opnorm_draws.npy', N)
for a in [0.5, 0.1, 0.05, 0.01, 0.0025, 0.001]:
    print(a, 'lmax q', np.quantile(L, 1-a).round(3), ' ||E|| q', np.quantile(N, 1-a).round(3))
print('mean lmax', L.mean(), 'mean norm', N.mean(), '2sqrtp', 2*np.sqrt(11))
