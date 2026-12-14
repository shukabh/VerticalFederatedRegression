from core import *
from scipy.optimize import brentq
for om in [1, 11]:
    for target in [1.0, 0.1, 0.055]:
        t = brentq(lambda th: S5_bound(th, om=om, n=200) - target, 1.5, 5000)
        print('omega', om, 'S5(iii) <=', target, 'from theta0 =', round(t, 2))
