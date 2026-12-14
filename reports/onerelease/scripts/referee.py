import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
def bound(eta,vp,th,p=11,a=0.045,om=1.0):
    z=norm.ppf(1-a/2)
    return a+2*vp*norm.pdf(z-vp)+2*np.exp(-p*(eta*th-1)**2)+(eta/(1-eta))**2*om/vp**2
def minb(th,p=11,a=0.045,om=1.0):
    z=norm.ppf(1-a/2)
    E=np.linspace(1/th,0.999,4000); W=np.linspace(1e-4,z-1e-4,4000)
    EE,WW=np.meshgrid(E,W,indexing='ij')
    B=bound(EE,WW,th,p,a,om); i=np.unravel_index(B.argmin(),B.shape)
    x0=[EE[i],WW[i]]
    r=minimize(lambda x: bound(x[0],x[1],th,p,a,om) if (x[0]>=1/th and x[0]<1 and 0<x[1]<z) else 1e9, x0, method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12))
    return r.fun, r.x
if __name__=='__main__':
    print('z',norm.ppf(1-0.045/2))
    for th in [2.5,5,10,20,50,100]:
        f,x=minb(th); print(th, round(f,4), 'excess', round(f-0.045,4), 'eta,varpi',np.round(x,4))
    print('omega=p=11 (P=cI, theta=0)')
    for th in [2.5,5,10,20,50,100]:
        f,x=minb(th,om=11); print(th, round(f,4), np.round(x,4))
